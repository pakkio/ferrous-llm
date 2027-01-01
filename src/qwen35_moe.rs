//! Sparse-expert execution for `qwen35moe` (Qwen3.5-MoE, e.g. 35B-A3B).
//!
//! The mixer (Gated DeltaNet / full attention) is shared with the dense `qwen35` path in
//! `qwen35.rs`. Only the FFN differs: top-k softmax routing over `ffn_{gate,up,down}_exps`,
//! plus a shared expert scaled by `sigmoid(ffn_gate_inp_shexp . x)`.
//!
//! Routed experts run through the same 3-tier engine as DeepSeek: VRAM cache -> RAM cache
//! -> NVMe direct I/O, with CPU evaluation of RAM-resident experts.

use std::collections::BTreeMap;
use std::path::Path;

use crate::cuda::{CuDevicePtr, CudaContext, GpuBuf, PinnedBuf};
use crate::gpu_ops::{GpuKernels, MoeDownArgs16, MoeGateUpArgs16};
use crate::profiler::{RunStats, get_system_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, quantize_f32_to_cpu_q8, vec_dot_quant_multi_dispatched,
};
use crate::tiered::{DirectNvmeReader, DirectReadRaw, ExpertDiskLoc, ExpertKey, RamExpertCache, VramExpertCache};

#[inline]
fn q8_1_row_bytes(k: usize) -> usize {
    ((k + 31) / 32) * 40
}

/// Softmax over all experts, take the top `n_used`, renormalise the kept weights to sum to 1
/// (`norm_topk_prob`, always on for qwen35moe). Ties break toward the lower expert index.
pub fn qwen35moe_route_topk(logits: &[f32], n_used: usize) -> Vec<(usize, f32)> {
    let n = logits.len();
    let k = n_used.min(n);
    if k == 0 {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    idx.truncate(k);
    let sum: f32 = idx.iter().map(|&i| probs[i]).sum();
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    idx.into_iter().map(|i| (i, probs[i] * inv)).collect()
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Per-layer routed-expert metadata (types + where each expert's rows live in the GGUF).
pub struct ExpertLayerInfo {
    pub gate_ty: GgmlType,
    pub up_ty: GgmlType,
    pub down_ty: GgmlType,
    pub locs: Vec<ExpertDiskLoc>,
}

pub struct MoeTiers {
    pub vc: VramExpertCache,
    pub rc: RamExpertCache,
    pub nvme: DirectNvmeReader,
}

impl MoeTiers {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cuda: &CudaContext,
        path: &str,
        force_cpu_only: bool,
        vram_budget_mb: usize,
        ram_cache_mb: usize,
        vram_reserve: usize,
        max_gate_exp_bytes: usize,
        max_up_exp_bytes: usize,
        max_down_exp_bytes: usize,
        n_layers: usize,
        n_experts: usize,
        total_moe_experts: usize,
    ) -> Result<Self, String> {
        let (free_vram, _) = cuda.mem_info()?;
        let (avail_ram, _) = get_system_ram_bytes();
        let vram_budget = if force_cpu_only {
            0
        } else if vram_budget_mb > 0 {
            let used_now = cuda.allocated_bytes();
            (vram_budget_mb * 1024 * 1024)
                .saturating_sub(used_now)
                .min(free_vram.saturating_sub(vram_reserve))
        } else {
            free_vram.saturating_sub(vram_reserve)
        };
        let vc = VramExpertCache::new(
            cuda, vram_budget, max_gate_exp_bytes, max_up_exp_bytes, max_down_exp_bytes, n_layers, n_experts,
        )?;
        // Keep >= 2 GiB of RAM for the OS.
        let ram_reserve = 2048u64 * 1024 * 1024;
        let max_safe_ram = avail_ram.saturating_sub(ram_reserve) as usize;
        let ram_budget = if ram_cache_mb > 0 {
            (ram_cache_mb * 1024 * 1024).min(max_safe_ram.max(128 * 1024 * 1024))
        } else {
            (max_safe_ram * 75 / 100).max(128 * 1024 * 1024)
        };
        let rc = RamExpertCache::new(
            ram_budget, max_gate_exp_bytes, max_up_exp_bytes, max_down_exp_bytes, total_moe_experts,
        )?;
        let nvme = DirectNvmeReader::open(Path::new(path), 0)?;
        Ok(Self { vc, rc, nvme })
    }
}

/// Scratch for the MoE FFN. `moe_*` are sized for up to 16 concurrent expert jobs.
pub struct MoeScratch {
    pub router_out: GpuBuf, // [B, n_experts]
    pub h_router: PinnedBuf,
    pub sg_out: GpuBuf, // [B] shared-expert gate logit
    pub h_sg: PinnedBuf,
    pub moe_gate: GpuBuf, // [16, expert_ffn_dim]
    pub moe_up: GpuBuf,
    pub moe_mid_q8: GpuBuf,
    pub moe_tmp: GpuBuf, // [B, dim]
    pub cpu_x_f32: Vec<f32>,
    pub cpu_q8_rows: Vec<Vec<CpuQ8Block>>,
    pub cpu_delta: Vec<f32>,
    pub cpu_exp_gate: Vec<f32>,
    pub cpu_exp_up: Vec<f32>,
    pub cpu_exp_mid: Vec<f32>,
}

impl MoeScratch {
    pub fn alloc(cuda: &CudaContext, max_batch: usize, dim: usize, n_experts: usize, expert_ffn_dim: usize) -> Result<Self, String> {
        let e = expert_ffn_dim.max(32);
        Ok(Self {
            router_out: GpuBuf::alloc(cuda, max_batch * n_experts * 4)?,
            h_router: PinnedBuf::alloc(cuda, max_batch * n_experts * 4)?,
            sg_out: GpuBuf::alloc(cuda, max_batch * 4)?,
            h_sg: PinnedBuf::alloc(cuda, max_batch * 4)?,
            moe_gate: GpuBuf::alloc(cuda, 16 * e * 4)?,
            moe_up: GpuBuf::alloc(cuda, 16 * e * 4)?,
            moe_mid_q8: GpuBuf::alloc(cuda, 16 * q8_1_row_bytes(e))?,
            moe_tmp: GpuBuf::alloc(cuda, max_batch * dim * 4)?,
            cpu_x_f32: vec![0.0; max_batch * dim],
            cpu_q8_rows: (0..max_batch).map(|_| Vec::with_capacity((dim + 31) / 32)).collect(),
            cpu_delta: vec![0.0; max_batch * dim],
            cpu_exp_gate: vec![0.0; max_batch * e],
            cpu_exp_up: vec![0.0; max_batch * e],
            cpu_exp_mid: vec![0.0; max_batch * e],
        })
    }

    pub fn free_with(&mut self, cuda: &CudaContext) {
        self.router_out.free_with(cuda);
        self.h_router.free_with(cuda);
        self.sg_out.free_with(cuda);
        self.h_sg.free_with(cuda);
        self.moe_gate.free_with(cuda);
        self.moe_up.free_with(cuda);
        self.moe_mid_q8.free_with(cuda);
        self.moe_tmp.free_with(cuda);
    }
}

/// Run the routed experts for one layer and add their weighted output into the residual `x`.
///
/// `x_norm`/`x_q8` hold the post-attention-normed activations (f32 and Q8_1). `by_exp` maps an
/// expert id to the `(token_in_batch, routing_weight)` pairs that selected it.
/// `loc_of(layer, expert)` resolves disk locations of *other* layers' experts, needed when a
/// promotion evicts an expert from a different layer back to the RAM tier.
#[allow(clippy::too_many_arguments)]
pub fn run_routed_experts(
    cuda: &CudaContext,
    kernels: &GpuKernels,
    cpu_pool: &CpuPool,
    tiers: &mut MoeTiers,
    ms: &mut MoeScratch,
    x: CuDevicePtr,
    x_norm: CuDevicePtr,
    x_q8: CuDevicePtr,
    info: &ExpertLayerInfo,
    loc_of: &dyn Fn(u16, u16) -> ExpertDiskLoc,
    by_exp: BTreeMap<usize, Vec<(usize, f32)>>,
    il: usize,
    batch: usize,
    dim: usize,
    effn: usize,
    n_experts: usize,
    stats: &mut RunStats,
) -> Result<(), String> {
    let stream = cuda.compute_stream;
    let b_i32 = batch as i32;
    let ExpertLayerInfo { gate_ty, up_ty, down_ty, locs: expert_locs } = info;
    let MoeTiers { vc, rc, nvme } = tiers;

    let mut gpu_jobs: Vec<(u64, u64, u64, usize, f32)> = Vec::new();
    let mut cpu_ram_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
    let mut nvme_misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
    let mut protected_slots: Vec<usize> = Vec::new();

    for (e, tok_ws) in by_exp {
        let key = ExpertKey { layer: il as u16, expert: e as u16 };
        vc.record_hit(key);
        if let Some(ptrs) = vc.get(key) {
            stats.tier0_vram_hits += tok_ws.len() as u64;
            stats.vram_bytes_read += expert_locs[e].total_bytes() as u64;
            for (bi, w) in tok_ws {
                gpu_jobs.push((ptrs.gate, ptrs.up, ptrs.down, bi, w));
            }
        } else if let Some(slot) = rc.touch(key) {
            stats.tier1_ram_hits += tok_ws.len() as u64;
            stats.ram_bytes_read += expert_locs[e].total_bytes() as u64;
            protected_slots.push(slot);
            cpu_ram_jobs.push((e, slot, tok_ws));
        } else {
            stats.tier2_nvme_misses += tok_ws.len() as u64;
            nvme_misses.push((e, tok_ws));
        }
    }

    // Tier 0: VRAM-resident experts on the GPU, up to 16 jobs per launch.
    let effn_i = effn as i32;
    let dim_q8_rb = q8_1_row_bytes(dim);
    let effn_q8_rb = q8_1_row_bytes(effn);
    let mut j0 = 0usize;
    while j0 < gpu_jobs.len() {
        let cnt = (gpu_jobs.len() - j0).min(16);
        let mut gu = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: [0; 16], n_jobs: cnt as i32, _pad: 0 };
        let mut dn = MoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: cnt as i32, batch_b: b_i32 };
        for k in 0..cnt {
            let (gp, up, dp, bi, w) = gpu_jobs[j0 + k];
            gu.gate[k] = gp;
            gu.up[k] = up;
            gu.tok_bi[k] = bi as i32;
            dn.down[k] = dp;
            dn.weight[k] = w;
            dn.tok_bi[k] = bi as i32;
        }
        let gu_ok = (*gate_ty == *up_ty)
            && kernels.moe_batch_gate_up(
                cuda, *gate_ty, gu, x_q8, ms.moe_gate.ptr, ms.moe_up.ptr, effn_i, dim as i32, stream,
            )?;
        if !gu_ok {
            for k in 0..cnt {
                let (gp, up, _, bi, _) = gpu_jobs[j0 + k];
                let xf = x_norm + (bi * dim * 4) as u64;
                let xq = x_q8 + (bi * dim_q8_rb) as u64;
                let og = ms.moe_gate.ptr + (k * effn * 4) as u64;
                let ou = ms.moe_up.ptr + (k * effn * 4) as u64;
                kernels.gemv(cuda, *gate_ty, gp, xf, xq, og, 0, effn_i, dim as i32, 1, false, stream)?;
                kernels.gemv(cuda, *up_ty, up, xf, xq, ou, 0, effn_i, dim as i32, 1, false, stream)?;
            }
        }
        if down_ty.uses_q8_1_gpu() {
            kernels.swiglu_and_q8_1(cuda, ms.moe_gate.ptr, ms.moe_up.ptr, ms.moe_mid_q8.ptr, effn_i, cnt as i32, stream)?;
            let dn_ok = kernels.moe_batch_down_add(cuda, *down_ty, dn, ms.moe_mid_q8.ptr, x, dim as i32, effn_i, stream)?;
            if !dn_ok {
                for k in 0..cnt {
                    let (_, _, dp, bi, w) = gpu_jobs[j0 + k];
                    let mq = ms.moe_mid_q8.ptr + (k * effn_q8_rb) as u64;
                    kernels.gemv(cuda, *down_ty, dp, 0, mq, ms.moe_tmp.ptr, 0, dim as i32, effn_i, 1, false, stream)?;
                    kernels.vec_axpy(cuda, x + (bi * dim * 4) as u64, ms.moe_tmp.ptr, w, dim as i32, stream)?;
                }
            }
        } else {
            kernels.swiglu(cuda, ms.moe_gate.ptr, ms.moe_up.ptr, (cnt * effn) as i32, stream)?;
            for k in 0..cnt {
                let (_, _, dp, bi, w) = gpu_jobs[j0 + k];
                let mf = ms.moe_gate.ptr + (k * effn * 4) as u64;
                kernels.gemv(cuda, *down_ty, dp, mf, 0, ms.moe_tmp.ptr, 0, dim as i32, effn_i, 1, false, stream)?;
                kernels.vec_axpy(cuda, x + (bi * dim * 4) as u64, ms.moe_tmp.ptr, w, dim as i32, stream)?;
            }
        }
        j0 += cnt;
    }

    // Tier 1 (RAM) and Tier 2 (NVMe -> RAM): evaluated on the CPU.
    if cpu_ram_jobs.is_empty() && nvme_misses.is_empty() {
        return Ok(());
    }
    let x_bytes = batch * dim * 4;
    let x_dst = unsafe { std::slice::from_raw_parts_mut(ms.cpu_x_f32.as_mut_ptr() as *mut u8, x_bytes) };
    cuda.d2h(x_dst, x_norm)?;
    for bi in 0..batch {
        quantize_f32_to_cpu_q8(&ms.cpu_x_f32[bi * dim..(bi + 1) * dim], &mut ms.cpu_q8_rows[bi]);
    }
    ms.cpu_delta[..batch * dim].fill(0.0);

    let has_vnni = cpu_pool.has_vnni;
    let g_rb = gate_ty.row_bytes(dim);
    let u_rb = up_ty.row_bytes(dim);
    let d_rb = down_ty.row_bytes(effn);

    let run_and_promote = |jobs: &mut Vec<(usize, usize, Vec<(usize, f32)>)>,
                           ms: &mut MoeScratch,
                           vc: &mut VramExpertCache,
                           rc: &mut RamExpertCache,
                           stats: &mut RunStats|
     -> Result<(), String> {
        jobs.sort_by_key(|j| j.0);
        let mut promote_list: Vec<(ExpertKey, usize, usize)> = Vec::with_capacity(jobs.len());
        for (e, slot, tok_ws) in jobs.drain(..) {
            let loc = expert_locs[e];
            let (g_raw, u_raw, d_raw) = rc.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
            let nb = tok_ws.len();
            let xs_f32: Vec<&[f32]> = tok_ws.iter().map(|&(bi, _)| &ms.cpu_x_f32[bi * dim..(bi + 1) * dim]).collect();
            let xs_q8: Vec<&[CpuQ8Block]> = tok_ws.iter().map(|&(bi, _)| ms.cpu_q8_rows[bi].as_slice()).collect();

            let gate_ptr = ms.cpu_exp_gate.as_mut_ptr() as usize;
            let up_ptr = ms.cpu_exp_up.as_mut_ptr() as usize;
            cpu_pool.parallel_for(|tid, nt| {
                let chunk = (effn + nt - 1) / nt;
                let r0 = (tid * chunk).min(effn);
                let r1 = (r0 + chunk).min(effn);
                let mut acc_g = vec![0.0f32; nb];
                let mut acc_u = vec![0.0f32; nb];
                for r in r0..r1 {
                    vec_dot_quant_multi_dispatched(has_vnni, *gate_ty, &g_raw[r * g_rb..(r + 1) * g_rb], &xs_f32, &xs_q8, &mut acc_g);
                    vec_dot_quant_multi_dispatched(has_vnni, *up_ty, &u_raw[r * u_rb..(r + 1) * u_rb], &xs_f32, &xs_q8, &mut acc_u);
                    for k in 0..nb {
                        unsafe {
                            *(gate_ptr as *mut f32).add(k * effn + r) = acc_g[k];
                            *(up_ptr as *mut f32).add(k * effn + r) = acc_u[k];
                        }
                    }
                }
            });

            let mut mid_q8s: Vec<Vec<CpuQ8Block>> = Vec::with_capacity(nb);
            for k in 0..nb {
                let mut vq = Vec::with_capacity((effn + 31) / 32);
                for r in 0..effn {
                    let g = ms.cpu_exp_gate[k * effn + r];
                    let u = ms.cpu_exp_up[k * effn + r];
                    ms.cpu_exp_mid[k * effn + r] = (g / (1.0 + (-g).exp())) * u;
                }
                quantize_f32_to_cpu_q8(&ms.cpu_exp_mid[k * effn..(k + 1) * effn], &mut vq);
                mid_q8s.push(vq);
            }
            let ms_f32: Vec<&[f32]> = (0..nb).map(|k| &ms.cpu_exp_mid[k * effn..(k + 1) * effn]).collect();
            let ms_q8: Vec<&[CpuQ8Block]> = mid_q8s.iter().map(|v| v.as_slice()).collect();
            let delta_ptr = ms.cpu_delta.as_mut_ptr() as usize;
            cpu_pool.parallel_for(|tid, nt| {
                let chunk = (dim + nt - 1) / nt;
                let r0 = (tid * chunk).min(dim);
                let r1 = (r0 + chunk).min(dim);
                let mut acc = vec![0.0f32; nb];
                for r in r0..r1 {
                    vec_dot_quant_multi_dispatched(has_vnni, *down_ty, &d_raw[r * d_rb..(r + 1) * d_rb], &ms_f32, &ms_q8, &mut acc);
                    for k in 0..nb {
                        let (bi, w) = tok_ws[k];
                        unsafe {
                            *(delta_ptr as *mut f32).add(bi * dim + r) += acc[k] * w;
                        }
                    }
                }
            });
            promote_list.push((ExpertKey { layer: il as u16, expert: e as u16 }, slot, e));
        }

        for (key, slot, e) in promote_list {
            let loc = expert_locs[e];
            let (g_raw, u_raw, d_raw) = rc.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
            let (promoted, evicted) = vc.maybe_promote_or_swap(cuda, key, g_raw, u_raw, d_raw)?;
            if promoted {
                stats.vram_promotions += 1;
                if let Some(ev_key) = evicted {
                    vc.sync_copy_stream(cuda)?;
                    // Size the demotion by the evicted expert's own layer, not the promoted one's.
                    let ev_loc = loc_of(ev_key.layer, ev_key.expert);
                    let (eg, eu, ed) = vc.demote_slices(ev_loc.gate_bytes, ev_loc.up_bytes, ev_loc.down_bytes);
                    rc.replace_slot_with_demoted(slot, key, ev_key, eg, eu, ed);
                } else {
                    rc.remove(key);
                }
            }
        }
        Ok(())
    };

    let ram_cap = rc.capacity_slots();
    if ram_cap == 0 && !nvme_misses.is_empty() {
        return Err("qwen35moe RAM expert cache has 0 slots; increase --ram-mb".into());
    }

    // If every active expert fits in RAM at once, load all misses first so the CPU pass runs in
    // expert-id order. Otherwise flush between waves so a protected slot is never overwritten.
    let fits_all = protected_slots.len() + nvme_misses.len() <= ram_cap;
    if !fits_all && !cpu_ram_jobs.is_empty() {
        run_and_promote(&mut cpu_ram_jobs, ms, vc, rc, stats)?;
        protected_slots.clear();
    }

    let mut miss_idx = 0usize;
    while miss_idx < nvme_misses.len() {
        let avail_slots = ram_cap.saturating_sub(protected_slots.len());
        if avail_slots == 0 {
            run_and_promote(&mut cpu_ram_jobs, ms, vc, rc, stats)?;
            protected_slots.clear();
            continue;
        }
        let wave_exps = (nvme_misses.len() - miss_idx).min(10).min(avail_slots);
        let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(wave_exps * 3);
        let mut allocd: Vec<(usize, usize)> = Vec::with_capacity(wave_exps);
        for k in 0..wave_exps {
            let (e, _) = &nvme_misses[miss_idx + k];
            let key = ExpertKey { layer: il as u16, expert: *e as u16 };
            let slot = rc
                .try_alloc_slot_lfu(key, &protected_slots, &vc.hit_counts, n_experts)
                .ok_or_else(|| "qwen35moe RAM expert cache exhausted during NVMe wave".to_string())?;
            protected_slots.push(slot);
            let loc = expert_locs[*e];
            let (gp, gc, up, uc, dp, dc) = rc.slot_direct_raw_ptrs(slot);
            raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
            raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
            raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
            allocd.push((*e, slot));
        }
        let (_sub, skips) = nvme.submit_direct_wave(&raw_reqs)?;
        let nvme_bytes = nvme.finish_direct_wave()?;
        stats.nvme_bytes_read += nvme_bytes as u64;
        for (k, (e, slot)) in allocd.into_iter().enumerate() {
            rc.set_head_skips(slot, [skips[k * 3], skips[k * 3 + 1], skips[k * 3 + 2]]);
            let tok_ws = std::mem::take(&mut nvme_misses[miss_idx + k].1);
            cpu_ram_jobs.push((e, slot, tok_ws));
        }
        miss_idx += wave_exps;
        if !fits_all {
            run_and_promote(&mut cpu_ram_jobs, ms, vc, rc, stats)?;
            protected_slots.clear();
        }
    }
    if !cpu_ram_jobs.is_empty() {
        run_and_promote(&mut cpu_ram_jobs, ms, vc, rc, stats)?;
    }

    // Fold the accumulated CPU expert deltas into the GPU residual.
    let delta_bytes = unsafe { std::slice::from_raw_parts(ms.cpu_delta.as_ptr() as *const u8, batch * dim * 4) };
    cuda.h2d(ms.moe_tmp.ptr, delta_bytes)?;
    kernels.vec_add(cuda, x, ms.moe_tmp.ptr, (batch * dim) as i32, stream)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_topk_normalises_kept_weights() {
        let r = qwen35moe_route_topk(&[0.0, 2.0, 1.0, -1.0], 2);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        let s: f32 = r.iter().map(|x| x.1).sum();
        assert!((s - 1.0).abs() < 1e-6);
        // softmax ratio of logits 2 and 1 is e : 1
        assert!((r[0].1 / r[1].1 - std::f32::consts::E).abs() < 1e-4);
    }

    #[test]
    fn route_topk_breaks_ties_toward_lower_index() {
        let r = qwen35moe_route_topk(&[1.0, 1.0, 1.0], 2);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn route_topk_clamps_k() {
        assert_eq!(qwen35moe_route_topk(&[0.5, 0.5], 8).len(), 2);
        assert!(qwen35moe_route_topk(&[], 4).is_empty());
    }

    #[test]
    fn shared_gate_is_a_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!(sigmoid(20.0) > 0.999);
        assert!(sigmoid(-20.0) < 0.001);
    }
}
