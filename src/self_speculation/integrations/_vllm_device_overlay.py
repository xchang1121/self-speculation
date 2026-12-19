"""Zero-sync Triton device fast path for vLLM speculator D3 boundary draft overlay.

Shared across GPU (CUDA) and Ascend NPU runners; falls back cleanly to batched
host readback if Triton is unavailable or fails kernel launch.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


MAX_SLOTS = 64
MAX_CANDS = 64
MAX_BOUND_POOL = 256
MAX_DRAFT_POOL = 16384
MAX_K = 32
SCAN_BLOCK = 64
MAX_LOG_STEPS = 512
NUM_COUNTERS = 8
CAND_META_ROWS = 9
SLOT_STATE_WORDS = 7 + NUM_COUNTERS
RING_DEPTH = 16


def _resolve_stream_getter(device: Any) -> tuple[Any, int]:
    dev_idx = 0 if getattr(device, "index", None) is None else int(device.index)
    if getattr(device, "type", None) == "cuda":
        raw_fn = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
        if callable(raw_fn):
            return raw_fn, dev_idx
    if triton is not None:
        try:
            getter = triton.runtime.driver.active.get_current_stream
            if callable(getter):
                return getter, dev_idx
        except Exception:
            pass
    return (lambda _idx: 0), dev_idx


def _normal_tensor_ctx() -> Any:
    try:
        return torch.inference_mode(False)
    except Exception:
        return nullcontext()


def _jit_device_kernel(fn: Any) -> Any:
    try:
        return triton.jit(
            do_not_specialize=[
                "single_batch_idx",
                "single_state_idx",
                "single_slot",
                "all_token_ids_stride0",
                "result_stride0",
                "width",
                "inject_window",
                "resync_anchor",
            ]
        )(fn)
    except TypeError:
        return triton.jit(fn)


if TRITON_AVAILABLE:

    @_jit_device_kernel
    def _boundary_overlay_kernel(
        dispatch_batch_ptr,
        dispatch_state_ptr,
        dispatch_slot_ptr,
        single_batch_idx: tl.int32,
        single_state_idx: tl.int32,
        single_slot: tl.int32,
        all_token_ids_ptr,
        all_token_ids_stride0,
        total_len_ptr,
        result_ptr,
        result_stride0,
        cand_meta_ptr,
        bound_pool_ptr,
        draft_pool_ptr,
        slot_state_ptr,
        slot_pending_tokens_ptr,
        slot_step_log_ptr,
        width: tl.int32,
        inject_window: tl.int32,
        resync_anchor: tl.int32,
        IS_SINGLE_C: tl.constexpr,
        SCAN_BLOCK_C: tl.constexpr,
        CAND_META_ROWS_C: tl.constexpr,
        MAX_CANDS_C: tl.constexpr,
        MAX_BOUND_POOL_C: tl.constexpr,
        MAX_DRAFT_POOL_C: tl.constexpr,
        MAX_K_C: tl.constexpr,
        MAX_LOG_STEPS_C: tl.constexpr,
        SLOT_STATE_WORDS_C: tl.constexpr,
    ):
        if IS_SINGLE_C:
            batch_idx = single_batch_idx.to(tl.int64)
            state_idx = single_state_idx.to(tl.int64)
            slot = single_slot
        else:
            pid = tl.program_id(0)
            batch_idx = tl.load(dispatch_batch_ptr + pid).to(tl.int64)
            state_idx = tl.load(dispatch_state_ptr + pid).to(tl.int64)
            slot = tl.load(dispatch_slot_ptr + pid).to(tl.int32)
        seq_len = tl.load(total_len_ptr + state_idx).to(tl.int32)

        if seq_len > 0:
            tok_row_ptr = all_token_ids_ptr + state_idx * all_token_ids_stride0
            meta_base = slot * (CAND_META_ROWS_C * MAX_CANDS_C)
            prompt_len_ptr = cand_meta_ptr + meta_base
            bound_off_ptr = cand_meta_ptr + meta_base + MAX_CANDS_C
            bound_len_ptr = cand_meta_ptr + meta_base + 2 * MAX_CANDS_C
            draft_off_ptr = cand_meta_ptr + meta_base + 3 * MAX_CANDS_C
            draft_len_ptr = cand_meta_ptr + meta_base + 4 * MAX_CANDS_C
            fired_ptr = cand_meta_ptr + meta_base + 5 * MAX_CANDS_C
            scan_len_ptr = cand_meta_ptr + meta_base + 6 * MAX_CANDS_C
            last_bound_ptr = cand_meta_ptr + meta_base + 7 * MAX_CANDS_C
            bound_owner_ptr = cand_meta_ptr + meta_base + 8 * MAX_CANDS_C

            bound_base = slot * MAX_BOUND_POOL_C
            draft_base = slot * MAX_DRAFT_POOL_C
            pend_tok_base = slot * MAX_K_C
            st_ptr = slot_state_ptr + slot * SLOT_STATE_WORDS_C
            ctr_ptr = st_ptr + 7
            k_offs = tl.arange(0, MAX_K_C)
            scan_offs = tl.arange(0, SCAN_BLOCK_C)

            # 1. Resolve any pending proposal from a previous step using 1D SIMD compare.
            if tl.load(st_ptr + 2) != 0:
                pend_seq = tl.load(st_ptr + 3)
                if seq_len > pend_seq:
                    pend_len = tl.load(st_ptr + 5)
                    emitted = seq_len - pend_seq
                    cmp_limit = tl.where(emitted < pend_len, emitted, pend_len)
                    in_cmp = k_offs < cmp_limit
                    actual = tl.load(tok_row_ptr + pend_seq + k_offs, mask=in_cmp, other=0).to(tl.int32)
                    pend_toks = tl.load(slot_pending_tokens_ptr + pend_tok_base + k_offs, mask=in_cmp, other=0)
                    accepted = tl.min(tl.where(in_cmp & (actual != pend_toks), k_offs, cmp_limit), axis=0)
                    step_idx = tl.load(st_ptr + 6)
                    if step_idx < MAX_LOG_STEPS_C:
                        log_off = (slot * MAX_LOG_STEPS_C + step_idx) * 3
                        tl.store(slot_step_log_ptr + log_off, pend_len)
                        tl.store(slot_step_log_ptr + log_off + 1, accepted)
                        tl.store(slot_step_log_ptr + log_off + 2, tl.load(st_ptr + 4))
                        tl.store(st_ptr + 6, step_idx + 1)
                    tl.store(ctr_ptr + 5, tl.load(ctr_ptr + 5) + 1)
                    tl.store(ctr_ptr + 6, tl.load(ctr_ptr + 6) + accepted)
                    tl.store(ctr_ptr + 7, tl.load(ctr_ptr + 7) + (pend_len - accepted))
                    tl.store(st_ptr + 2, tl.zeros((), dtype=tl.int32))

            # 2. Skip if we already proposed at this exact sequence length.
            if tl.load(st_ptr + 1) != seq_len:
                num_cands = tl.load(st_ptr + 0)
                c = tl.zeros((), dtype=tl.int32)
                prop_cand = tl.full((), -1, dtype=tl.int32)
                prop_src_off = tl.zeros((), dtype=tl.int32)
                prop_len = tl.zeros((), dtype=tl.int32)
                prop_exhausted = tl.zeros((), dtype=tl.int32)

                while (c < num_cands) & (prop_cand < 0):
                    if tl.load(fired_ptr + c) == 0:
                        b_owner = tl.load(bound_owner_ptr + c)
                        p_len = tl.load(prompt_len_ptr + b_owner)
                        prompt_start = tl.where(p_len < seq_len, p_len, seq_len)
                        b_len = tl.load(bound_len_ptr + b_owner)
                        if (b_len > 0) & ((seq_len - prompt_start) >= b_len):
                            b_off = bound_base + tl.load(bound_off_ptr + b_owner)
                            scan_len = tl.load(scan_len_ptr + b_owner)
                            last_b = tl.load(last_bound_ptr + b_owner)
                            if (scan_len <= 0) | (seq_len < scan_len):
                                search_lo = prompt_start
                                last_b = tl.full((), -1, dtype=tl.int32)
                                need_scan = tl.full((), 1, dtype=tl.int32)
                            elif seq_len > scan_len:
                                s_start = scan_len - b_len + 1
                                search_lo = tl.where(s_start > prompt_start, s_start, prompt_start)
                                need_scan = tl.full((), 1, dtype=tl.int32)
                            else:
                                search_lo = prompt_start
                                need_scan = tl.zeros((), dtype=tl.int32)

                            if need_scan != 0:
                                last_target = tl.load(bound_pool_ptr + b_off + b_len - 1)
                                tile_hi = seq_len - b_len
                                found = tl.full((), -1, dtype=tl.int32)
                                while (tile_hi >= search_lo) & (found < 0):
                                    tile_lo = tile_hi - SCAN_BLOCK_C + 1
                                    tile_lo = tl.where(tile_lo > search_lo, tile_lo, search_lo)
                                    cand_pos = tile_lo + scan_offs
                                    in_tile = cand_pos <= tile_hi
                                    vals = tl.load(
                                        tok_row_ptr + cand_pos + b_len - 1, mask=in_tile, other=0
                                    ).to(tl.int32)
                                    hits_rem = in_tile & (vals == last_target)
                                    while (tl.max(hits_rem.to(tl.int32), axis=0) != 0) & (found < 0):
                                        cur_hit = tl.max(tl.where(hits_rem, cand_pos, -1), axis=0)
                                        ok = tl.full((), 1, dtype=tl.int32)
                                        k = tl.zeros((), dtype=tl.int32)
                                        while (k < (b_len - 1)) & (ok != 0):
                                            if tl.load(tok_row_ptr + cur_hit + k).to(tl.int32) != tl.load(
                                                bound_pool_ptr + b_off + k
                                            ):
                                                ok = tl.zeros((), dtype=tl.int32)
                                            k += 1
                                        if ok != 0:
                                            found = cur_hit
                                        hits_rem = hits_rem & (cand_pos < cur_hit)
                                    tile_hi = tile_lo - 1
                                if found >= 0:
                                    last_b = found
                                tl.store(last_bound_ptr + b_owner, last_b)
                                tl.store(scan_len_ptr + b_owner, seq_len)

                            if last_b >= prompt_start:
                                body_start = last_b + b_len
                                gen_body_len = seq_len - body_start
                                if gen_body_len > inject_window:
                                    tl.store(fired_ptr + c, tl.full((), 1, dtype=tl.int32))
                                    tl.store(ctr_ptr + 3, tl.load(ctr_ptr + 3) + 1)
                                else:
                                    d_off = draft_base + tl.load(draft_off_ptr + c)
                                    d_len = tl.load(draft_len_ptr + c)
                                    pfx_limit = tl.where(gen_body_len < d_len, gen_body_len, d_len)
                                    common = tl.zeros((), dtype=tl.int32)
                                    pfx_ok = tl.full((), 1, dtype=tl.int32)
                                    while (common < pfx_limit) & (pfx_ok != 0):
                                        rem_cmp = pfx_limit - common
                                        chunk_lim = tl.where(rem_cmp < MAX_K_C, rem_cmp, MAX_K_C)
                                        in_pfx = k_offs < chunk_lim
                                        act_v = tl.load(
                                            tok_row_ptr + body_start + common + k_offs, mask=in_pfx, other=0
                                        ).to(tl.int32)
                                        dft_v = tl.load(
                                            draft_pool_ptr + d_off + common + k_offs, mask=in_pfx, other=0
                                        )
                                        chunk_match = tl.min(
                                            tl.where(in_pfx & (act_v != dft_v), k_offs, chunk_lim), axis=0
                                        )
                                        common += chunk_match
                                        if chunk_match < chunk_lim:
                                            pfx_ok = tl.zeros((), dtype=tl.int32)
                                    if common != gen_body_len:
                                        next_state = tl.where(
                                            (resync_anchor > 0) & (d_len > resync_anchor), 2, 1
                                        ).to(tl.int32)
                                        tl.store(fired_ptr + c, next_state)
                                        tl.store(ctr_ptr + 2, tl.load(ctr_ptr + 2) + 1)
                                    else:
                                        rem = d_len - common
                                        if rem <= 0:
                                            tl.store(fired_ptr + c, tl.full((), 1, dtype=tl.int32))
                                        else:
                                            prop_cand = c
                                            prop_src_off = d_off + common
                                            prop_len = tl.where(rem < width, rem, width)
                                            prop_exhausted = tl.where(
                                                (common + prop_len) >= d_len, 1, 0
                                            ).to(tl.int32)
                    c += 1

                # 3. Pass 2: vectorized suffix-anchored resync on diverged candidates (fired == 2).
                if (prop_cand < 0) & (resync_anchor > 0):
                    anchor_last = tl.load(tok_row_ptr + seq_len - 1).to(tl.int32)
                    c = tl.zeros((), dtype=tl.int32)
                    while (c < num_cands) & (prop_cand < 0):
                        if tl.load(fired_ptr + c) == 2:
                            b_owner = tl.load(bound_owner_ptr + c)
                            p_len = tl.load(prompt_len_ptr + b_owner)
                            prompt_start = tl.where(p_len < seq_len, p_len, seq_len)
                            b_len = tl.load(bound_len_ptr + b_owner)
                            last_b = tl.load(last_bound_ptr + b_owner)
                            if (b_len > 0) & (last_b >= prompt_start):
                                gen_body_len = seq_len - (last_b + b_len)
                                if gen_body_len > inject_window:
                                    tl.store(fired_ptr + c, tl.full((), 1, dtype=tl.int32))
                                    tl.store(ctr_ptr + 3, tl.load(ctr_ptr + 3) + 1)
                                elif gen_body_len >= resync_anchor:
                                    d_off = draft_base + tl.load(draft_off_ptr + c)
                                    d_len = tl.load(draft_len_ptr + c)
                                    if d_len > resync_anchor:
                                        tile_hi = d_len - 1
                                        match_end = tl.full((), -1, dtype=tl.int32)
                                        while (tile_hi >= resync_anchor) & (match_end < 0):
                                            tile_lo = tile_hi - SCAN_BLOCK_C + 1
                                            tile_lo = tl.where(tile_lo > resync_anchor, tile_lo, resync_anchor)
                                            cand_pos = tile_lo + scan_offs
                                            in_tile = cand_pos <= tile_hi
                                            vals = tl.load(
                                                draft_pool_ptr + d_off + cand_pos - 1, mask=in_tile, other=0
                                            )
                                            hits_rem = in_tile & (vals == anchor_last)
                                            while (tl.max(hits_rem.to(tl.int32), axis=0) != 0) & (match_end < 0):
                                                cur_hit = tl.max(tl.where(hits_rem, cand_pos, -1), axis=0)
                                                ok = tl.full((), 1, dtype=tl.int32)
                                                k = tl.zeros((), dtype=tl.int32)
                                                while (k < (resync_anchor - 1)) & (ok != 0):
                                                    if tl.load(tok_row_ptr + seq_len - resync_anchor + k).to(
                                                        tl.int32
                                                    ) != tl.load(
                                                        draft_pool_ptr + d_off + cur_hit - resync_anchor + k
                                                    ):
                                                        ok = tl.zeros((), dtype=tl.int32)
                                                    k += 1
                                                if ok != 0:
                                                    match_end = cur_hit
                                                hits_rem = hits_rem & (cand_pos < cur_hit)
                                            tile_hi = tile_lo - 1
                                        if match_end > 0:
                                            rem = d_len - match_end
                                            prop_cand = c
                                            prop_src_off = d_off + match_end
                                            prop_len = tl.where(rem < width, rem, width)
                                            prop_exhausted = tl.where(
                                                (match_end + prop_len) >= d_len, 1, 0
                                            ).to(tl.int32)
                        c += 1

                # 4. Unified vectorized emission for Pass 1 or Pass 2 match.
                if prop_cand >= 0:
                    if prop_exhausted != 0:
                        tl.store(fired_ptr + prop_cand, tl.full((), 1, dtype=tl.int32))
                    out_row_ptr = result_ptr + batch_idx * result_stride0
                    out_mask = k_offs < prop_len
                    out_toks = tl.load(draft_pool_ptr + prop_src_off + k_offs, mask=out_mask, other=0)
                    tl.store(out_row_ptr + k_offs, out_toks.to(result_ptr.dtype.element_ty), mask=out_mask)
                    tl.store(slot_pending_tokens_ptr + pend_tok_base + k_offs, out_toks, mask=out_mask)
                    tl.store(st_ptr + 1, seq_len)
                    tl.store(st_ptr + 2, tl.full((), 1, dtype=tl.int32))
                    tl.store(st_ptr + 3, seq_len)
                    tl.store(st_ptr + 4, prop_cand)
                    tl.store(st_ptr + 5, prop_len)
                    tl.store(ctr_ptr + 0, tl.load(ctr_ptr + 0) + 1)
                    tl.store(ctr_ptr + 1, tl.load(ctr_ptr + 1) + prop_len)
                    if prop_cand > 0:
                        tl.store(ctr_ptr + 4, tl.load(ctr_ptr + 4) + 1)


def _is_device_tensor(tensor: Any, expected_device: Any = None) -> bool:
    device = getattr(tensor, "device", None)
    if device is None or getattr(device, "type", "cpu") == "cpu":
        return False
    return expected_device is None or device == expected_device


class DeviceOverlayEngine:
    """Manage device-resident slot tables and async Triton launches for ``apply_speculator``."""

    def __init__(self, device: torch.device, max_slots: int = MAX_SLOTS) -> None:
        self.device = device
        self.max_slots = max_slots
        self._disabled = False
        self._kernel_verified = False
        self._req_to_slot: dict[str, int] = {}
        self._free_slots: list[int] = list(range(max_slots - 1, -1, -1))
        self._slot_dirty: set[int] = set()
        self._slot_num_cands_cpu: dict[int, int] = {}
        self._slot_layout: dict[int, tuple[tuple[tuple[object, ...], tuple[int, ...], tuple[int, ...], int], ...]] = {}
        self._slot_meta_sig: dict[int, tuple[tuple[str | None, tuple[str, ...], tuple[str, ...]], ...]] = {}
        self._slot_bound_owners: dict[int, list[int]] = {}
        self._ring_idx = 0
        self._initial_pending_meta: dict[
            int, tuple[int, str | None, tuple[str, ...], tuple[str, ...]]
        ] = {}
        self._compiled_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
        self._cached_arena: tuple[Any, Any] | None = None
        self._stream_fn, self._dev_index = _resolve_stream_getter(device)

        with _normal_tensor_ctx():
            def _pin(shape: tuple[int, ...]) -> torch.Tensor:
                try:
                    return torch.zeros(shape, dtype=torch.int32, pin_memory=True)
                except Exception:
                    return torch.zeros(shape, dtype=torch.int32)

            dev = lambda shape: torch.zeros(shape, dtype=torch.int32, device=device)
            self._dispatch_cpu = _pin((RING_DEPTH, 3, max_slots))
            self._pin_non_blocking = bool(self._dispatch_cpu.is_pinned())
            self._dispatch_np = self._dispatch_cpu.numpy()
            self._dispatch_gpu = dev((RING_DEPTH, 3, max_slots))
            self._ring_views = tuple(
                (
                    self._dispatch_np[r],
                    self._dispatch_cpu[r],
                    self._dispatch_gpu[r],
                    self._dispatch_gpu[r, 0],
                    self._dispatch_gpu[r, 1],
                    self._dispatch_gpu[r, 2],
                )
                for r in range(RING_DEPTH)
            )
            self._dummy_dispatch = self._ring_views[0][3]

            self._cand_meta_cpu = _pin((max_slots, CAND_META_ROWS, MAX_CANDS))
            self._cand_meta_np = self._cand_meta_cpu.numpy()
            self._slot_state_cpu = _pin((max_slots, SLOT_STATE_WORDS))
            self._slot_state_np = self._slot_state_cpu.numpy()
            self._bound_cpu = _pin((max_slots, MAX_BOUND_POOL))
            self._bound_np = self._bound_cpu.numpy()
            self._draft_cpu = _pin((max_slots, MAX_DRAFT_POOL))
            self._draft_np = self._draft_cpu.numpy()
            self._pend_tok_cpu = _pin((max_slots, MAX_K))
            self._pend_tok_np = self._pend_tok_cpu.numpy()

            self._cand_meta_gpu = dev((max_slots, CAND_META_ROWS, MAX_CANDS))
            self._slot_state_gpu = dev((max_slots, SLOT_STATE_WORDS))
            self.bound_pool = dev((max_slots, MAX_BOUND_POOL))
            self.draft_pool = dev((max_slots, MAX_DRAFT_POOL))
            self.slot_pending_tokens = dev((max_slots, MAX_K))
            self.slot_step_log = dev((max_slots, MAX_LOG_STEPS, 3))

    def has_slot(self, request_id: str) -> bool:
        return request_id in self._req_to_slot

    def has_any_slots(self) -> bool:
        return bool(self._req_to_slot)

    @staticmethod
    def _unique_boundary_bytes(cands: Sequence[Any]) -> int:
        seen: set[tuple[int, tuple[int, ...]]] = set()
        total = 0
        for cand in cands:
            key = (int(cand.prompt_token_count), cand.boundary_token_ids)
            if key not in seen:
                seen.add(key)
                total += len(cand.boundary_token_ids)
        return total

    def _can_host_bundle(self, state: Any, width: int) -> bool:
        cands = state.candidates
        return (
            width <= MAX_K
            and 0 < len(cands) <= MAX_CANDS
            and self._unique_boundary_bytes(cands) <= MAX_BOUND_POOL
            and sum(len(c.token_ids) for c in cands) <= MAX_DRAFT_POOL
        )

    @staticmethod
    def _bundle_layout(
        state: Any,
    ) -> tuple[tuple[tuple[object, ...], tuple[int, ...], tuple[int, ...], int], ...]:
        return tuple(
            (cand.identity, cand.token_ids, cand.boundary_token_ids, int(cand.prompt_token_count))
            for cand in state.candidates
        )

    @staticmethod
    def _bundle_meta_sig(
        state: Any,
    ) -> tuple[tuple[str | None, tuple[str, ...], tuple[str, ...]], ...]:
        return tuple(
            (cand.candidate_id, cand.candidate_ids, cand.sources)
            for cand in state.candidates
        )

    def _release_slot_meta(self, slot: int) -> None:
        self._slot_num_cands_cpu.pop(slot, None)
        self._slot_layout.pop(slot, None)
        self._slot_meta_sig.pop(slot, None)
        self._slot_bound_owners.pop(slot, None)
        self._initial_pending_meta.pop(slot, None)
        self._slot_dirty.discard(slot)
        self._free_slots.append(slot)

    def _upload_slot(self, slot: int, state: Any, *, reuse_unchanged_prefix: bool = False) -> None:
        cands = state.candidates
        num_cands = len(cands)
        new_layout = self._bundle_layout(state)
        old_layout = self._slot_layout.get(slot) if reuse_unchanged_prefix else None
        unchanged_prefix = 0
        if old_layout is not None:
            limit = min(len(old_layout), len(new_layout))
            while unchanged_prefix < limit and old_layout[unchanged_prefix] == new_layout[unchanged_prefix]:
                unchanged_prefix += 1
        meta = self._cand_meta_np[slot]
        meta[:, :num_cands] = 0
        meta[7, :num_cands] = -1
        b_np, d_np = self._bound_np[slot], self._draft_np[slot]
        b_cur = d_cur = 0
        b_skip = d_skip = 0
        seen_bounds: dict[tuple[int, tuple[int, ...]], tuple[int, int, int]] = {}
        bound_owners: list[int] = []
        for idx, cand in enumerate(cands):
            p_count = int(cand.prompt_token_count)
            b_toks = cand.boundary_token_ids
            bl, dl = len(b_toks), len(cand.token_ids)
            b_key = (p_count, b_toks)
            existing_b = seen_bounds.get(b_key)
            if existing_b is None:
                owner_idx, b_off = idx, b_cur
                seen_bounds[b_key] = (owner_idx, b_off, bl)
                if idx >= unchanged_prefix:
                    b_np[b_cur : b_cur + bl] = b_toks
                b_cur += bl
                scan = state.boundary_scans.get(b_key)
                if scan is not None:
                    meta[6, idx] = int(scan.scanned_length)
                    meta[7, idx] = int(scan.last_boundary_abs)
            else:
                owner_idx, b_off, _ = existing_b
            bound_owners.append(owner_idx)
            meta[0, idx] = p_count
            meta[1, idx] = b_off
            meta[2, idx] = bl
            meta[3, idx] = d_cur
            meta[4, idx] = dl
            meta[5, idx] = 1 if cand.fired else (2 if getattr(cand, "diverged", False) else 0)
            meta[8, idx] = owner_idx
            if idx >= unchanged_prefix:
                d_np[d_cur : d_cur + dl] = cand.token_ids
            d_cur += dl
            if idx + 1 == unchanged_prefix:
                b_skip, d_skip = b_cur, d_cur

        st_np = self._slot_state_np[slot]
        st_np[:] = 0
        st_np[0] = num_cands
        st_np[1] = -1 if state.last_offer_sequence_length is None else int(state.last_offer_sequence_length)
        plen = 0
        if state.pending is not None:
            pend = state.pending
            plen = min(len(pend.token_ids), MAX_K)
            self._initial_pending_meta[slot] = (
                int(pend.candidate_index), pend.candidate_id, tuple(pend.candidate_ids), tuple(pend.sources)
            )
            st_np[2:6] = (1, int(pend.sequence_length), -1, plen)
            self._pend_tok_np[slot, :plen] = pend.token_ids[:plen]
        else:
            self._initial_pending_meta.pop(slot, None)

        nb = self._pin_non_blocking
        if plen > 0:
            self.slot_pending_tokens[slot, :plen].copy_(self._pend_tok_cpu[slot, :plen], non_blocking=nb)
        self._cand_meta_gpu[slot].copy_(self._cand_meta_cpu[slot], non_blocking=nb)
        self._slot_state_gpu[slot].copy_(self._slot_state_cpu[slot], non_blocking=nb)
        if b_cur > b_skip:
            self.bound_pool[slot, b_skip:b_cur].copy_(self._bound_cpu[slot, b_skip:b_cur], non_blocking=nb)
        if d_cur > d_skip:
            self.draft_pool[slot, d_skip:d_cur].copy_(self._draft_cpu[slot, d_skip:d_cur], non_blocking=nb)

        self._slot_num_cands_cpu[slot] = num_cands
        self._slot_layout[slot] = new_layout
        self._slot_meta_sig[slot] = self._bundle_meta_sig(state)
        self._slot_bound_owners[slot] = bound_owners
        self._slot_dirty.discard(slot)

    def prepare_bundle_update(
        self,
        request_id: str,
        store: Any,
        incoming_layout: tuple[tuple[tuple[object, ...], tuple[int, ...], tuple[int, ...], int], ...],
        incoming_meta_sig: tuple[tuple[str | None, tuple[str, ...], tuple[str, ...]], ...] | None = None,
    ) -> bool:
        """Keep unchanged slots without triggering D2H syncs, and settle dirty slots before layout changes."""
        slot = self._req_to_slot.get(request_id)
        if slot is None:
            return False
        unchanged = self._slot_layout.get(slot) == incoming_layout
        if unchanged:
            if incoming_meta_sig is not None and self._slot_meta_sig.get(slot) == incoming_meta_sig:
                return True
            if slot in self._slot_dirty:
                self.sync_request_to_store(request_id, store, release=False)
            if incoming_meta_sig is not None:
                self._slot_meta_sig[slot] = incoming_meta_sig
            state = store.get_request_state(request_id)
            pend = state.pending if state is not None else None
            if pend is not None:
                self._initial_pending_meta[slot] = (
                    int(pend.candidate_index),
                    pend.candidate_id,
                    tuple(pend.candidate_ids),
                    tuple(pend.sources),
                )
                self._slot_state_gpu[slot, 4] = -1
            return True
        if slot in self._slot_dirty:
            self.sync_request_to_store(request_id, store, release=False)
        return False

    def finish_bundle_update(self, request_id: str, store: Any) -> None:
        """Refresh a kept slot in place after store registration, or release it if unhostable."""
        slot = self._req_to_slot.get(request_id)
        if slot is None:
            return
        state = store.get_request_state(request_id)
        if state is not None and self._can_host_bundle(state, MAX_K):
            self._upload_slot(slot, state, reuse_unchanged_prefix=True)
            return
        self._req_to_slot.pop(request_id, None)
        self._release_slot_meta(slot)

    def sync_request_to_store(self, request_id: str, store: Any, *, release: bool = False) -> None:
        slot = self._req_to_slot.get(request_id)
        if slot is None:
            return
        dirty = slot in self._slot_dirty
        self._slot_dirty.discard(slot)
        initial_pending_meta = (
            self._initial_pending_meta.pop(slot, None) if release else self._initial_pending_meta.get(slot)
        )
        num_cands = self._slot_num_cands_cpu.get(slot, 0)
        bound_owners = self._slot_bound_owners.get(slot)
        if release:
            self._req_to_slot.pop(request_id, None)
            self._release_slot_meta(slot)
        if not dirty:
            return

        parts = [self._slot_state_gpu[slot], self.slot_pending_tokens[slot]]
        if num_cands > 0:
            parts.append(self._cand_meta_gpu[slot, 5:8, :num_cands].reshape(-1))
        packed = torch.cat(parts, dim=0).tolist()
        last_offer, has_pending, p_seq, p_cand, p_len, step_count = (int(x) for x in packed[1:7])
        counters = packed[7 : 7 + NUM_COUNTERS]
        cur = SLOT_STATE_WORDS
        pend_all = packed[cur : cur + MAX_K]
        cur += MAX_K
        fired = packed[cur : cur + num_cands] if num_cands > 0 else []
        scan_len = packed[cur + num_cands : cur + 2 * num_cands] if num_cands > 0 else []
        last_bound = packed[cur + 2 * num_cands : cur + 3 * num_cands] if num_cands > 0 else []
        if bound_owners and len(bound_owners) == num_cands:
            for c_idx, owner_idx in enumerate(bound_owners):
                if owner_idx != c_idx and 0 <= owner_idx < num_cands:
                    scan_len[c_idx] = scan_len[owner_idx]
                    last_bound[c_idx] = last_bound[owner_idx]
        steps = self.slot_step_log[slot, :step_count].tolist() if step_count > 0 else []
        if not release:
            self._slot_state_gpu[slot, 6:].zero_()

        store.apply_external_sync(
            request_id,
            fired=fired,
            scan_lengths=scan_len,
            last_boundaries=last_bound,
            last_offer_sequence_length=None if last_offer < 0 else last_offer,
            pending=(tuple(pend_all[:p_len]), p_seq, p_cand) if has_pending else None,
            steps=steps,
            counters=counters,
            initial_pending_meta=initial_pending_meta,
        )

    def sync_all_to_store(self, store: Any, *, release: bool = False) -> None:
        for req_id in list(self._req_to_slot):
            self.sync_request_to_store(req_id, store, release=release)

    def _launch_overlay_kernel(
        self,
        n: int,
        is_single: bool,
        b_ptr: Any,
        s_ptr: Any,
        slot_ptr: Any,
        single_b: int,
        single_s: int,
        single_slot: int,
        tokens_buf: torch.Tensor,
        tok_stride0: int,
        total_len_buf: torch.Tensor,
        result: torch.Tensor,
        res_stride0: int,
        width: int,
        inject_window: int,
        resync_anchor: int,
    ) -> None:
        if self._kernel_verified and self.device.type == "cuda":
            cache_key = (
                is_single,
                result.dtype,
                tokens_buf.dtype,
                total_len_buf.dtype,
                (int(result.data_ptr()) & 15) == 0,
                (int(tokens_buf.data_ptr()) & 15) == 0,
                (int(total_len_buf.data_ptr()) & 15) == 0,
            )
            cached = self._compiled_cache.get(cache_key)
            if cached is not None:
                run_fn, func, pmeta = cached
                try:
                    run_fn(
                        n,
                        1,
                        1,
                        int(self._stream_fn(self._dev_index)),
                        func,
                        pmeta,
                        None,
                        None,
                        None,
                        b_ptr,
                        s_ptr,
                        slot_ptr,
                        single_b,
                        single_s,
                        single_slot,
                        tokens_buf,
                        tok_stride0,
                        total_len_buf,
                        result,
                        res_stride0,
                        self._cand_meta_gpu,
                        self.bound_pool,
                        self.draft_pool,
                        self._slot_state_gpu,
                        self.slot_pending_tokens,
                        self.slot_step_log,
                        width,
                        inject_window,
                        resync_anchor,
                    )
                    return
                except TypeError:
                    self._compiled_cache.pop(cache_key, None)

        compiled = _boundary_overlay_kernel[(n,)](
            b_ptr,
            s_ptr,
            slot_ptr,
            single_b,
            single_s,
            single_slot,
            tokens_buf,
            tok_stride0,
            total_len_buf,
            result,
            res_stride0,
            self._cand_meta_gpu,
            self.bound_pool,
            self.draft_pool,
            self._slot_state_gpu,
            self.slot_pending_tokens,
            self.slot_step_log,
            width,
            inject_window,
            resync_anchor,
            IS_SINGLE_C=is_single,
            SCAN_BLOCK_C=SCAN_BLOCK,
            CAND_META_ROWS_C=CAND_META_ROWS,
            MAX_CANDS_C=MAX_CANDS,
            MAX_BOUND_POOL_C=MAX_BOUND_POOL,
            MAX_DRAFT_POOL_C=MAX_DRAFT_POOL,
            MAX_K_C=MAX_K,
            MAX_LOG_STEPS_C=MAX_LOG_STEPS,
            SLOT_STATE_WORDS_C=SLOT_STATE_WORDS,
            num_warps=1,
        )
        if (
            self.device.type == "cuda"
            and compiled is not None
            and hasattr(compiled, "_init_handles")
            and hasattr(compiled, "run")
            and hasattr(compiled, "function")
            and hasattr(compiled, "packed_metadata")
        ):
            try:
                compiled._init_handles()
                cache_key = (
                    is_single,
                    result.dtype,
                    tokens_buf.dtype,
                    total_len_buf.dtype,
                    (int(result.data_ptr()) & 15) == 0,
                    (int(tokens_buf.data_ptr()) & 15) == 0,
                    (int(total_len_buf.data_ptr()) & 15) == 0,
                )
                self._compiled_cache[cache_key] = (
                    compiled.run,
                    compiled.function,
                    compiled.packed_metadata,
                )
            except Exception:
                pass

    def apply(
        self,
        store: Any,
        matched_rows: list[tuple[int, str, int]],
        tokens_buf: torch.Tensor,
        total_len_buf: torch.Tensor,
        result: torch.Tensor,
        width: int,
    ) -> list[tuple[int, str, int]]:
        if (
            self._disabled
            or not TRITON_AVAILABLE
            or getattr(result, "device", None) != self.device
            or result.ndim != 2
            or result.stride(1) != 1
        ):
            return matched_rows

        cached_arena = self._cached_arena
        if cached_arena is None or cached_arena[0] is not tokens_buf or cached_arena[1] is not total_len_buf:
            if (
                not _is_device_tensor(tokens_buf, self.device)
                or not _is_device_tensor(total_len_buf, self.device)
                or tokens_buf.ndim != 2
                or tokens_buf.stride(1) != 1
                or total_len_buf.ndim != 1
                or total_len_buf.stride(0) != 1
            ):
                return matched_rows
            self._cached_arena = (tokens_buf, total_len_buf)

        dispatched: list[tuple[int, int, int]] = []
        fallback: list[tuple[int, str, int]] = []
        new_slots: list[tuple[str, int]] = []
        track_init = not self._kernel_verified
        pre_dirty = set(self._slot_dirty) if track_init else None
        req_to_slot = self._req_to_slot
        free_slots = self._free_slots
        if len(matched_rows) == 1:
            batch_index, request_id, state_idx = matched_rows[0]
            slot = req_to_slot.get(request_id)
            if slot is None:
                state = store.get_request_state(request_id)
                if state is None or not self._can_host_bundle(state, width) or not free_slots:
                    return matched_rows
                slot = free_slots.pop()
                req_to_slot[request_id] = slot
                self._upload_slot(slot, state)
                if track_init:
                    new_slots.append((request_id, slot))
            dispatched.append((batch_index, state_idx, slot))
        else:
            for batch_index, request_id, state_idx in matched_rows:
                slot = req_to_slot.get(request_id)
                if slot is None:
                    state = store.get_request_state(request_id)
                    if state is None or not self._can_host_bundle(state, width) or not free_slots:
                        fallback.append((batch_index, request_id, state_idx))
                        continue
                    slot = free_slots.pop()
                    req_to_slot[request_id] = slot
                    self._upload_slot(slot, state)
                    if track_init:
                        new_slots.append((request_id, slot))
                dispatched.append((batch_index, state_idx, slot))

        if dispatched:
            n = len(dispatched)
            tok_stride0 = tokens_buf.stride(0)
            res_stride0 = result.stride(0)
            inject_window = store.inject_window
            resync_anchor = int(getattr(store, "resync_anchor_tokens", 0))
            slot_dirty = self._slot_dirty
            try:
                if n == 1:
                    b_idx, s_idx, slot = dispatched[0]
                    slot_dirty.add(slot)
                    dummy = self._dummy_dispatch
                    self._launch_overlay_kernel(
                        1,
                        True,
                        dummy,
                        dummy,
                        dummy,
                        b_idx,
                        s_idx,
                        slot,
                        tokens_buf,
                        tok_stride0,
                        total_len_buf,
                        result,
                        res_stride0,
                        width,
                        inject_window,
                        resync_anchor,
                    )
                else:
                    ring = self._ring_idx
                    self._ring_idx = (ring + 1) & (RING_DEPTH - 1)
                    np_row, cpu_row, gpu_row, b_ptr, s_ptr, slot_ptr = self._ring_views[ring]
                    for idx, (b_idx, s_idx, slot) in enumerate(dispatched):
                        np_row[0, idx], np_row[1, idx], np_row[2, idx] = b_idx, s_idx, slot
                        slot_dirty.add(slot)
                    gpu_row.copy_(cpu_row, non_blocking=self._pin_non_blocking)
                    self._launch_overlay_kernel(
                        n,
                        False,
                        b_ptr,
                        s_ptr,
                        slot_ptr,
                        0,
                        0,
                        0,
                        tokens_buf,
                        tok_stride0,
                        total_len_buf,
                        result,
                        res_stride0,
                        width,
                        inject_window,
                        resync_anchor,
                    )
                self._kernel_verified = True
            except Exception:
                if track_init:
                    self._disabled = True
                    if pre_dirty is not None:
                        self._slot_dirty = pre_dirty
                    for rid, slot in new_slots:
                        req_to_slot.pop(rid, None)
                        self._release_slot_meta(slot)
                    return matched_rows
                raise
        return fallback
