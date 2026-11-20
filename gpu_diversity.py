"""GPU endpoint identifiers and quality-gated solution ROE (paper K=32)."""
import math
import numpy as np
import torch
import triton
import triton.language as tl

_WEIGHT_CACHE = {}
_LOG_COUNT_CACHE = {}

@triton.jit
def _canonical_basin_hash_kernel(
    permutations_ptr,
    route_starts_ptr,
    first_weights_ptr,
    second_weights_ptr,
    output_ptr,
    customers: tl.constexpr,
    nodes: tl.constexpr,
    block: tl.constexpr,
    is_open: tl.constexpr,
    directed: tl.constexpr,
):
    solution = tl.program_id(0)
    position = tl.arange(0, block)
    mask = position < customers
    base = solution * customers
    current = tl.load(
        permutations_ptr + base + position, mask=mask, other=0
    ).to(tl.int64)
    previous = tl.load(
        permutations_ptr + base + position - 1,
        mask=mask & (position > 0),
        other=0,
    ).to(tl.int64)
    starts = tl.load(
        route_starts_ptr + base + position, mask=mask, other=1
    ).to(tl.int1)
    previous = tl.where(starts, 0, previous)
    if directed:
        edge_ids = previous * nodes + current
    else:
        edge_ids = (
            tl.minimum(previous, current) * nodes
            + tl.maximum(previous, current)
        )
    first = tl.sum(
        tl.load(first_weights_ptr + edge_ids, mask=mask, other=0),
        axis=0,
    )
    second = tl.sum(
        tl.load(second_weights_ptr + edge_ids, mask=mask, other=0),
        axis=0,
    )
    if not is_open:
        next_starts = tl.load(
            route_starts_ptr + base + position + 1,
            mask=mask & (position + 1 < customers),
            other=1,
        ).to(tl.int1)
        route_ends = mask & next_starts
        if directed:
            closing_ids = current * nodes
        else:
            closing_ids = current
        first += tl.sum(
            tl.load(
                first_weights_ptr + closing_ids,
                mask=route_ends,
                other=0,
            ),
            axis=0,
        )
        second += tl.sum(
            tl.load(
                second_weights_ptr + closing_ids,
                mask=route_ends,
                other=0,
            ),
            axis=0,
        )
    tl.store(output_ptr + solution * 2, first)
    tl.store(output_ptr + solution * 2 + 1, second)


def _edge_hash_weights(
    nodes: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (nodes, str(device))
    cached = _WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(20260728 + nodes)
    shape = nodes * nodes
    first = rng.integers(
        0, np.iinfo(np.uint64).max, size=shape, dtype=np.uint64
    ).view(np.int64)
    second = rng.integers(
        0, np.iinfo(np.uint64).max, size=shape, dtype=np.uint64
    ).view(np.int64)
    cached = (
        torch.from_numpy(first).to(device=device),
        torch.from_numpy(second).to(device=device),
    )
    _WEIGHT_CACHE[key] = cached
    return cached


def canonical_basin_hashes(
    permutations: torch.Tensor,
    route_starts: torch.Tensor,
    flags,
) -> torch.Tensor:
    """Return canonical dual hashes, using one fused kernel on CUDA."""
    if permutations.ndim != 2 or route_starts.shape != permutations.shape:
        raise ValueError(
            "permutations and route_starts must have shape [solutions, nodes]"
        )
    permutations = permutations.to(torch.int64).contiguous()
    route_starts = route_starts.bool().contiguous()
    solutions, customers = permutations.shape
    nodes = customers + 1
    first_weights, second_weights = _edge_hash_weights(
        nodes, permutations.device
    )
    output = torch.empty(
        (solutions, 2), dtype=torch.int64, device=permutations.device
    )
    _canonical_basin_hash_kernel[(solutions,)](
        permutations,
        route_starts,
        first_weights,
        second_weights,
        output,
        customers=customers,
        nodes=nodes,
        block=triton.next_power_of_2(customers),
        is_open=bool(flags[0]),
        directed=bool(flags[0]) or bool(flags[1]) or bool(flags[3]),
        num_warps=2,
    )
    return output
@triton.jit
def _solution_credit32_kernel(
    ids_ptr,
    values_ptr,
    log_counts_ptr,
    credit_ptr,
    mixed_advantage_ptr,
    stats_ptr,
    member_counts_ptr,
    gate_ptr,
    mix_weight,
    batch: tl.constexpr,
):
    batch_index = tl.program_id(0)
    sample = tl.arange(0, 32)
    id_offsets = sample * batch * 2 + batch_index * 2
    first = tl.load(ids_ptr + id_offsets)
    second = tl.load(ids_ptr + id_offsets + 1)
    values = tl.load(values_ptr + sample * batch + batch_index)

    same_class = (
        (first[:, None] == first[None, :])
        & (second[:, None] == second[None, :])
    )
    member_counts = tl.sum(same_class, axis=1)

    sorted_values = tl.sort(values)
    threshold = tl.sum(
        tl.where(sample == 24, sorted_values, 0.0), axis=0
    )
    gate = values >= threshold
    gated_size = tl.sum(gate, axis=0)
    gated_member_counts = tl.sum(
        same_class & gate[None, :], axis=1
    )
    collision_load = tl.load(
        log_counts_ptr + tl.maximum(gated_member_counts, 1)
    )
    valid_gate = gate & (gated_size > 1)
    credit = tl.where(valid_gate, -collision_load, 0.0)
    gate_mean = tl.sum(credit, axis=0) / tl.maximum(gated_size, 1)
    credit = tl.where(gate, credit - gate_mean, 0.0)

    standard = values - tl.sum(values, axis=0) / 32.0
    standard_rms = tl.sqrt(tl.sum(standard * standard, axis=0) / 32.0)
    credit_rms = tl.sqrt(tl.sum(credit * credit, axis=0) / 32.0)
    has_signal = credit_rms > 1e-8
    scaled_credit = credit * standard_rms / tl.maximum(credit_rms, 1e-8)
    mixed_advantage = tl.where(
        has_signal,
        standard + mix_weight * scaled_credit,
        standard,
    )
    mixed_rms = tl.sqrt(
        tl.sum(mixed_advantage * mixed_advantage, axis=0) / 32.0
    )
    alignment = (
        tl.sum(standard * scaled_credit, axis=0) / 32.0
        / tl.maximum(standard_rms * standard_rms, 1e-8)
    )
    alignment = tl.where(has_signal, alignment, 0.0)
    rms_ratio = mixed_rms / tl.maximum(standard_rms, 1e-8)

    member_counts_float = member_counts.to(tl.float32)
    unique_fraction = tl.sum(1.0 / member_counts_float, axis=0) / 32.0
    collision_probability = (
        tl.sum(member_counts_float - 1.0, axis=0) / (32.0 * 31.0)
    )
    max_mass = tl.max(member_counts_float, axis=0) / 32.0
    gate_rate = gated_size.to(tl.float32) / 32.0
    active = (tl.max(credit, axis=0) - tl.min(credit, axis=0)) > 1e-12

    output_offsets = sample * batch + batch_index
    tl.store(credit_ptr + output_offsets, credit)
    tl.store(mixed_advantage_ptr + output_offsets, mixed_advantage)
    tl.store(member_counts_ptr + output_offsets, member_counts)
    tl.store(gate_ptr + output_offsets, gate)
    tl.store(stats_ptr + 0 * batch + batch_index, unique_fraction)
    tl.store(stats_ptr + 1 * batch + batch_index, collision_probability)
    tl.store(stats_ptr + 2 * batch + batch_index, max_mass)
    tl.store(stats_ptr + 3 * batch + batch_index, gate_rate)
    tl.store(stats_ptr + 4 * batch + batch_index, active.to(tl.float32))
    tl.store(stats_ptr + 5 * batch + batch_index, 1.0)
    tl.store(stats_ptr + 6 * batch + batch_index, alignment)
    tl.store(stats_ptr + 7 * batch + batch_index, rms_ratio)


def _compute_solution_credit32(
    basin_ids: torch.Tensor,
    values: torch.Tensor,
    mix_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    values = values.float().contiguous()
    basin_ids = basin_ids.contiguous()
    batch = values.shape[1]
    credit = torch.empty_like(values)
    mixed_advantage = torch.empty_like(values)
    stats = torch.empty(
        (8, batch), dtype=torch.float32, device=values.device
    )
    member_counts = torch.empty(
        values.shape, dtype=torch.int32, device=values.device
    )
    gate = torch.empty(
        values.shape, dtype=torch.bool, device=values.device
    )
    _solution_credit32_kernel[(batch,)](
        basin_ids,
        values,
        _log_count_table(32, values.device),
        credit,
        mixed_advantage,
        stats,
        member_counts,
        gate,
        mix_weight,
        batch=batch,
        num_warps=4,
    )
    return credit, {
        "unique_fraction": stats[0],
        "collision_probability": stats[1],
        "max_mass": stats[2],
        "gate_rate": stats[3],
        "active_instance_rate": stats[4],
        "confidence": stats[5],
        "_confidence_by_instance": stats[5],
        "_member_counts": member_counts,
        "_quality_gate": gate,
        "_mixed_advantage": mixed_advantage,
        "_credit_alignment": stats[6],
        "_advantage_rms_ratio": stats[7],
    }


def _log_count_table(samples: int, device: torch.device) -> torch.Tensor:
    key = (samples, str(device))
    cached = _LOG_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    # Match the CPU reference's float32 cast after np.log as closely as
    # possible; indexing also avoids launching a logarithm kernel per update.
    values = np.log(
        np.arange(samples + 1, dtype=np.float64).clip(min=1)
    ).astype(np.float32)
    cached = torch.from_numpy(values).to(device=device)
    _LOG_COUNT_CACHE[key] = cached
    return cached

@torch.no_grad()
def solution_credit(ids, rewards, quality_fraction=0.25):
    if rewards.shape[0] == 32 and quality_fraction == 0.25:
        credit, stats = _compute_solution_credit32(ids, rewards, 0.)
        return credit, {k: stats[k].float().mean() for k in
            ['unique_fraction', 'gate_rate', 'active_instance_rate']}
    k = rewards.shape[0]
    same = (ids[:, None] == ids[None, :]).all(-1)
    cutoff = math.ceil((1-quality_fraction)*(k-1)) + 1
    gate = rewards >= rewards.kthvalue(cutoff, dim=0, keepdim=True).values
    counts = (same & gate[None]).sum(1)
    raw = torch.where(gate, -_log_count_table(k, rewards.device)[counts.clamp_min(1)], 0.)
    mean = raw.sum(0, keepdim=True) / gate.sum(0, keepdim=True).clamp_min(1)
    credit = torch.where(gate, raw-mean, 0.)
    return credit, dict(unique_fraction=same.sum(1).float().reciprocal().mean(),
        gate_rate=gate.float().mean(),
        active_instance_rate=((credit.amax(0)-credit.amin(0))>1e-12).float().mean())
