"""Refined-cost REINFORCE, REP, solution/route ROE and optional action entropy.

Diversity is detached, gated and scaled independently to the cost advantage.
Route identities are exact customer sets; solution identities use dual hashes.
"""
import math
import torch
import torch.nn.functional as F
from gpu_diversity import canonical_basin_hashes, solution_credit

_BITS_PER_WORD = 63

def physical_edge_adjacency(
    permutations: torch.Tensor,
    route_starts: torch.Tensor,
    flags,
) -> torch.Tensor:
    """Return canonical physical-edge indicators with shape `[Q,V,V]`."""
    if permutations.ndim != 2 or route_starts.shape != permutations.shape:
        raise ValueError(
            "permutations and route_starts must have shape [solutions,nodes]"
        )
    current = permutations.to(torch.int64)
    starts = route_starts.bool()
    solutions, customers = current.shape
    nodes = customers + 1
    previous = torch.cat(
        (
            torch.zeros(
                solutions, 1, dtype=torch.int64, device=current.device
            ),
            current[:, :-1],
        ),
        dim=1,
    )
    previous = torch.where(starts, torch.zeros_like(previous), previous)
    is_open = bool(flags[0])
    directed = is_open or bool(flags[1]) or bool(flags[3])
    adjacency = torch.zeros(
        solutions, nodes * nodes, dtype=torch.bool, device=current.device
    )
    adjacency.scatter_(1, previous * nodes + current, True)
    if not is_open:
        route_ends = torch.cat(
            (
                starts[:, 1:],
                torch.ones(
                    solutions, 1, dtype=torch.bool, device=current.device
                ),
            ),
            dim=1,
        )
        adjacency.scatter_(1, current * nodes, route_ends)
    adjacency = adjacency.view(solutions, nodes, nodes)
    if not directed:
        adjacency = adjacency | adjacency.transpose(1, 2)
    return adjacency


def mean_endpoint_edge_frequency(edge_adjacency: torch.Tensor) -> torch.Tensor:
    """Average all K refined endpoint edge sets into one soft target."""
    if edge_adjacency.ndim != 4 or edge_adjacency.shape[0] == 0:
        raise ValueError("edge_adjacency must have shape [K,B,V,V], K > 0")
    if edge_adjacency.shape[-1] != edge_adjacency.shape[-2]:
        raise ValueError("edge_adjacency must contain square matrices")
    return (edge_adjacency.sum(dim=0, dtype=torch.float32) / edge_adjacency.shape[0]).detach()


def _customer_edge_mask(nodes: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones(nodes, nodes, dtype=torch.bool, device=device)
    mask[0, :] = False
    mask[:, 0] = False
    mask.fill_diagonal_(False)
    return mask


def _balanced_soft_binary_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    labels = labels.to(logits.dtype)
    mask = mask.to(logits.dtype)
    positive_weight = labels * mask
    negative_weight = (1 - labels) * mask
    positive = (
        F.softplus(-logits) * positive_weight
    ).sum() / positive_weight.sum().clamp_min(1)
    negative = (
        F.softplus(logits) * negative_weight
    ).sum() / negative_weight.sum().clamp_min(1)
    return 0.5 * (positive + negative)
def _quality_gate(values: torch.Tensor, quality_fraction: float) -> torch.Tensor:
    position = (1.0 - quality_fraction) * (values.shape[0] - 1)
    upper_index = math.ceil(position)
    threshold = torch.kthvalue(
        values, k=upper_index + 1, dim=0, keepdim=True
    ).values
    return values >= threshold


def exact_unordered_route_masks(
    permutations: torch.Tensor,
    route_starts: torch.Tensor,
    *,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode complete vehicle customer sets as exact multiword bitmasks.

    Args:
        permutations: Customer permutations with shape ``[P, B, N]`` and
            one-based customer indices.
        route_starts: Boolean route-start flags with the same shape.

    Returns:
        ``masks`` with shape ``[P, B, N, ceil(N / 63)]`` and ``route_sizes``
        with shape ``[P, B, N]``.  Only the first
        ``route_starts.sum(-1)`` slots are valid; remaining slots are zero.
    """
    if permutations.ndim != 3 or route_starts.shape != permutations.shape:
        raise ValueError("permutations and route_starts must have shape [P,B,N]")
    samples, batch, nodes = permutations.shape
    if permutations.dtype not in (torch.int32, torch.int64):
        raise ValueError("permutations must use an integer dtype")
    word_count = (nodes + _BITS_PER_WORD - 1) // _BITS_PER_WORD

    customers = permutations.to(torch.int64) - 1
    if validate:
        if not bool(torch.all(route_starts[..., 0]).item()):
            raise ValueError("the first customer of every solution must start a route")
        if bool(((customers < 0) | (customers >= nodes)).any().item()):
            raise ValueError("permutations contain an out-of-range customer")
        # A permutation check also prevents additive bitmask construction from
        # silently accepting the same customer twice in a route.
        expected = torch.arange(nodes, device=customers.device)
        if not bool(
            torch.all(torch.sort(customers, dim=-1).values == expected).item()
        ):
            raise ValueError("each solution must be a permutation of all customers")

    route_ids = route_starts.to(torch.int64).cumsum(dim=-1) - 1
    masks = torch.zeros(
        (samples, batch, nodes, word_count),
        dtype=torch.int64,
        device=permutations.device,
    )
    route_sizes = torch.zeros(
        (samples, batch, nodes),
        dtype=torch.int64,
        device=permutations.device,
    )
    ones = torch.ones_like(customers)
    route_sizes.scatter_add_(2, route_ids, ones)
    for word in range(word_count):
        begin = word * _BITS_PER_WORD
        local = customers - begin
        belongs = (local >= 0) & (local < _BITS_PER_WORD)
        bits = torch.bitwise_left_shift(
            torch.ones_like(local), local.clamp(min=0, max=_BITS_PER_WORD - 1)
        )
        masks[..., word].scatter_add_(
            2, route_ids, torch.where(belongs, bits, torch.zeros_like(bits))
        )
    return masks, route_sizes


def _route_member_counts(
    masks: torch.Tensor,
    route_sizes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Count identical route sets within each instance using GPU sorting."""
    samples, batch, nodes, word_count = masks.shape
    length = samples * nodes
    keys = masks.permute(1, 0, 2, 3).reshape(batch, length, word_count)
    sizes = route_sizes.permute(1, 0, 2).reshape(batch, length)
    valid = sizes > 0

    # Stable least-to-most-significant passes give an exact lexicographic
    # ordering without packing the words into a probabilistic hash.
    order = torch.argsort(keys[..., 0], dim=1, stable=True)
    for word in range(1, word_count):
        word_after_lower = keys[..., word].gather(1, order)
        word_order = torch.argsort(word_after_lower, dim=1, stable=True)
        order = order.gather(1, word_order)
    sorted_keys = keys.gather(
        1, order[..., None].expand(-1, -1, word_count)
    )
    sorted_valid = valid.gather(1, order)

    same_previous = torch.zeros_like(sorted_valid)
    same_previous[:, 1:] = (
        sorted_valid[:, 1:]
        & sorted_valid[:, :-1]
        & (sorted_keys[:, 1:] == sorted_keys[:, :-1]).all(dim=-1)
    )
    run_start = sorted_valid & ~same_previous
    run_ids = run_start.to(torch.int64).cumsum(dim=1) - 1
    safe_run_ids = run_ids.clamp_min(0)
    counts_by_run = torch.zeros_like(sizes)
    counts_by_run.scatter_add_(1, safe_run_ids, sorted_valid.to(torch.int64))
    sorted_counts = counts_by_run.gather(1, safe_run_ids)
    sorted_counts = torch.where(
        sorted_valid, sorted_counts, torch.zeros_like(sorted_counts)
    )
    member_counts = torch.zeros_like(sizes).scatter(1, order, sorted_counts)
    unique_counts = run_start.sum(dim=1)
    total_routes = valid.sum(dim=1)
    return member_counts, unique_counts, total_routes


def compute_route_set_entropy_credit_gpu(
    permutations: torch.Tensor,
    route_starts: torch.Tensor,
    values: torch.Tensor,
    quality_fraction: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute quality-gated trajectory credit from complete route sets.

    Frequencies are estimated from all ``P`` trajectories, not only from the
    quality gate.  Larger ``values`` are better.  The returned credit has shape
    ``[P, B]``, is zero outside the gate, and sums to zero inside each gate.
    """
    if not 0 < quality_fraction <= 1:
        raise ValueError("quality_fraction must be in (0, 1]")
    if values.ndim != 2:
        raise ValueError("values must have shape [P,B]")
    if permutations.shape[:2] != values.shape:
        raise ValueError("permutation leading dimensions must match values")
    if permutations.device != values.device or route_starts.device != values.device:
        raise ValueError("all inputs must be on the same device")

    # The deterministic postprocessor already guarantees permutations and
    # valid route starts.  Avoid device synchronizations in the training path.
    masks, route_sizes = exact_unordered_route_masks(
        permutations, route_starts, validate=False
    )
    samples, batch, nodes = route_sizes.shape
    member_counts, unique_counts, total_routes = _route_member_counts(
        masks, route_sizes
    )
    counts = member_counts.reshape(batch, samples, nodes).permute(1, 0, 2)
    sizes = route_sizes
    totals = total_routes[None, :, None].clamp_min(1).float()
    route_surprisal = torch.where(
        sizes > 0,
        torch.log(totals / counts.clamp_min(1).float()),
        torch.zeros((), dtype=torch.float32, device=values.device),
    )
    raw_credit = (
        route_surprisal * sizes.float() / float(nodes)
    ).sum(dim=-1)

    gate = _quality_gate(values.float(), quality_fraction)
    gated_sizes = gate.sum(dim=0).clamp_min(1)
    # Only gated entries should contribute to the mean.
    gate_mean = (
        (raw_credit * gate).sum(dim=0, keepdim=True)
        / gated_sizes[None, :]
    )
    credit = torch.where(gate, raw_credit - gate_mean, torch.zeros_like(raw_credit))

    flat_counts = member_counts
    flat_valid = flat_counts > 0
    collision_numerator = torch.where(
        flat_valid, flat_counts - 1, torch.zeros_like(flat_counts)
    ).sum(dim=1).float()
    collision_denominator = (
        total_routes * (total_routes - 1)
    ).clamp_min(1).float()
    collision = collision_numerator / collision_denominator
    singleton = ((flat_counts == 1) & flat_valid).sum(dim=1).float()
    singleton_fraction = singleton / total_routes.clamp_min(1).float()
    duplicate_fraction = 1.0 - (
        unique_counts.float() / total_routes.clamp_min(1).float()
    )
    credit_rms = credit.square().mean(dim=0).sqrt()
    active = credit_rms > 1e-8
    return credit, {
        "unique_route_sets": unique_counts.float().mean(),
        "route_occurrences": total_routes.float().mean(),
        "duplicate_occurrence_fraction": duplicate_fraction.mean(),
        "singleton_occurrence_fraction": singleton_fraction.mean(),
        "collision_probability": collision.mean(),
        "gate_rate": gate.float().mean(),
        "active_instance_rate": active.float().mean(),
        "credit_rms": credit_rms.mean(),
        "_quality_gate": gate,
        "_raw_credit": raw_credit,
    }


def add_route_set_entropy_advantage(
    advantage: torch.Tensor,
    route_credit: torch.Tensor,
    weight: float,
    scale_reference: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """RMS-normalize route credit and add it to the quality advantage."""
    if advantage.shape != route_credit.shape:
        raise ValueError("advantage and route_credit must have identical shapes")
    reference = advantage if scale_reference is None else scale_reference
    if reference.shape != advantage.shape:
        raise ValueError("scale_reference must have the same shape as advantage")
    target_scale = reference.float().square().mean(dim=0, keepdim=True).sqrt()
    route_scale = route_credit.float().square().mean(dim=0, keepdim=True).sqrt()
    has_signal = route_scale > 1e-8
    scaled = route_credit * target_scale / route_scale.clamp_min(1e-8)
    mixed = torch.where(has_signal, advantage + weight * scaled, advantage)
    alignment = (
        (reference.float() * scaled.float()).mean(dim=0)
        / target_scale.squeeze(0).square().clamp_min(1e-8)
    )
    return mixed, {
        "scaled_credit_rms": scaled.float().square().mean(dim=0).sqrt().mean(),
        "quality_alignment": torch.where(
            has_signal.squeeze(0), alignment, torch.zeros_like(alignment)
        ).mean(),
        "advantage_rms_ratio": (
            mixed.float().square().mean(dim=0).sqrt()
            / advantage.float().square().mean(dim=0).sqrt().clamp_min(1e-8)
        ).mean(),
    }

def training_loss(log_probs, entropy, shared_scores, refined, flags,
                  samples, rep=0.1, sroe=1., rroe=0., ae=0., quality_fraction=0.25):
    rewards = -refined.costs.detach().float().reshape(samples, -1)
    standard = rewards - rewards.mean(0, keepdim=True)
    advantage = standard
    stats = dict(mean_cost=-rewards.mean(), best_cost=-rewards.amax(0).mean())
    p, starts = refined.permutations, refined.route_starts
    with torch.no_grad():
        if sroe:
            ids = canonical_basin_hashes(p, starts, flags).reshape(samples, -1, 2)
            credit, metrics = solution_credit(ids, rewards, quality_fraction)
            advantage, _ = add_route_set_entropy_advantage(advantage, credit, sroe, standard)
            stats.update({'sroe_'+k: v for k,v in metrics.items()})
        if rroe:
            shape = (*rewards.shape, p.shape[-1])
            credit, metrics = compute_route_set_entropy_credit_gpu(
                p.reshape(shape), starts.reshape(shape), rewards, quality_fraction)
            advantage, _ = add_route_set_entropy_advantage(advantage, credit, rroe, standard)
            stats.update({'rroe_'+k: metrics[k] for k in
                ['unique_route_sets','gate_rate','active_instance_rate']})
    policy = -(log_probs * advantage.reshape(-1, 1)).mean()
    rep_loss = policy.new_zeros(())
    if rep:
        with torch.no_grad():
            edges = physical_edge_adjacency(p, starts, flags)
            target = mean_endpoint_edge_frequency(edges.reshape(samples, -1, *edges.shape[-2:]))
        rep_loss = _balanced_soft_binary_loss(shared_scores, target,
            _customer_edge_mask(target.shape[-1], target.device)[None])
    loss = policy + rep * rep_loss - ae * entropy
    stats.update(loss=loss.detach(), policy_loss=policy.detach(), rep_loss=rep_loss.detach())
    if ae:
        stats['action_entropy'] = entropy.detach()
    return loss, stats
