"""Static Basin inference: NPZ instances -> sampled permutations -> GPU Split/Move.

Uses normalized demands (capacity=1), sample/augmentation/instance ordering,
FP16 neural inference and FP32 postprocessing with its existing FP64 fallback.
Outputs best permutations plus route-start masks (customer IDs remain original).
Optional C++ DFS recombines all refined candidates. Timings include first-use JIT.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from routefinder_net_rf import Encoder, Decoder
from gpu_postprocessing import VARIANT_FLAGS, postprocess_variant
from gpu_postprocessing.gpu_validation import validate_physical_solutions


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = checkpoint['run_args']
    config = config if isinstance(config, dict) else vars(config)
    encoder = Encoder(config['encoder_constraint_experts'],
                      config.get('encoder_constraint_expert_dim', 32))
    decoder = Decoder(basin_edge_decision_prior=config.get('basin_edge_decision_prior', True))
    encoder.load_state_dict(checkpoint['encoder'], strict=True)
    decoder.load_state_dict(checkpoint['decoder'], strict=True)
    decoder.shared_context_projection_cache_enabled = True
    return encoder.to(device).eval(), decoder.to(device).eval()


def prepare_data(batch, augment, device):
    """Return [augmentation * instance, N+1, 7], without sample copies."""
    locs = torch.as_tensor(batch['locs'], dtype=torch.float32, device=device)
    b, nodes, _ = locs.shape
    data = torch.zeros(b, nodes, 7, device=device)
    data[..., :2] = locs
    data[:, 1:, 2] = torch.as_tensor(batch['demand_linehaul'], device=device)
    if 'demand_backhaul' in batch:
        data[:, 1:, 2] -= torch.as_tensor(batch['demand_backhaul'], device=device)
    data[..., 4] = -1
    data[..., 6] = -1
    if 'time_windows' in batch:
        data[..., 3:5] = torch.as_tensor(batch['time_windows'], device=device)
        data[..., 5] = torch.as_tensor(batch['service_time'], device=device)
    if 'distance_limit' in batch:
        data[..., 6] = torch.as_tensor(batch['distance_limit'], device=device).reshape(b, 1)
    if augment == 8:
        x, y = locs.unbind(-1)
        data = data.repeat(8, 1, 1)
        data[..., :2] = torch.cat([torch.stack(pair, -1) for pair in
            [(x,y), (1-x,y), (x,1-y), (1-x,1-y),
             (y,x), (1-y,x), (y,1-x), (1-y,1-x)]])
    return data


@torch.inference_mode()
def rollout(encoder, decoder, data, flags, samples, temperature):
    base, nodes, _ = data.shape
    n = nodes - 1
    td = dict(locs=data[..., :2], demand=data[..., 2:3],
              time_windows=data[..., 3:6], distance_limit=data[..., 6:7],
              flags=data.new_tensor(flags).expand(base, -1))
    demand = data[..., 2]
    positive = demand.clamp_min(0).sum(1).repeat(samples)
    negative = (-demand).clamp_min(0).sum(1).repeat(samples)
    work = torch.maximum(positive, negative)
    vehicles = torch.ceil(work - 1e-6).clamp_min(1)
    target = vehicles.clamp_max(n)
    context = torch.stack([vehicles/n, target/n, (target-vehicles)/n, work/target], -1)
    count = base * samples
    index = torch.arange(count, device=data.device)
    mask = torch.zeros(count, nodes, dtype=torch.bool, device=data.device)
    mask[:, 0] = True
    first = torch.zeros(count, dtype=torch.long, device=data.device)
    actions = torch.empty(count, n, dtype=torch.int32, device=data.device)
    with torch.autocast('cuda', dtype=torch.float16):
        embeddings, graph = encoder(td)
        decoder.build_cache(embeddings, repeats=samples, graph_embeddings=graph)
        state = dict(first_node=first, current_node=first, mask=mask, vehicle_context=context)
        for step in range(n):
            logits = decoder(state, embeddings, graph) / temperature
            action = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
            actions[:, step] = action
            mask[index, action] = True
            selected = demand[index % base, action]
            positive -= selected.clamp_min(0)
            negative += selected.clamp_max(0)
            context[:, 3] = torch.maximum(positive, negative).clamp_min(0) / target
            state['current_node'] = action
    decoder.clear_cache()
    return actions


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANT_FLAGS, required=True)
    parser.add_argument('--output', type=Path, required=True, help='NPZ path; metadata saved alongside as JSON')
    parser.add_argument('--instances', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--augment', type=int, choices=[1, 8], default=8)
    parser.add_argument('--samples', type=int, required=True, help='samples per augmentation')
    parser.add_argument('--temperature', type=float, default=1.6)
    parser.add_argument('--moves', type=int, default=20)
    parser.add_argument('--move-chunk', type=int, default=256)
    parser.add_argument('--seed', type=int, default=19971023)
    parser.add_argument('--dfs', action=argparse.BooleanOptionalAction, default=False,
                        help='enable C++ LP-bound DFS recombination (default: off)')
    parser.add_argument('--dfs-pool-size', type=int, default=3200,
                        help='maximum unique route customer sets; 0 means unlimited')
    parser.add_argument('--dfs-seconds', type=float, default=10.,
                        help='search time per instance, excluding LP/preparation; 0 means unlimited')
    parser.add_argument('--dfs-workers', type=int, default=16)
    parser.add_argument('--dfs-node-limit', type=int, default=0, help='0 means unlimited')
    parser.add_argument('--dfs-bound', choices=['lp', 'lp_eq'], default='lp')
    args = parser.parse_args()
    if min(args.instances, args.batch_size, args.samples, args.move_chunk) < 1 or args.temperature <= 0 or args.moves < 0:
        parser.error('counts and temperature must be positive; moves must be nonnegative')
    if args.output.suffix != '.npz':
        parser.error('--output must end in .npz')
    if args.dfs_pool_size < 0 or args.dfs_seconds < 0 or args.dfs_node_limit < 0 or not 1 <= args.dfs_workers <= 25:
        parser.error('invalid DFS budget; workers must be 1..25')
    if args.dfs:
        from dfs import recombine
    device = torch.device('cuda')
    torch.set_num_threads(1)
    started = time.perf_counter()
    encoder, decoder = load_model(args.checkpoint, device)
    # Match the original evaluator: model initialization must not consume sampling RNG.
    torch.manual_seed(args.seed)
    with np.load(args.data) as source:
        if len(source['locs']) < args.instances:
            raise ValueError('dataset has fewer instances than requested')
        dataset = {key: source[key][:args.instances] for key in source.files}
    flags = VARIANT_FLAGS[args.variant]
    blocks = {key: [] for key in ['costs', 'permutations', 'route_starts']}
    if args.dfs:
        if dataset['locs'].shape[1] > 1025:
            raise ValueError('C++ DFS supports at most 1024 customers')
        blocks.update({key: [] for key in ['move_costs', 'dfs_source_costs', 'dfs_bound_objectives',
            'dfs_unique_counts', 'dfs_extracted_counts', 'dfs_expanded_states',
            'dfs_proven_optimal', 'dfs_lp_seconds', 'dfs_search_seconds']})
    timings = dict(prepare=0., rollout=0., postprocess=0., select_validate_transfer=0.)
    if args.dfs:
        timings['dfs_transfer_pool_lp_search'] = 0.
    for begin in range(0, args.instances, args.batch_size):
        batch = {key: value[begin:begin+args.batch_size] for key, value in dataset.items()}
        b = len(batch['locs'])
        torch.cuda.synchronize()
        tick = time.perf_counter()
        data = prepare_data(batch, args.augment, device)
        torch.cuda.synchronize()
        timings['prepare'] += time.perf_counter() - tick
        tick = time.perf_counter()
        permutations = rollout(encoder, decoder, data, flags, args.samples, args.temperature)
        torch.cuda.synchronize()
        timings['rollout'] += time.perf_counter() - tick
        tick = time.perf_counter()
        result = postprocess_variant(args.variant, data, permutations, max_moves=args.moves,
            precision='float32', workload='inference', solution_chunk_size=args.move_chunk,
            move_solution_chunk_size=args.move_chunk)
        torch.cuda.synchronize()
        timings['postprocess'] += time.perf_counter() - tick
        tick = time.perf_counter()
        best = result.costs.reshape(-1, b).argmin(0) * b + torch.arange(b, device=device)
        chosen_data = data[best % len(data)]
        valid = validate_physical_solutions(chosen_data, result.permutations[best], result.route_starts[best], flags)
        if not valid.all().item():
            raise RuntimeError('postprocessing returned an infeasible solution')
        chosen = {key: getattr(result, key)[best].cpu().numpy()
                  for key in ['costs', 'permutations', 'route_starts']}
        torch.cuda.synchronize()
        timings['select_validate_transfer'] += time.perf_counter() - tick
        if args.dfs:
            tick = time.perf_counter()
            fused = recombine(result.permutations.cpu().numpy(), result.route_starts.cpu().numpy(),
                result.costs.cpu().numpy(), data[..., :2].cpu().numpy(), args.augment,
                args.dfs_pool_size, args.dfs_seconds, args.dfs_workers, args.dfs_node_limit,
                args.dfs_bound, flags[0])
            timings['dfs_transfer_pool_lp_search'] += time.perf_counter() - tick
            tick = time.perf_counter()
            blocks['move_costs'].append(chosen['costs'])
            for key, value in fused.items():
                if key in chosen:
                    chosen[key] = value
                else:
                    blocks['dfs_' + key].append(value)
            # Customer IDs retain their original meaning after augmentation.
            valid = validate_physical_solutions(data[:b],
                torch.as_tensor(chosen['permutations'], device=device, dtype=torch.int32),
                torch.as_tensor(chosen['route_starts'], device=device), flags)
            if not valid.all().item():
                raise RuntimeError('DFS returned an infeasible solution')
            torch.cuda.synchronize()
            timings['select_validate_transfer'] += time.perf_counter() - tick
        for key, value in chosen.items():
            blocks[key].append(value)
        del result, permutations, data
        print(f'{begin+b}/{args.instances}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.concatenate(value) for key, value in blocks.items()}
    np.savez_compressed(args.output, **arrays)
    elapsed = time.perf_counter() - started
    report = dict(config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        checkpoint_sha256=sha256(args.checkpoint), data_sha256=sha256(args.data),
        mean_cost=float(arrays['costs'].mean()), stage_seconds=timings,
        end_to_end_seconds=elapsed, seconds_per_instance=elapsed/args.instances,
        timing_scope='load + solve + validate + save NPZ; includes JIT, excludes hashing; batched wall time',
        device=torch.cuda.get_device_name(), torch_version=torch.__version__)
    if args.dfs:
        report.update(mean_move_cost=float(arrays['move_costs'].mean()),
            dfs_pool_proven_fraction=float(arrays['dfs_proven_optimal'].mean()),
            dfs_mean_lp_seconds=float(arrays['dfs_lp_seconds'].mean()),
            dfs_mean_search_seconds=float(arrays['dfs_search_seconds'].mean()))
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print('=' * 20)
    print(f'Move Cost: {report["mean_move_cost"]:.3f}')
    print(f'DFS Cost: {report["mean_cost"]:.3f}')
    print('=' * 20)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
