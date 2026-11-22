"""Evaluate XML100 NPZ (names/coords/demands/capacities/optima) with integer costs.

Network inputs follow training: raw coordinates / 1000 and demands / capacity.
An original-unit TSPLIB EUC_2D matrix is supplied to every GPU search stage.
Optional DFS uses the same integer route costs, not Euclidean recomputation.
Best solutions receive an independent CPU audit using raw integer inputs.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import load_model, prepare_data, rollout, sha256
from gpu_postprocessing import postprocess_variant


def audit_solutions(coordinates, demands, capacities, permutations, starts):
    """Check exact customer coverage/capacity and independently sum rounded edges."""
    batch, nodes = demands.shape
    n = nodes - 1
    if permutations.shape != (batch, n) or starts.shape != permutations.shape:
        raise ValueError('solution shapes do not match inputs')
    if not np.array_equal(np.sort(permutations, axis=1), np.broadcast_to(np.arange(1,n+1), (batch,n))):
        raise ValueError('solution does not visit each customer exactly once')
    if not np.isin(starts, [0,1]).all() or not starts[:,0].all():
        raise ValueError('invalid route-start flags')
    costs = []
    for xy, q, cap, order, boundaries in zip(coordinates, demands, capacities, permutations, starts):
        cost = 0
        for route in np.split(order, np.flatnonzero(boundaries)[1:]):
            if q[route].sum() > cap:
                raise ValueError('route exceeds original integer capacity')
            vertices = np.r_[0, route, 0]
            differences = np.diff(xy[vertices].astype(np.float64), axis=0)
            cost += int(np.floor(np.linalg.norm(differences, axis=1)+.5).sum())
        costs.append(cost)
    return np.asarray(costs, dtype=np.int64)


def summarize(costs, optima):
    gaps = 100 * (costs.astype(np.float64) / optima - 1)
    return dict(instances=len(costs), mean_cost=float(costs.mean()),
                mean_gap_percent=float(gaps.mean()), median_gap_percent=float(np.median(gaps)),
                p90_gap_percent=float(np.quantile(gaps,.9)), max_gap_percent=float(gaps.max()),
                optimal_hits=int((costs==optima).sum()), optimal_hit_percent=float(100*(costs==optima).mean()))


def candidate_route_costs(distances, permutations, starts):
    """Recompute canonical route-end costs from final candidates and the matrix.

    Do not forward move-engine scratch buffers: they can retain entries at old
    route boundaries after routes change. Integer prefix sums are exact here.
    """
    order=permutations.long()
    starts=starts.bool()
    base=torch.arange(len(order),device=order.device)[:,None] % len(distances)
    previous=torch.cat((torch.zeros_like(order[:,:1]),order[:,:-1]),dim=1)
    previous=previous.masked_fill(starts,0)
    ends=torch.cat((starts[:,1:],torch.ones_like(starts[:,:1])),dim=1)
    edges=distances[base,previous,order]+distances[base,order,0]*ends
    prefix=edges.cumsum(1)
    before=torch.where(starts,prefix-edges,0).cummax(1).values
    return (prefix-before).masked_fill(~ends,0)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new output directory')
    parser.add_argument('--instances', type=int, default=10000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--augment', type=int, choices=[1,8], default=8)
    parser.add_argument('--temperature', type=float, default=1.6)
    parser.add_argument('--moves', type=int, default=20)
    parser.add_argument('--seed', type=int, default=19971023)
    parser.add_argument('--dfs', action='store_true')
    parser.add_argument('--dfs-pool-size', type=int, default=3200)
    parser.add_argument('--dfs-seconds', type=float, default=10.)
    parser.add_argument('--dfs-workers', type=int, default=16)
    parser.add_argument('--compare-to', type=Path, help='verify replay against a prior no-DFS run')
    args = parser.parse_args()
    if min(args.instances,args.batch_size,args.samples)<1 or args.temperature<=0 or args.moves<0:
        parser.error('counts/temperature must be positive and moves nonnegative')
    if args.dfs_pool_size<0 or args.dfs_seconds<0 or not 1<=args.dfs_workers<=25:
        parser.error('invalid DFS budget or worker count')
    if args.dfs:
        from dfs import recombine
    if args.compare_to:
        previous=json.loads((args.compare_to/'protocol.json').read_text())
        for key in ['instances','batch_size','samples','augment','temperature','moves','seed']:
            if previous['config'][key]!=getattr(args,key):
                parser.error(f'comparison run has a different {key}')
        if previous['checkpoint_sha256']!=sha256(args.checkpoint) or previous['data_sha256']!=sha256(args.data):
            parser.error('comparison run has a different checkpoint or dataset')
    if args.output.exists():
        parser.error('output directory already exists; choose a new directory')
    with np.load(args.data) as source:
        dataset={key:source[key][:args.instances] for key in ['names','coords','demands','capacities','optima']}
    names, xy, q, cap, opt = (dataset[key] for key in ['names','coords','demands','capacities','optima'])
    if len(names)!=args.instances or len(set(names.tolist()))!=len(names):
        raise ValueError('dataset is too small or has duplicate names')
    if xy.shape!=(len(names),101,2) or q.shape!=(len(names),101):
        raise ValueError('expected XML100 with 100 customers and one depot')
    if not (np.isfinite(xy).all() and np.isfinite(q).all() and np.isfinite(cap).all()
            and np.isfinite(opt).all() and (cap>0).all() and (opt>0).all()
            and (q[:,0]==0).all() and (q[:,1:]>0).all() and (q<=cap[:,None]).all()
            and np.equal(xy,np.floor(xy)).all() and np.equal(q,np.floor(q)).all()
            and np.equal(cap,np.floor(cap)).all()):
        raise ValueError('expected valid raw integer CVRP inputs and positive references')
    args.output.mkdir(parents=True)
    protocol=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        checkpoint_sha256=sha256(args.checkpoint), data_sha256=sha256(args.data),
        distance='TSPLIB EUC_2D floor(norm(raw_xy difference)+0.5), throughout Split/local search/selection/audit',
        input_normalization='raw coordinates / 1000, customer demand / original capacity',
        dfs=args.dfs, dfs_distance='precomputed integer costs at candidate route ends' if args.dfs else None,
        vehicle_count='unconstrained', device=torch.cuda.get_device_name(),
        torch_version=torch.__version__, candidates_per_instance=args.augment*args.samples,
        audit='every selected solution: CPU customer coverage, exact integer capacity and edge costs')
    write_json(args.output/'protocol.json',protocol)
    torch.set_num_threads(1)
    started=time.perf_counter()
    encoder,decoder=load_model(args.checkpoint,'cuda')
    torch.manual_seed(args.seed)
    all_costs=[]; all_permutations=[]; all_starts=[]
    extra_blocks={}
    all_move_costs=[]
    timings=dict(prepare=0.,rollout=0.,postprocess=0.,select_transfer_audit_save=0.)
    if args.dfs:
        timings['dfs_transfer_pool_lp_search']=0.
    for begin in range(0,len(names),args.batch_size):
        end=min(begin+args.batch_size,len(names)); count=end-begin
        torch.cuda.synchronize(); tick=time.perf_counter()
        data=prepare_data(dict(locs=xy[begin:end].astype(np.float32)/1000.,
            demand_linehaul=(q[begin:end,1:]/cap[begin:end,None]).astype(np.float32)),args.augment,'cuda')
        raw=xy[begin:end].astype(np.float64)
        matrices=np.floor(np.linalg.norm(raw[:,:,None]-raw[:,None,:],axis=-1)+.5)
        distances=torch.as_tensor(matrices,device='cuda',dtype=torch.float32).repeat(args.augment,1,1)
        torch.cuda.synchronize(); timings['prepare']+=time.perf_counter()-tick
        tick=time.perf_counter()
        actions=rollout(encoder,decoder,data,(False,False,False,False),args.samples,args.temperature)
        torch.cuda.synchronize(); timings['rollout']+=time.perf_counter()-tick
        tick=time.perf_counter()
        refined=postprocess_variant('CVRP',data,actions,max_moves=args.moves,precision='float32',
            workload='inference',solution_chunk_size=256,move_solution_chunk_size=8192,
            distance_matrix=distances)
        torch.cuda.synchronize(); timings['postprocess']+=time.perf_counter()-tick
        tick=time.perf_counter()
        best=refined.costs.reshape(-1,count).argmin(0)*count+torch.arange(count,device='cuda')
        permutations=refined.permutations[best].cpu().numpy()
        starts=refined.route_starts[best].cpu().numpy()
        gpu_costs=refined.costs[best].cpu().numpy()
        costs=audit_solutions(xy[begin:end],q[begin:end],cap[begin:end],permutations,starts)
        if not np.array_equal(gpu_costs,costs):
            raise RuntimeError('GPU costs disagree with independently audited integer costs')
        if (costs<opt[begin:end]).any():
            raise RuntimeError('cost below reference optimum; inspect dataset/scoring')
        if args.compare_to:
            with np.load(args.compare_to/f'batch_{begin:05d}.npz') as previous:
                for key,value in [('names',names[begin:end]),('costs',costs),
                                  ('permutations',permutations),('route_starts',starts)]:
                    if not np.array_equal(previous[key],value):
                        raise RuntimeError(f'baseline replay differs: batch {begin}, {key}')
        extras={}
        if args.dfs:
            move_costs=costs.copy()
            all_move_costs.append(move_costs)
            timings['select_transfer_audit_save']+=time.perf_counter()-tick
            tick=time.perf_counter()
            route_costs=candidate_route_costs(distances,refined.permutations,refined.route_starts)
            fused=recombine(refined.permutations.cpu().numpy(),refined.route_starts.cpu().numpy(),
                refined.costs.cpu().numpy(),data[...,:2].cpu().numpy(),args.augment,
                pool_size=args.dfs_pool_size,seconds=args.dfs_seconds,workers=args.dfs_workers,
                route_costs=route_costs.cpu().numpy())
            del route_costs
            timings['dfs_transfer_pool_lp_search']+=time.perf_counter()-tick
            tick=time.perf_counter()
            permutations=fused['permutations']; starts=fused['route_starts']
            costs=audit_solutions(xy[begin:end],q[begin:end],cap[begin:end],permutations,starts)
            if not np.array_equal(costs,fused['costs']) or not np.array_equal(move_costs,fused['source_costs']):
                raise RuntimeError('DFS cost or incumbent disagrees with integer audit')
            if (costs>move_costs).any() or (costs<opt[begin:end]).any():
                raise RuntimeError('DFS worsened an incumbent or beat a reference optimum')
            extras={'move_costs':move_costs,**{'dfs_'+k:v for k,v in fused.items()
                    if k not in ['costs','permutations','route_starts']}}
            for key,value in extras.items():
                extra_blocks.setdefault(key,[]).append(value)
        np.savez_compressed(args.output/f'batch_{begin:05d}.npz',names=names[begin:end],
                            costs=costs,permutations=permutations,route_starts=starts,**extras)
        all_costs.append(costs);all_permutations.append(permutations);all_starts.append(starts)
        timings['select_transfer_audit_save']+=time.perf_counter()-tick
        status=dict(completed=end,total=len(names),elapsed_seconds=time.perf_counter()-started,
                    latest_batch=summarize(costs,opt[begin:end]))
        write_json(args.output/'progress.json',status)
        print(json.dumps(status),flush=True)
        del refined,actions,data,distances
    costs=np.concatenate(all_costs);permutations=np.concatenate(all_permutations);starts=np.concatenate(all_starts)
    np.savez_compressed(args.output/'solutions.npz',names=names,costs=costs,optima=opt,
                        permutations=permutations,route_starts=starts,
                        **{key:np.concatenate(values) for key,values in extra_blocks.items()})
    with (args.output/'instances.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['instance','cost','optimum','gap_percent','routes'])
        for name,cost,reference,flags in zip(names,costs,opt,starts):
            writer.writerow([name,int(cost),int(reference),100*(cost/reference-1),int(flags.sum())])
    groups={}
    attributes=np.asarray([list(name.split('_')[1]) for name in names])
    for column,key in enumerate(['depot','customers','demand','route_size']):
        groups[key]={}
        for value in sorted(set(attributes[:,column])):
            mask=attributes[:,column]==value
            groups[key][value]=summarize(costs[mask],opt[mask])
    report=dict(**summarize(costs,opt),stage_seconds=timings,group_results=groups,
                end_to_end_seconds=time.perf_counter()-started,protocol=protocol)
    if args.dfs:
        move_costs=np.concatenate(all_move_costs)
        report.update(before_dfs=summarize(move_costs,opt),
            improved_instances=int((costs<move_costs).sum()),unchanged_instances=int((costs==move_costs).sum()),
            worsened_instances=int((costs>move_costs).sum()),
            retained_pool_proven_percent=float(100*np.concatenate(extra_blocks['dfs_proven_optimal']).mean()),
            baseline_replay_verified=bool(args.compare_to))
    write_json(args.output/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['protocol','group_results']},indent=2),flush=True)


if __name__=='__main__':
    main()
