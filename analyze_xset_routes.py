"""Analyze instance gaps by XML route-size class and realized route lengths.

Gap is always an instance-level objective gap. Individual routes from different
solutions have no shared optimal reference and are not assigned a route-level gap.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from generate_xset import ROUTE_SIZE_RANGES


def write_csv(path, rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    result=json.loads((args.results/'summary.json').read_text())
    protocol=result['protocol']
    with np.load(args.results/'solutions.npz') as z:
        names=z['names'];costs=z['costs'];opt=z['optima'];before=z['move_costs']
        orders=z['permutations'];starts=z['route_starts'];proven=z['dfs_proven_optimal']
        unique=z['dfs_unique_counts'];search=z['dfs_search_seconds'];lp=z['dfs_lp_seconds']
    with np.load(protocol['config']['data']) as z:
        assert np.array_equal(names,z['names'])
        xy=z['coords'];demands=z['demands'];capacities=z['capacities']
    with np.load(Path(protocol['config']['compare_to'])/'solutions.npz') as z:
        assert np.array_equal(names,z['names']) and np.array_equal(before,z['costs'])
        before_count=z['route_starts'].sum(1)
    count=starts.sum(1)
    sizes=100/count
    distances=costs/count
    gaps=100*(costs/opt-1);before_gaps=100*(before/opt-1)
    classes=np.array([int(name.split('_')[1][-1]) for name in names])
    out=args.results/'route_length_analysis';out.mkdir(exist_ok=True)
    route_rows=[];lengths=[];customer_lengths=[]
    for name,order,flags,coordinates,q,cap,cost in zip(names,orders,starts,xy,demands,capacities,costs):
        route_cost=0
        for j,route in enumerate(np.split(order,np.flatnonzero(flags)[1:]),start=1):
            vertices=np.r_[0,route,0]
            distance=int(np.floor(np.linalg.norm(np.diff(coordinates[vertices].astype(float),axis=0),axis=-1)+.5).sum())
            route_cost+=distance
            lengths.append(distance);customer_lengths.append(len(route))
            route_rows.append(dict(instance=str(name),route=j,customers=len(route),distance=distance,
                demand=int(q[route].sum()),capacity=int(cap),load_fraction=float(q[route].sum()/cap)))
        assert route_cost==cost

    def stats(mask):
        return dict(instances=int(mask.sum()),before_mean_gap_percent=float(before_gaps[mask].mean()),
            after_mean_gap_percent=float(gaps[mask].mean()),
            relative_gap_reduction_percent=float(100*(1-gaps[mask].mean()/before_gaps[mask].mean())),
            after_median_gap_percent=float(np.median(gaps[mask])),
            after_p90_gap_percent=float(np.quantile(gaps[mask],.9)),
            after_max_gap_percent=float(gaps[mask].max()),
            optimal_hit_percent=float(100*(costs[mask]==opt[mask]).mean()),
            improved_instances=int((costs[mask]<before[mask]).sum()),
            retained_pool_proven_percent=float(100*proven[mask].mean()),
            pool_cap_reached_percent=float(100*(unique[mask]>=protocol['config']['dfs_pool_size']).mean()),
            mean_dfs_search_seconds=float(search[mask].mean()),
            mean_lp_seconds=float(lp[mask].mean()),
            mean_lp_and_dfs_seconds=float((lp[mask]+search[mask]).mean()),
            p90_lp_and_dfs_seconds=float(np.quantile((lp+search)[mask],.9)),
            contribution_to_total_gap_percent=float(100*gaps[mask].sum()/gaps.sum()),
            mean_routes_before=float(before_count[mask].mean()),mean_routes_after=float(count[mask].mean()),
            mean_customers_per_route=float(sizes[mask].mean()),
            mean_distance_per_route=float(distances[mask].mean()))

    classes_table=[dict(route_size_class=c,target_customers_per_route=f'{low}-{high}',**stats(classes==c))
                   for c,(low,high) in enumerate(ROUTE_SIZE_RANGES,start=1)]
    cuts=np.quantile(distances,[0,.25,.5,.75,1])
    distance_groups=np.searchsorted(cuts[1:-1],distances,side='right')
    distance_table=[dict(distance_quartile=i+1,lower_mean_route_distance=float(cuts[i]),
                         upper_mean_route_distance=float(cuts[i+1]),**stats(distance_groups==i))
                    for i in range(4)]
    realized_groups=np.searchsorted([5,8,12,16,25],sizes,side='right')
    labels=['<5','5-<8','8-<12','12-<16','16-<25','>=25']
    realized_table=[dict(actual_mean_customers_per_route=label,**stats(realized_groups==i))
                    for i,label in enumerate(labels) if (realized_groups==i).any()]
    instance_rows=[dict(instance=str(name),route_size_class=int(c),cost=int(cost),optimum=int(reference),
        before_gap_percent=float(bg),after_gap_percent=float(g),routes_before=int(rb),routes_after=int(ra),
        mean_customers_per_route=float(size),mean_distance_per_route=float(distance),retained_pool_proven=bool(proof))
        for name,c,cost,reference,bg,g,rb,ra,size,distance,proof in zip(names,classes,costs,opt,before_gaps,gaps,
                before_count,count,sizes,distances,proven)]
    write_csv(out/'by_target_route_size.csv',classes_table)
    write_csv(out/'by_actual_customer_count.csv',realized_table)
    write_csv(out/'by_mean_route_distance_quartile.csv',distance_table)
    write_csv(out/'instances.csv',instance_rows)
    write_csv(out/'routes.csv',route_rows)
    report=dict(scope='All 10000 XML100 instances; same candidates before/after DFS; integer EUC_2D',
        weighting='Equal weight per instance in every gap statistic',
        route_gap='No individual-route gap: optimal and computed solutions need not share routes',
        route_size_groups='Generator target average customers per vehicle; not actual driving distance',
        distance_groups='Quartiles of realized post-DFS instance mean distance per vehicle; descriptive, outcome-dependent groups',
        total_routes=len(route_rows),mean_customers_over_all_routes=float(np.mean(customer_lengths)),
        timing=dict(end_to_end_wall_seconds=result['end_to_end_seconds'],
            amortized_wall_seconds_per_instance=result['end_to_end_seconds']/len(names),
            stage_amortized_wall_seconds_per_instance={k:v/len(names) for k,v in result['stage_seconds'].items()},
            mean_instance_lp_and_dfs_seconds=float((lp+search).mean()),
            scope='Per-instance LP+DFS timers exclude GPU, transfer and route-pool construction; instances execute concurrently with 16 workers. Amortized wall time is total elapsed / 10000.'),
        mean_distance_over_all_routes=float(np.mean(lengths)),
        route_count_decreased=int((count<before_count).sum()),route_count_increased=int((count>before_count).sum()),
        by_target_route_size=classes_table,by_actual_customer_count=realized_table,
        by_mean_route_distance_quartile=distance_table,
        worst_instances=sorted(instance_rows,key=lambda row:row['after_gap_percent'],reverse=True)[:20])
    (out/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
