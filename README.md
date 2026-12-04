# Basin

This is the official repo for "Basin-guided Reinforcement Learning for Multi-task Vehicle Routing Problems".
Please let me know if you have any questions by opening a issue or directly sending me an email "ww_cs(at)hhu.edu.cn".

## Main-model checkpoints

Download the checkpoints from [Google Drive](https://drive.google.com/drive/folders/12vhzxEHUOvhNT4qpAvIPReCKmZAkk2Dd?usp=sharing).

| Training size | Checkpoint | Evaluation |
|---|---|---|
| N50 | `basin_n50_e99.pt` | A8S50, T1.6, M20 + optional DFS |
| N100 | `basin_n100_e99.pt` | A8S100, T1.6, M20 + optional DFS |
| N200 | `basin_n200_e99.pt` | A8S200, T1.6, M20 + optional DFS |

N50/N100 are trained for 100 epochs; N200 is fine-tuned for 10 epochs from the N100 E89 checkpoint.
Files retain the original weights, optimizer and metadata.

## Test data

Download the official [RouteFinder test data](https://huggingface.co/datasets/ai4co/routefinder) (1,000 instances per file). For CVRP50:

```bash
mkdir -p data
curl -fL "https://huggingface.co/datasets/ai4co/routefinder/resolve/41de412c263fa24b3b232e5f2d9196571c823399/data/cvrp/test/50.npz" -o data/cvrp50_test.npz
```

Replace `cvrp` with `vrptw` and/or `50` with `100` for the other test sets.

Run commands from the directory containing `evaluate.py`. Set `CHECKPOINT` and `TEST_DATA` to the model and dataset files on your machine:

```bash
python evaluate.py --checkpoint "$CHECKPOINT" \
  --data "$TEST_DATA" --variant CVRP --instances 1000 --batch-size 1000 \
  --augment 8 --samples 50 --temperature 1.6 --moves 20 \
  --dfs --dfs-workers 16 --output results/cvrp50.npz
```

Please use smaller batch-size if OOM occurs.
The first time runtime could be much longer due to the compiling of triton. 

## Post-processing

The post-processor accepts candidates from any solver; no Basin network or checkpoint is required:

**Customer permutations → GPU Split + local search → optional C++ DFS recombination.**

### Inputs

Let `B` be the instance count, `N` the customer count (excluding the depot), `A` the augmentation count, and `S` the samples per augmentation. Use `A=1` without augmentation. All instances in a batch share one variant and size.

| Input | Shape | Contents |
|---|---|---|
| `data` | `[A*B, N+1, 7]`, CUDA float32 | x, y, signed demand, window start/end, service time, route-length limit |
| `permutations` | `[S*A*B, N]`, CUDA int32 | Each customer ID `1..N` exactly once; no depot or padding |

Data is ordered `[augmentation, instance]`; candidates are ordered `[sample, augmentation, instance]`. Depot ID is 0. Normalize demands by vehicle capacity: linehaul positive, backhaul negative, depot zero. For CVRP, set window start/service time to 0 and window end/length limit to -1.

### Usage

GPU processing requires PyTorch with CUDA and Triton.

```python
from gpu_postprocessing import postprocess_variant

result = postprocess_variant(
    "CVRP", data, permutations,
    max_moves=20, workload="inference", solution_chunk_size=256,
)
# result.costs: [S*A*B]
# result.permutations, result.route_starts: [S*A*B, N]
# route_starts marks the first customer of each route.
```

Split determines new route boundaries. Local search uses RELOCATE-1, SWAP-1-1, OR-OPT-2/3 and 2-OPT*. `max_moves` counts inter-route search rounds. CVRP now accepts a gain-ordered maximal set of improving moves on disjoint vehicle routes per round; other variants retain one best move per round. Use `cvrp_parallel_moves=False` in Python or `--cvrp-move-policy best` in evaluation commands to restore the original CVRP policy. `cross_move_counts` records the actual number of accepted moves.
Non-time-window variants also use intra-route 2-opt, which is outside this budget; thus `max_moves=0` is not Split-only.

For DFS, retain **all** refined candidates. Build once with pybind11, OpenMP and a HiGHS SDK. Set `HIGHS_PREFIX` to its installation directory:

```bash
cmake -S cpp -B cpp/build -DCMAKE_PREFIX_PATH="$HIGHS_PREFIX"
cmake --build cpp/build -j2
```

```python
from dfs import recombine

final = recombine(
    result.permutations.cpu().numpy(), result.route_starts.cpu().numpy(),
    result.costs.cpu().numpy(), data[..., :2].cpu().numpy(),
    augmentations=A, pool_size=3200, seconds=10, workers=16,
    node_limit=0, bound="lp", is_open=False,
)
# final["costs"]: [B]
# final["permutations"], final["route_starts"]: [B, N]
```

## Additional X-set experiments

The X-set training, capacity-aware network and XML100 results below are additional experiments, separate from the methods and results reported in the paper.

### Training

Train on online instances from the [CVRPLIB X/XML generator](https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/generator.py) with the capacity-aware network:

```bash
python train.py --output checkpoints/xset_capacity_n100 --nodes 100 \
  --distribution xset --model capacity --epochs 100
```

Capacity is generated per instance; do not set `--capacity`. Use `--model rf` for the original network, or `--resume PATH/epoch.pt` to resume training.
Training uses normalized coordinates and demands with continuous Euclidean distances.

### XML100 evaluation

Use the official [XML100 test set](https://galgos.inf.puc-rio.br/cvrplib/index.php/en/cvrp/xml100) (10,000 instances). The NPZ input requires `names [B]`, `coords [B,101,2]`, `demands [B,101]`, `capacities [B]`, and `optima [B]`. Coordinates and demands are original integers, including depot 0.

Set `CHECKPOINT` and `XML_DATA` to your checkpoint and NPZ files, and use a new output directory:

```bash
python evaluate_xset.py --checkpoint "$CHECKPOINT" --data "$XML_DATA" \
  --output results/xml100_capacity --instances 10000 --batch-size 128 \
  --augment 8 --samples 100 --temperature 1.6 --moves 20 --cvrp-move-policy best
```

Evaluation uses integer-rounded Euclidean distances. Add `--dfs --dfs-workers 16` for route recombination; see the build instructions in [Post-processing](#post-processing).
Results include `solutions.npz`, per-instance `instances.csv`, and `summary.json` with gaps, optimal-solution rates and timings.
The results below use the original single-best Move policy.

Results after 100 epochs of capacity-aware N100 training, evaluated on all 10,000 XML100 instances with A8S100, T1.6, M20 and optional DFS (3,200 route sets, 10 s search limit per instance, 16 workers):

| Target customers per route | Gap before DFS | Gap after DFS | Optimal-solution rate (after DFS) | Rollout, overall amortized | Move, overall amortized | Mean LP + DFS per instance |
|---|---:|---:|---:|---:|---:|---:|
| 3–5 | 1.0623% | 0.4914% | 36.05% | 5.13 ms | 19.33 ms | 6.656 s |
| 5–8 | 1.0640% | 0.3279% | 31.67% | 5.13 ms | 19.33 ms | 4.246 s |
| 8–12 | 0.8717% | 0.2268% | 27.53% | 5.13 ms | 19.33 ms | 0.915 s |
| 12–16 | 0.6797% | 0.2317% | 28.79% | 5.13 ms | 19.33 ms | 0.157 s |
| 16–25 | 0.5618% | 0.2659% | 33.55% | 5.13 ms | 19.33 ms | 0.096 s |
| 25–50 | 0.3223% | 0.1685% | 50.00% | 5.13 ms | 19.33 ms | 0.063 s |
| **Overall** | **0.7604%** | **0.2854%** | **34.60%** | **5.13 ms** | **19.33 ms** | **2.023 s** |

Gaps and optimal-solution rates use the revised XML100 optimal costs from CVRPLIB.

Optimal-solution rate is the fraction matching the official optimal cost. Rollout and Move are whole-dataset wall-clock totals divided by 10,000, repeated across groups; Move includes Split and GPU local search. LP + DFS is measured per instance within each group with 16 concurrent workers. These timing columns are not directly additive; overall end-to-end amortized time is 204.25 ms per instance on an RTX 5090.
