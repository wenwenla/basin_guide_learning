"""Online Uchoa X/XML-style CVRP instances with Basin's normalized interface.

Reference: https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/generator.py
Uses the published XML generator's six route-size ranges (including ultra long),
not an exact reproduction of the original 100 X benchmark files. NumPy sampling
and stable insertion order intentionally do not reproduce its Python RNG stream.
Coordinates are integer points in [0,1000]^2 before normalization. Distances are
left to the caller: Basin currently optimizes continuous Euclidean distances.
"""

import numpy as np


ROUTE_SIZE_RANGES = ((3, 5), (5, 8), (8, 12), (12, 16), (16, 25), (25, 50))
_DEMAND_RANGES = ((1, 1), (1, 10), (5, 10), (1, 100), (50, 100), (1, 50))


def _integers(rng, low, high, size=None):
    """Support both np.random (training RNG) and an explicit Generator."""
    draw = getattr(rng, 'integers', None)
    return (draw if draw is not None else rng.randint)(low, high, size=size)


def _customer_coordinates(rng, n, depot, customer_type):
    random_count = n if customer_type == 1 else (n // 2 if customer_type == 3 else 0)
    seed_count = int(_integers(rng, 2, 7)) if random_count < n else 0
    points = []
    occupied = {tuple(depot)}

    def append_unique(count):
        while count:
            point = tuple(_integers(rng, 0, 1001, size=2))
            if point not in occupied:
                occupied.add(point)
                points.append(point)
                count -= 1

    append_unique(random_count)
    if seed_count:
        append_unique(seed_count)
        seeds = np.asarray(points[-seed_count:], dtype=np.float64)
        distances = np.linalg.norm(seeds[:, None] - seeds[None, :], axis=-1)
        # Same normalization and decay as the published accept/reject sampler.
        normalizer = np.exp2(-distances / 40.).sum(axis=1).max()
        while len(points) < n:
            # Vectorize proposals, retaining their original acceptance order.
            proposals = _integers(rng, 0, 1001, size=(max(256, 4 * (n-len(points))), 2))
            distances = np.linalg.norm(proposals[:, None] - seeds[None, :], axis=-1)
            probability = np.exp2(-distances / 40.).sum(axis=1) / normalizer
            accepted = proposals[rng.random(len(proposals)) <= probability]
            for point in accepted:
                key = tuple(point)
                if key not in occupied:
                    occupied.add(key)
                    points.append(key)
                    if len(points) == n:
                        break
    return np.asarray(points, dtype=np.int32)


def generate_xset_data(dataset_size, num_loc=100, *, depot_type=None,
                       customer_type=None, demand_type=None, route_size=None,
                       rng=None):
    """Generate CVRP batches accepted directly by evaluate.prepare_data.

    Type IDs follow the official XML generator; None samples independently and
    uniformly per instance. Depot: 1 random, 2 centered, 3 cornered. Customers:
    1 random, 2 clustered, 3 half random/half clustered. Demand: 1 unit, 2 U[1,10],
    3 U[5,10], 4 U[1,100], 5 U[50,100], 6 quadrant-dependent, 7 few large/many
    small. Route size: 1..6 indexes ROUTE_SIZE_RANGES; it is a target, not a
    constraint on the number of routes. num_loc excludes the depot, and must
    be at least 12 to support all six cluster seeds in mixed instances.

    The ordinary keys match generate_mtvrp_data, including unit capacity.
    Extra arrays preserve raw inputs and per-instance generation metadata;
    prepare_data ignores these, and all arrays have leading dimension B.
    By default uses np.random, so train.py's saved RNG restores generation too.
    """
    for name, value in [('dataset_size', dataset_size), ('num_loc', num_loc)]:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise ValueError(f'{name} must be an integer')
    if dataset_size < 1 or num_loc < 12:
        raise ValueError('dataset_size must be positive and num_loc must be >= 12')
    rng = np.random if rng is None else rng
    settings = {}
    for name, value, maximum in [('depot_type', depot_type, 3),
                                  ('customer_type', customer_type, 3),
                                  ('demand_type', demand_type, 7),
                                  ('route_size', route_size, 6)]:
        if value is not None and (not isinstance(value, (int, np.integer))
                                  or isinstance(value, bool) or not 1 <= value <= maximum):
            raise ValueError(f'{name} must be None or an integer in 1..{maximum}')
        settings[name] = (_integers(rng, 1, maximum+1, size=dataset_size)
                          if value is None else np.full(dataset_size, value)).astype(np.int32)

    coordinates = np.empty((dataset_size, num_loc+1, 2), dtype=np.int32)
    demands = np.empty((dataset_size, num_loc), dtype=np.int32)
    capacities = np.empty((dataset_size, 1), dtype=np.int32)
    targets = np.empty((dataset_size, 1), dtype=np.float64)
    for i in range(dataset_size):
        depot_mode = settings['depot_type'][i]
        depot = (_integers(rng, 0, 1001, size=2) if depot_mode == 1
                 else np.full(2, 500 if depot_mode == 2 else 0))
        customers = _customer_coordinates(rng, num_loc, depot, settings['customer_type'][i])
        coordinates[i, 0], coordinates[i, 1:] = depot, customers
        low, high = ROUTE_SIZE_RANGES[settings['route_size'][i]-1]
        target = rng.uniform(low, high)
        mode = settings['demand_type'][i]
        if mode == 7:
            demand = _integers(rng, 1, 11, size=num_loc)
            # Official script indexes customers with i=2..n+1 and tests i<1.5*n/r.
            large = np.arange(2, num_loc+2) < 1.5 * num_loc / target
            demand[large] = _integers(rng, 50, 101, size=int(large.sum()))
        else:
            low, high = _DEMAND_RANGES[mode-1]
            demand = _integers(rng, low, high+1, size=num_loc)
            if mode == 6:
                same_quadrant = (customers[:, 0] < 500) == (customers[:, 1] < 500)
                demand[same_quadrant] = _integers(rng, 51, 101, size=int(same_quadrant.sum()))
        if mode != 6:
            rng.shuffle(demand)
        total = int(demand.sum())
        capacity = (int(np.floor(target)) if total == num_loc
                    else max(int(demand.max()), int(np.ceil(target * total / num_loc))))
        demands[i], capacities[i, 0], targets[i, 0] = demand, capacity, target

    return dict(
        locs=coordinates.astype(np.float32) / 1000.,
        demand_linehaul=(demands / capacities).astype(np.float32),
        vehicle_capacity=np.ones((dataset_size, 1), dtype=np.float32),
        speed=np.ones((dataset_size, 1), dtype=np.float32),
        num_depots=np.ones((dataset_size, 1), dtype=np.int32),
        raw_locs=coordinates, raw_demand=demands, raw_capacity=capacities,
        xset_target_route_size=targets,
        **{'xset_'+name: values[:, None] for name, values in settings.items()},
    )
