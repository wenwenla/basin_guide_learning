"""Single-GPU Basin training (FP32, A1, T1, Adam, separate gradient clip=1).

main: 100 epochs; M5/sROE1/rROE0 then M12/sROE5/rROE2 at epoch 90.
Keep the original warmup: epochs 0..2 at 1e-5, epoch 3 ramps to 3e-4.
fixed: constant settings for short ablations. finetune: M12/sROE5/rROE2, LR3e-5.
--init loads weights; add --init-optimizer for N200 Adam inheritance.
N1000 uses fresh Adam. --resume restores optimizer and all RNGs.
Only epoch checkpoints are written. An interruption resumes from the last epoch.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from networks import build_network, load_network_weights
from evaluate import prepare_data
from generate_data import generate_mtvrp_data
from generate_xset import generate_xset_data
from gpu_postprocessing import VARIANT_FLAGS, postprocess_variant
from objectives import training_loss

# Retain the original uniform variant ordering for seeded data generation.
VARIANTS = ['CVRP','OVRP','VRPB','VRPL','VRPTW','OVRPB','OVRPL','OVRPTW',
            'VRPBL','VRPBTW','VRPLTW','OVRPBL','OVRPBTW','OVRPLTW','VRPBLTW','OVRPBLTW']


def schedule(config, epoch, step):
    mode = config['schedule']
    late = mode == 'finetune' or (mode == 'main' and epoch >= 90)
    moves, sroe, rroe, lr = (12, 5., 2., 3e-5) if late else (5, 1., 0., 3e-4)
    if mode == 'fixed':
        moves, rroe = 12, 2.
    if mode == 'main' and epoch < 3:
        lr = 1e-5
    elif mode == 'main' and epoch == 3:
        lr = 1e-5 + (3e-4 - 1e-5) * step / config['updates']
    return tuple(config.get(key, value) for key, value in
                 zip(['moves','sroe','rroe','lr'], [moves,sroe,rroe,lr]))


def sample_training(encoder, decoder, data, flags, samples, measure_entropy=False):
    """Differentiable categorical rollout; retain immutable masks for autograd."""
    batch, nodes, _ = data.shape
    n = nodes - 1
    td = dict(locs=data[..., :2], demand=data[..., 2:3], time_windows=data[..., 3:6],
              distance_limit=data[..., 6:7], flags=data.new_tensor(flags).expand(batch, -1))
    embeddings, graph = encoder(td)
    cache_args = ({'normalized_demand': data[..., 2]}
                  if getattr(decoder, 'requires_capacity_context', False) else {})
    decoder.build_cache(embeddings, repeats=samples, **cache_args)
    scores = decoder.basin_edge_shared_score_cache
    demand = data[..., 2]
    positive = demand.clamp_min(0).sum(1).repeat(samples)
    negative = (-demand).clamp_min(0).sum(1).repeat(samples)
    work = torch.maximum(positive, negative)
    vehicles = torch.ceil(work - 1e-6).clamp_min(1)
    target = vehicles.clamp_max(n)
    context = torch.stack([vehicles/n, target/n, (target-vehicles)/n, work/target], -1)
    count = batch * samples
    index = torch.arange(count, device=data.device)
    mask = torch.zeros(count, nodes, dtype=torch.bool, device=data.device)
    mask[:, 0] = True
    first = torch.zeros(count, dtype=torch.long, device=data.device)
    current = first
    actions, log_probs, entropies = [], [], []
    for _ in range(n):
        state = dict(first_node=first, current_node=current, mask=mask, vehicle_context=context)
        logits = decoder(state, embeddings, graph)
        normalized = torch.log_softmax(logits, -1)
        probabilities = normalized.exp()
        current = torch.multinomial(probabilities, 1).squeeze(-1)
        log_probs.append(normalized.gather(1, current[:, None]).squeeze(1))
        if measure_entropy:
            # Exclude masked entries before multiplication to avoid 0 * -inf.
            entropies.append(-(probabilities * normalized.masked_fill(mask, 0.)).sum(-1).mean())
        actions.append(current)
        mask = mask.clone()
        mask[index, current] = True
        selected = demand[index % batch, current]
        positive = positive - selected.clamp_min(0)
        negative = negative + selected.clamp_max(0)
        context = context.clone()
        context[:, 3] = torch.maximum(positive, negative).clamp_min(0) / target
    entropy = torch.stack(entropies).mean() if entropies else data.new_zeros(())
    return torch.stack(actions, 1).int(), torch.stack(log_probs, 1), entropy, scores


def train_step(encoder, decoder, optimizer, batch, variant, config, epoch, step):
    moves, sroe, rroe, lr = schedule(config, epoch, step)
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    data = prepare_data(batch, 1, next(encoder.parameters()).device)
    flags = VARIANT_FLAGS[variant]
    actions, log_probs, entropy, scores = sample_training(
        encoder, decoder, data, flags, config['samples'], bool(config['ae']))
    with torch.no_grad():
        refined = postprocess_variant(variant, data, actions, max_moves=moves,
            precision='float32', workload='training', solution_chunk_size=config['move_chunk'],
            move_solution_chunk_size=config['move_chunk'])
    loss, stats = training_loss(log_probs, entropy, scores, refined, flags, config['samples'],
        config['rep'], sroe, rroe, config['ae'], config['quality_fraction'])
    if not torch.isfinite(loss).item():
        raise FloatingPointError('nonfinite loss')
    loss.backward()
    stats['encoder_grad_norm'] = torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1., error_if_nonfinite=True)
    stats['decoder_grad_norm'] = torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    decoder.clear_cache()
    stats.update(lr=lr, moves=moves, sroe=sroe, rroe=rroe)
    return {k: float(v.detach().item()) if isinstance(v, torch.Tensor) else v for k,v in stats.items()}


def save_checkpoint(path, encoder, decoder, optimizer, config, epoch):
    # run_args keeps the archived evaluation loader self-contained.
    run_args = dict(config, encoder_constraint_experts=True, encoder_constraint_expert_dim=32,
                    basin_edge_decision_prior=config['rep_prior'])
    payload = dict(encoder=encoder.state_dict(), decoder=decoder.state_dict(),
        optimizer=optimizer.state_dict(), config=config, run_args=run_args, epoch=epoch,
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
        numpy_rng=np.random.get_state(), python_rng=random.getstate())
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def parse_config():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument('--output', type=str, help='directory for epoch checkpoints and metrics.jsonl')
    parser.add_argument('--nodes', type=int, choices=[50,100,200,1000])
    parser.add_argument('--schedule', choices=['main','fixed','finetune'])
    parser.add_argument('--epochs', type=int, help='total number of epochs, including completed epochs')
    parser.add_argument('--updates', type=int, help='updates per epoch')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--variants', choices=VARIANTS, nargs='+')
    parser.add_argument('--capacity', type=float)
    parser.add_argument('--distribution', choices=['routefinder', 'xset'])
    parser.add_argument('--model', choices=['rf', 'capacity'], help='network architecture (default: rf)')
    parser.add_argument('--xset-depot-type', type=int, choices=[1,2,3])
    parser.add_argument('--xset-customer-type', type=int, choices=[1,2,3])
    parser.add_argument('--xset-demand-type', type=int, choices=range(1,8))
    parser.add_argument('--xset-route-size', type=int, choices=range(1,7))
    parser.add_argument('--moves', type=int, help='override both stages for ablation')
    parser.add_argument('--lr', type=float, help='constant override, including warmup')
    parser.add_argument('--rep', type=float)
    parser.add_argument('--rep-prior', action=argparse.BooleanOptionalAction)
    parser.add_argument('--sroe', type=float, help='override both stages')
    parser.add_argument('--rroe', type=float, help='override both stages')
    parser.add_argument('--ae', type=float, help='replace ROE with action entropy; coefficient defaults to 0')
    parser.add_argument('--quality-fraction', type=float)
    parser.add_argument('--move-chunk', type=int)
    parser.add_argument('--init-optimizer', action='store_true',
                        help='also inherit Adam from --init (paper N200 finetuning)')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--init', type=str, help='load model weights; fresh optimizer and RNG')
    group.add_argument('--resume', type=str, help='restore an archived training checkpoint')
    cli = vars(parser.parse_args())
    checkpoint = None
    if 'resume' in cli:
        checkpoint = torch.load(cli['resume'], map_location='cpu', weights_only=False)
        config = dict(checkpoint['config'])
        config.setdefault('distribution', 'routefinder')
        config.setdefault('model', 'rf')
        for key,value in cli.items():
            if key not in ['output','epochs','resume'] and config.get(key) != value:
                parser.error(f'--resume cannot change {key}; use --init for a new run')
        config.update({k:v for k,v in cli.items() if k!='resume'})
    else:
        nodes = cli.get('nodes', 50)
        mode = cli.get('schedule', 'main' if nodes in [50,100] else 'finetune')
        config = dict(nodes=nodes, schedule=mode, epochs=100 if mode=='main' else (105 if nodes==1000 else 10),
            updates=100 if nodes==1000 else 2500, batch_size=8 if nodes==1000 else 128,
            samples=32, seed=3333, variants=['CVRP'] if nodes==1000 else VARIANTS,
            capacity=500 if nodes==1000 else None, rep=.1, rep_prior=True, ae=0.,
            quality_fraction=.25, move_chunk=8192, model='rf')
        config['distribution'] = cli.get('distribution', 'routefinder')
        if config['distribution'] == 'xset':
            config.update(variants=['CVRP'], capacity=None)
        config.update(cli)
    if config['distribution'] == 'xset':
        if config['variants'] != ['CVRP']:
            parser.error('xset generation supports only --variants CVRP')
        if config['capacity'] is not None:
            parser.error('xset generates per-instance capacity; do not set --capacity')
    elif any(key.startswith('xset_') for key in cli):
        parser.error('--xset-* options require --distribution xset')
    if config['ae'] > 0:
        if config.get('sroe', 0) or config.get('rroe', 0):
            parser.error('paper AE ablation replaces ROE; set sROE and rROE to zero')
        config.update(sroe=0., rroe=0.)
    if config.get('init_optimizer') and 'init' not in config:
        parser.error('--init-optimizer requires --init')
    if 'output' not in config:
        parser.error('--output is required for a new run')
    if min(config[k] for k in ['epochs','updates','batch_size','samples','move_chunk']) < 1:
        parser.error('training counts must be positive')
    if not 0 < config['quality_fraction'] <= 1:
        parser.error('quality fraction must be in (0,1]')
    if any(config.get(k,0)<0 for k in ['moves','rep','sroe','rroe','ae']):
        parser.error('budgets and weights must be nonnegative')
    if 'lr' in config and config['lr']<=0 or config['capacity'] is not None and config['capacity']<=0:
        parser.error('learning rate and capacity must be positive')
    if config['schedule']=='main' and config['nodes'] not in [50,100]:
        parser.error('main schedule is for N50/N100; use finetune or fixed')
    if config['schedule']=='finetune' and not checkpoint and 'init' not in config:
        parser.error('finetune requires --init or --resume')
    return config, checkpoint


def main():
    config, checkpoint = parse_config()
    torch.set_num_threads(1)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    encoder, decoder = build_network(config)
    encoder = encoder.cuda().train()
    decoder = decoder.cuda().train()
    optimizer = torch.optim.Adam(list(encoder.parameters())+list(decoder.parameters()), lr=1e-5)
    start_epoch = 0
    if checkpoint is not None or 'init' in config:
        weights = checkpoint if checkpoint is not None else torch.load(config['init'], map_location='cpu', weights_only=False)
        load_network_weights(encoder, decoder, weights,
            allow_capacity_transfer=checkpoint is None and not config.get('init_optimizer'))
        if checkpoint is None and config.get('init_optimizer'):
            optimizer.load_state_dict(weights['optimizer'])
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        torch.set_rng_state(checkpoint['torch_rng']); torch.cuda.set_rng_state(checkpoint['cuda_rng'])
        np.random.set_state(checkpoint['numpy_rng']); random.setstate(checkpoint['python_rng'])
    output = Path(config['output']); output.mkdir(parents=True, exist_ok=True)
    if checkpoint is None and list(output.glob('*.pt')):
        raise FileExistsError('output already contains checkpoints; use --resume or a new directory')
    (output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    for epoch in range(start_epoch, config['epochs']):
        tick = time.perf_counter()
        for step in range(config['updates']):
            variant = config['variants'][np.random.randint(len(config['variants']))]
            if config['distribution'] == 'xset':
                batch = generate_xset_data(config['batch_size'], config['nodes'], **{
                    key: config.get('xset_'+key) for key in
                    ['depot_type', 'customer_type', 'demand_type', 'route_size']})
            else:
                batch = generate_mtvrp_data(config['batch_size'], config['nodes'], variant, config['capacity'])
            stats = train_step(encoder, decoder, optimizer, batch, variant, config, epoch, step)
            record = dict(epoch=epoch, step=step, variant=variant, **stats)
            with (output/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            if step==0 or (step+1)%100==0:
                print(json.dumps(record), flush=True)
        torch.cuda.synchronize()
        save_checkpoint(output/f'{epoch}.pt', encoder, decoder, optimizer, config, epoch)
        summary = dict(event='epoch_complete', epoch=epoch, seconds=time.perf_counter()-tick)
        with (output/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(summary)+'\n')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
