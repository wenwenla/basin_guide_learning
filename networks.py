"""Construct network variants and strictly load their checkpoint weights."""
from routefinder_net_rf import Encoder as OriginalEncoder, Decoder as OriginalDecoder
from routefinder_net_capacity import Encoder as CapacityEncoder, Decoder as CapacityDecoder


def network_name(checkpoint):
    config = checkpoint.get('run_args', checkpoint.get('config', {}))
    config = config if isinstance(config, dict) else vars(config)
    return config.get('model', 'rf')


def build_network(config):
    name = config.get('model', 'rf')
    if name not in ('rf', 'capacity'):
        raise ValueError(f'unknown model: {name!r}')
    encoder_cls, decoder_cls = ((CapacityEncoder, CapacityDecoder) if name == 'capacity'
                                else (OriginalEncoder, OriginalDecoder))
    encoder = encoder_cls(config.get('encoder_constraint_experts', True),
                          config.get('encoder_constraint_expert_dim', 32))
    decoder = decoder_cls(basin_edge_decision_prior=config.get('basin_edge_decision_prior',
                                                               config.get('rep_prior', True)))
    return encoder, decoder


def load_network_weights(encoder, decoder, checkpoint, allow_capacity_transfer=False):
    source = network_name(checkpoint)
    target = getattr(decoder, 'network_name', 'rf')
    state = checkpoint['decoder']
    if source != target:
        if not (allow_capacity_transfer and source == 'rf' and target == 'capacity'):
            raise ValueError(f'cannot load {source} checkpoint as {target}; '
                             'RF to capacity transfer requires --init without --init-optimizer')
        # Transfer the original backbone; initialize only the new capacity MLP.
        state = {key: value for key, value in state.items()
                 if not key.startswith('vehicle_context_proj.')}
        state.update({key: value for key, value in decoder.state_dict().items()
                      if key.startswith('vehicle_context_proj.')})
    encoder.load_state_dict(checkpoint['encoder'], strict=True)
    decoder.load_state_dict(state, strict=True)
