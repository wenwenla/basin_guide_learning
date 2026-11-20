"""Basin paper network (1119 revision), stripped from the research implementation.

Main defaults: six encoder blocks with constraint experts, LSTM-128 decoder,
context adapter-64, and REP-32. Preserve parameter names for strict checkpoint
loading. REP supervision belongs to the training objective, outside this module.

MASK SEMANTICS ARE INTENTIONAL AND UNCHANGED: td['mask'] is True for depot
and visited customers. SDPA uses these positions as visible history; final
pointer logits exclude the same positions. Do not invert the attention mask.
Temperature and sampling are applied by the caller. first_node must remain
zero (depot) for the paper protocol. Cache trajectories are sample-major.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def select_node_embedding(node_embeddings, index):
    index = index.view(-1, 1, 1).expand(-1, 1, node_embeddings.shape[-1])
    return node_embeddings.gather(1, index).squeeze(1)

class RMSNorm(nn.Module):
    """From https://github.com/meta-llama/llama-models"""

    def __init__(self, dim: int, eps: float=1e-05, **kwargs):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class ParallelGatedMLP(nn.Module):
    """From https://github.com/togethercomputer/stripedhyena"""

    def __init__(self, hidden_size: int=128, inner_size_multiple_of: int=256, mlp_activation: str='silu', model_parallel_size: int=1):
        super().__init__()
        multiple_of = inner_size_multiple_of
        self.act_type = mlp_activation
        if self.act_type == 'gelu':
            self.act = F.gelu
        elif self.act_type == 'silu':
            self.act = F.silu
        else:
            raise NotImplementedError
        self.multiple_of = multiple_of * model_parallel_size
        inner_size = int(2 * hidden_size * 4 / 3)
        inner_size = self.multiple_of * ((inner_size + self.multiple_of - 1) // self.multiple_of)
        self.l1 = nn.Linear(in_features=hidden_size, out_features=inner_size, bias=False)
        self.l2 = nn.Linear(in_features=hidden_size, out_features=inner_size, bias=False)
        self.l3 = nn.Linear(in_features=inner_size, out_features=hidden_size, bias=False)

    def forward(self, z):
        z1, z2 = (self.l1(z), self.l2(z))
        return self.l3(self.act(z1) * z2)

class TransformerBlock(nn.Module):

    def __init__(self, constraint_experts=True, constraint_expert_dim=32):
        super().__init__()
        self.norm_attn = RMSNorm(128)
        self.mha = nn.MultiheadAttention(128, 8, batch_first=True)
        self.norm_ffn = RMSNorm(128)
        self.ffn = ParallelGatedMLP()
        self.constraint_experts = bool(constraint_experts)
        if self.constraint_experts:
            self.constraint_expert_in = nn.ModuleList([nn.Linear(128, constraint_expert_dim, bias=False) for _ in range(4)])
            self.constraint_expert_out = nn.ModuleList([nn.Linear(constraint_expert_dim, 128, bias=False) for _ in range(4)])
            for projection in self.constraint_expert_out:
                nn.init.zeros_(projection.weight)

    def forward(self, x, flags=None):
        x_norm = self.norm_attn(x)
        h = self.mha(x_norm, x_norm, x_norm, need_weights=False)[0] + x
        h_norm = self.norm_ffn(h)
        h = h + self.ffn(h_norm)
        if self.constraint_experts:
            if flags is None:
                raise ValueError('constraint experts require flags')
            expert_update = torch.zeros_like(h)
            for index, (project_in, project_out) in enumerate(zip(self.constraint_expert_in, self.constraint_expert_out)):
                update = project_out(F.silu(project_in(h_norm)))
                expert_update = expert_update + update * flags[:, None, index:index + 1]
            h = h + expert_update
        return h

class Encoder(nn.Module):

    def __init__(self, constraint_experts=True, constraint_expert_dim=32):
        super().__init__()
        self.city_init = nn.Linear(6, 128)
        self.depot_init = nn.Linear(7, 128)
        self.net = nn.ModuleList([TransformerBlock(constraint_experts=constraint_experts, constraint_expert_dim=constraint_expert_dim) for _ in range(6)])

    def forward(self, td):
        locs = td['locs']
        demands = td['demand']
        tw = td['time_windows']
        dl = td['distance_limit']
        node_fea = torch.cat([locs, demands, tw, dl], dim=-1)
        node_x = node_fea[..., 1:, :6]
        flags = td['flags']
        depot_x = torch.cat([node_fea[..., 0:1, :2], node_fea[..., 0:1, -1:], flags[:, None, :]], dim=-1)
        node_init = self.city_init(node_x)
        depot_init = self.depot_init(depot_x)
        init_embedding = torch.cat([depot_init, node_init], dim=-2)
        node_embedding = init_embedding
        for block in self.net:
            node_embedding = block(node_embedding, flags)
        graph_embedding = node_embedding.mean(1)
        return (node_embedding, graph_embedding)

class Decoder(nn.Module):

    def __init__(self, tanh_alpha=10, basin_edge_decision_prior=True):
        super().__init__()
        self.tanh_alpha = tanh_alpha
        self.linear_first = nn.Linear(384, 128)
        self.vehicle_context_proj = nn.Linear(4, 128, bias=False)
        nn.init.zeros_(self.vehicle_context_proj.weight)
        self.ln1 = nn.LayerNorm(128)
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.base_lstm_out = nn.Identity()
        self.ln2 = nn.LayerNorm(128)
        self.Wq = nn.Linear(128, 128, bias=False)
        self.Wk = nn.Linear(128, 128, bias=False)
        self.Wv = nn.Linear(128, 128, bias=False)
        self.linear_proj = nn.Linear(128, 128, bias=False)
        self.num_heads = 8
        self.context_adapter_in = nn.Linear(128, 64)
        self.context_adapter_out = nn.Linear(64, 128)
        nn.init.zeros_(self.context_adapter_out.weight)
        nn.init.zeros_(self.context_adapter_out.bias)
        self.basin_edge_prior_dim = 32
        self.basin_edge_decision_prior = bool(basin_edge_decision_prior)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(46162)
            self.basin_edge_shared_q = nn.Linear(128, 32, bias=False)
            self.basin_edge_shared_k = nn.Linear(128, 32, bias=False)
        self.basin_edge_shared_scale = nn.Parameter(torch.zeros(()))
        self.logitk = nn.Linear(128, 128)
        self.supports_shared_static_cache = True
        self.shared_static_cache_enabled = False
        self.shared_context_projection_cache_enabled = False
        self.clear_cache()

    def build_cache(self, node_embeddings, repeats=1, graph_embeddings=None):
        """Cache static projections once per base instance/augmentation.

        The environment stores trajectories sample-major: ``[repeat, base]``.
        Keeping the static tensors at ``base`` size avoids materializing the
        same encoder output and K/V/logit projections for every POMO rollout.
        """
        repeats = int(repeats)
        if repeats <= 0:
            raise ValueError('cache repeats must be positive')
        base_batch = node_embeddings.shape[0]
        trajectory_batch = base_batch * repeats
        self.cache_repeats = repeats
        self.cache_base_batch = base_batch
        self.trajectory_base_index = torch.arange(trajectory_batch, device=node_embeddings.device) % base_batch
        self.prev_h = torch.zeros(1, trajectory_batch, 128, device=self.logitk.weight.device, dtype=node_embeddings.dtype)
        self.prev_c = torch.zeros_like(self.prev_h)
        nodes = node_embeddings.shape[1]
        # Preserve the original interleaved head layout for existing weights.
        cache_key = self.Wk(node_embeddings).view(base_batch, nodes, -1, self.num_heads).permute(0, 3, 1, 2)
        cache_value = self.Wv(node_embeddings).view(base_batch, nodes, -1, self.num_heads).permute(0, 3, 1, 2)
        self.cache = (cache_key, cache_value, self.logitk(node_embeddings).transpose(1, 2))
        if self.shared_context_projection_cache_enabled:
            if graph_embeddings is None:
                raise ValueError('graph embeddings are required for the shared context projection cache')
            weight = self.linear_first.weight
            graph_projection = F.linear(graph_embeddings, weight[:, :128], self.linear_first.bias)
            first_projection = F.linear(node_embeddings, weight[:, 128:256], None)
            self.context_static_projection_cache = graph_projection[:, None, :] + first_projection
            self.context_current_projection_cache = F.linear(node_embeddings, weight[:, 256:], None)
        if self.basin_edge_prior_dim:
            shared_q = self.basin_edge_shared_q(node_embeddings)
            shared_k = self.basin_edge_shared_k(node_embeddings)
            self.basin_edge_shared_score_cache = torch.matmul(shared_q, shared_k.transpose(-2, -1)) / math.sqrt(self.basin_edge_prior_dim)

    def clear_cache(self):
        """Release rollout tensors; learned parameters remain unchanged."""
        self.cache = None
        self.prev_h = self.prev_c = None
        self.trajectory_base_index = None
        self.context_static_projection_cache = None
        self.context_current_projection_cache = None
        self.basin_edge_shared_score_cache = None
        self.cache_repeats = 1
        self.cache_base_batch = 0

    def forward(self, td, node_embeddings, graph_embeddings):
        shared = self.cache_repeats > 1
        if shared:
            trajectory_batch = td['first_node'].shape[0]
            expected = self.cache_base_batch * self.cache_repeats
            if trajectory_batch != expected:
                raise ValueError(f'trajectory batch {trajectory_batch} does not match shared cache batch {expected}')
            base_index = self.trajectory_base_index
            if self.shared_context_projection_cache_enabled:
                context = self.context_static_projection_cache[base_index, td['first_node']] + self.context_current_projection_cache[base_index, td['current_node']]
            else:
                first_node_emb = node_embeddings[base_index, td['first_node']]
                cur_node_emb = node_embeddings[base_index, td['current_node']]
                trajectory_graph_embeddings = graph_embeddings[base_index]
        else:
            first_node_emb = select_node_embedding(node_embeddings, td['first_node'])
            cur_node_emb = select_node_embedding(node_embeddings, td['current_node'])
            trajectory_graph_embeddings = graph_embeddings
        if not (shared and self.shared_context_projection_cache_enabled):
            context = torch.cat([trajectory_graph_embeddings, first_node_emb, cur_node_emb], dim=1)
            context = self.linear_first(context)
        if 'vehicle_context' in td.keys():
            context = context + self.vehicle_context_proj(td['vehicle_context'])
        context = self.ln1(context)
        out, (self.prev_h, self.prev_c) = self.lstm(context.unsqueeze(1), (self.prev_h, self.prev_c))
        context_out = self.base_lstm_out(out[:, -1, :])
        context_out = self.ln2(context_out)
        context_update = self.context_adapter_out(F.silu(self.context_adapter_in(context_out)))
        context_out = context_out + context_update
        context_q = self.Wq(context_out)
        q = context_q.view(context_q.shape[0], 1, -1, self.num_heads).permute(0, 3, 1, 2)
        if shared:
            q = q.reshape(self.cache_repeats, self.cache_base_batch, self.num_heads, q.shape[-1]).permute(1, 2, 0, 3)
            # True means visible history in SDPA (depot and visited customers).
            mask = td['mask'].reshape(self.cache_repeats, self.cache_base_batch, -1).permute(1, 0, 2).unsqueeze(1)
            key = self.cache[0]
            value = self.cache[1]
            att_out = F.scaled_dot_product_attention(q, key, value, attn_mask=mask)
            att_out = att_out.permute(2, 0, 1, 3).reshape(context_q.shape[0], self.num_heads, 1, q.shape[-1])
        else:
            mask = td['mask'][:, None, None, :]
            att_out = F.scaled_dot_product_attention(q, self.cache[0], self.cache[1], attn_mask=mask)
        att_out = att_out.transpose(1, 2).reshape(context_q.shape[0], 1, 128)
        context_emb = self.linear_proj(att_out)
        if shared:
            context_by_base = context_emb.reshape(self.cache_repeats, self.cache_base_batch, 128).permute(1, 0, 2)
            compatibility = torch.bmm(context_by_base, self.cache[2]).permute(1, 0, 2).reshape(context_emb.shape[0], -1) / math.sqrt(128)
        else:
            compatibility = torch.bmm(context_emb, self.cache[2]) / math.sqrt(128)
            compatibility = compatibility.squeeze(1)
        if self.basin_edge_prior_dim and self.basin_edge_decision_prior:
            if shared:
                edge_base_index = self.trajectory_base_index
            else:
                edge_base_index = torch.arange(compatibility.shape[0], device=compatibility.device)
            current_node = td['current_node']
            customer_transition = current_node.ne(0).to(compatibility.dtype)
            shared_bias = self.basin_edge_shared_score_cache[edge_base_index, current_node]
            compatibility = compatibility + self.basin_edge_shared_scale * customer_transition[:, None] * shared_bias
        compatibility = self.tanh_alpha * torch.tanh(compatibility)
        # The same True positions are forbidden as next actions.
        compatibility[td['mask'] == 1] = -torch.inf
        return compatibility
