"""Capacity-aware Basin network; original routefinder_net_rf.py is unchanged.

The encoder and pointer/LSTM backbone are reused. The decoder replaces the old
four-dimensional vehicle projection with a 7 -> 64 -> 128 SiLU MLP. All demand
features use d/Q, so changing physical demand units does not change the policy.
Route boundaries remain the responsibility of Split, not the neural decoder.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from routefinder_net_rf import Encoder, Decoder as OriginalDecoder


CAPACITY_FEATURE_NAMES = (
    'demand_mean', 'demand_std', 'demand_max', 'vehicle_lower_bound_per_customer',
    'remaining_customer_fraction', 'remaining_demand_fraction', 'remaining_demand_mean',
)


class Decoder(OriginalDecoder):
    network_name = 'capacity'
    requires_capacity_context = True

    def __init__(self, tanh_alpha=10, basin_edge_decision_prior=True):
        super().__init__(tanh_alpha, basin_edge_decision_prior)
        self.vehicle_context_proj = nn.Sequential(
            nn.Linear(len(CAPACITY_FEATURE_NAMES), 64), nn.SiLU(), nn.Linear(64, 128))

    def clear_cache(self):
        super().clear_cache()
        self.capacity_static_features = None
        self.capacity_demands = None
        self.capacity_total_demand = None

    def build_cache(self, node_embeddings, repeats=1, graph_embeddings=None,
                    normalized_demand=None):
        """Cache instance statistics once; demand includes the zero-demand depot."""
        if normalized_demand is None:
            raise ValueError('capacity decoder requires normalized_demand in build_cache')
        if normalized_demand.shape != node_embeddings.shape[:2]:
            raise ValueError('normalized_demand must have shape [base_batch, N+1]')
        if normalized_demand.device != node_embeddings.device:
            raise ValueError('normalized_demand and embeddings must share a device')
        if normalized_demand.shape[1] < 2:
            raise ValueError('capacity decoder requires at least one customer')
        super().build_cache(node_embeddings, repeats, graph_embeddings)
        demand = normalized_demand[:, 1:].float()
        # For backhaul variants use demand magnitudes for distribution statistics,
        # and max(deliveries, pickups) for the capacity-based vehicle lower bound.
        magnitude = demand.abs()
        work = torch.maximum(demand.clamp_min(0).sum(-1), (-demand).clamp_min(0).sum(-1))
        lower_bound = torch.ceil(work - 1e-6).clamp_min(1) / demand.shape[-1]
        self.capacity_static_features = torch.stack((
            magnitude.mean(-1), magnitude.std(-1, correction=0),
            magnitude.amax(-1), lower_bound), dim=-1)
        self.capacity_demands = magnitude
        self.capacity_total_demand = magnitude.sum(-1)

    def capacity_features(self, mask):
        """Return seven features for each sample-major trajectory before action.

        mask=True means depot/visited. Recompute remaining statistics from the
        mask to keep training and inference identical and avoid mutable counters.
        """
        if self.capacity_demands is None:
            raise RuntimeError('call build_cache before capacity_features')
        expected = (self.cache_base_batch*self.cache_repeats, self.capacity_demands.shape[1]+1)
        if mask.shape != expected or mask.dtype != torch.bool:
            raise ValueError(f'mask must be bool with shape {expected}')
        base = self.trajectory_base_index
        remaining = ~mask[:, 1:]
        count = remaining.sum(-1).float()
        demand = self.capacity_demands[base].masked_fill(~remaining, 0).sum(-1)
        dynamic = torch.stack((count / remaining.shape[-1],
            demand / self.capacity_total_demand[base].clamp_min(1e-8),
            demand / count.clamp_min(1)), dim=-1)
        return torch.cat((self.capacity_static_features[base], dynamic), dim=-1)

    def forward(self, td, node_embeddings, graph_embeddings):
        capacity_context = self.vehicle_context_proj(self.capacity_features(td['mask']))
        shared = self.cache_repeats > 1
        base = self.trajectory_base_index
        if shared and self.shared_context_projection_cache_enabled:
            context = (self.context_static_projection_cache[base, td['first_node']]
                       + self.context_current_projection_cache[base, td['current_node']])
        else:
            context = self.linear_first(torch.cat((graph_embeddings[base],
                node_embeddings[base, td['first_node']],
                node_embeddings[base, td['current_node']]), dim=-1))
        context = self.ln1(context + capacity_context)
        out, (self.prev_h, self.prev_c) = self.lstm(
            context.unsqueeze(1), (self.prev_h, self.prev_c))
        context_out = self.ln2(self.base_lstm_out(out[:, -1]))
        context_out = context_out + self.context_adapter_out(F.silu(self.context_adapter_in(context_out)))
        context_q = self.Wq(context_out)
        q = context_q.view(context_q.shape[0], 1, -1, self.num_heads).permute(0,3,1,2)
        if shared:
            q = q.reshape(self.cache_repeats, self.cache_base_batch, self.num_heads,
                          q.shape[-1]).permute(1,2,0,3)
            mask = td['mask'].reshape(self.cache_repeats, self.cache_base_batch, -1).permute(1,0,2).unsqueeze(1)
            attention = F.scaled_dot_product_attention(q, self.cache[0], self.cache[1], attn_mask=mask)
            attention = attention.permute(2,0,1,3).reshape(context_q.shape[0],self.num_heads,1,q.shape[-1])
        else:
            attention = F.scaled_dot_product_attention(q, self.cache[0], self.cache[1],
                                                       attn_mask=td['mask'][:,None,None,:])
        attention = attention.transpose(1,2).reshape(context_q.shape[0],1,128)
        # With depot-only history, attention has one visible value and ignores
        # its query. A direct residual makes capacity affect even the first action.
        pointer_context = self.linear_proj(attention) + capacity_context[:,None,:]
        if shared:
            by_base = pointer_context.reshape(self.cache_repeats,self.cache_base_batch,128).permute(1,0,2)
            compatibility = torch.bmm(by_base,self.cache[2]).permute(1,0,2).reshape(context_q.shape[0],-1)
        else:
            compatibility = torch.bmm(pointer_context,self.cache[2]).squeeze(1)
        compatibility = compatibility / math.sqrt(128)
        if self.basin_edge_prior_dim and self.basin_edge_decision_prior:
            bias = self.basin_edge_shared_score_cache[self.trajectory_base_index,td['current_node']]
            compatibility = compatibility + (self.basin_edge_shared_scale
                * td['current_node'].ne(0).to(compatibility.dtype)[:,None] * bias)
        compatibility = self.tanh_alpha * torch.tanh(compatibility)
        return compatibility.masked_fill(td['mask'], -torch.inf)
