"""Full circuit/noise/temporal QSGT and controlled architecture variants."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from qcascade.qsgt import TEMPORAL_SIZE
from qcascade.v3 import GATES, GLOBAL_SIZE, NODE_SIZE


def pool(tokens, valid):
    mask = valid.unsqueeze(-1)
    return (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)


class CircuitAttention(nn.Module):
    """Masked attention from a gate to its predecessors plus its own state."""

    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens, predecessors):
        q, k, v = self.qkv(tokens).chunk(3, -1)
        allowed = (predecessors > 0) | torch.eye(tokens.shape[1], dtype=torch.bool, device=tokens.device)
        scores = (q @ k.transpose(1, 2)) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        return self.norm(tokens + self.out(weights @ v))


class FullQSGT(nn.Module):
    """Separate gate, physical-qubit, and time streams with four task heads."""

    def __init__(self, kind="full", width=32, ablation=None):
        super().__init__()
        self.kind = kind
        self.ablation = ablation
        self.gate_embedding = nn.Embedding(len(GATES) + 1, width)
        self.attributes = nn.Linear(NODE_SIZE - len(GATES), width)
        self.context = nn.Linear(GLOBAL_SIZE + 3, width)
        self.message = nn.Linear(width * 2, width) if kind in {"gnn", "gnn_gru", "gnn_transformer", "full"} else None
        self.attention = CircuitAttention(width) if kind in {"gat", "full"} and ablation != "no_graph_attention" else None
        self.physical = nn.Linear(width * 2, width) if kind == "full" else None
        self.time_embed = nn.Linear(TEMPORAL_SIZE, width) if kind in {
            "gru", "lstm", "transformer", "gnn_gru", "gnn_transformer", "full"} else None
        use_rnn = kind in {"gru", "lstm", "gnn_gru", "full"} and ablation != "no_gru"
        self.recurrent = (nn.LSTM if kind == "lstm" else nn.GRU)(width, width, batch_first=True) if use_rnn else None
        use_transformer = kind in {"transformer", "gnn_transformer", "full"} and ablation != "no_transformer"
        layer = lambda: nn.TransformerEncoderLayer(width, 4, width * 2, batch_first=True,
                                                   dropout=0, activation="gelu", norm_first=False)
        self.transformer = nn.TransformerEncoder(layer(), 1, enable_nested_tensor=False) if use_transformer else None
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True) if kind == "full" and ablation != "no_cross" else None
        self.covariance_conv = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.SiLU(),
                                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, width)) if kind == "cnn" else None
        self.encoder = nn.Linear(width, 8) if kind == "autoencoder" else None
        self.decoder = nn.Linear(8, width) if kind == "autoencoder" else None
        self.final = nn.Sequential(nn.Linear(width * 3, width * 2), nn.SiLU(), nn.Linear(width * 2, width), nn.SiLU())
        self.fidelity = nn.Linear(width, 1)
        self.quantile = nn.Linear(width, 3)
        self.ranking = nn.Linear(width, 1)
        self.counterfactual = nn.Linear(width, 1) if ablation != "no_cf" else None

    def forward(self, nodes, relations, mask, summary, temporal, lengths, rewrite):
        alive = mask.squeeze(-1).bool()
        type_columns = nodes[..., :len(GATES)]
        physical = alive & (nodes[..., len(GATES)] > .5)
        gate = alive & ~physical
        gate_valid = gate | (~gate.any(1, keepdim=True) & physical)
        ids = torch.where(physical, len(GATES), type_columns.argmax(-1))
        state = (self.gate_embedding(ids) + self.attributes(nodes[..., len(GATES):])) * mask
        circ = state
        if self.message is not None:
            circ = F.silu(self.message(torch.cat([circ, relations[:, 0] @ circ], dim=-1))) * mask
        if self.attention is not None:
            circ = self.attention(circ, relations[:, 0]) * mask
        if self.transformer is not None and self.kind == "full":
            circ = self.transformer(circ, src_key_padding_mask=~gate_valid)
        circuit_summary = pool(circ, gate_valid)
        if self.covariance_conv is not None:
            circuit_summary = circuit_summary + self.covariance_conv(relations[:, 2:3])
        if self.encoder is not None:
            reconstruction = self.decoder(self.encoder(circuit_summary))
            aux = F.mse_loss(reconstruction, circuit_summary.detach())
            circuit_summary = reconstruction
        else:
            aux = circuit_summary.new_zeros(())
        context = F.silu(self.context(torch.cat([summary, rewrite], -1)))
        temporal_summary = circuit_summary.new_zeros(circuit_summary.shape)
        if self.time_embed is not None:
            time = self.time_embed(temporal)
            time_valid = torch.arange(time.shape[1], device=time.device)[None, :] < lengths.to(time.device)[:, None]
            if self.recurrent is not None:
                # Right-padded positions are ignored by pooling. The causal RNN
                # cannot propagate padding back into earlier valid positions.
                time, _ = self.recurrent(time)
            if self.transformer is not None and self.kind != "full":
                time = self.transformer(time, src_key_padding_mask=~time_valid)
            temporal_summary = pool(time, time_valid)
            if self.physical is not None:
                noise = F.silu(self.physical(torch.cat([state, relations[:, 2] @ state], -1)))
                context = context + pool(noise, physical)
                if self.cross is not None:
                    memory = torch.cat([noise, time], dim=1)
                    valid = torch.cat([physical, time_valid], dim=1)
                    fused, _ = self.cross(circ, memory, memory, key_padding_mask=~valid, need_weights=False)
                    circuit_summary = circuit_summary + pool(fused, gate_valid)
        hidden = self.final(torch.cat([circuit_summary, temporal_summary, context], -1))
        fidelity = self.fidelity(hidden).sigmoid().flatten()
        quantile = 1 - torch.cumprod(1 - self.quantile(hidden).sigmoid(), dim=-1)
        rank = self.ranking(hidden).flatten()
        delta = self.counterfactual(hidden).tanh().flatten() if self.counterfactual is not None else fidelity * 0
        return fidelity, quantile, rank, delta, aux


def loss_terms(output, fidelity_target, delta_target):
    """Rows alternate parent/candidate with identical noise history and scenario."""
    fidelity, quantile, ranking, delta, aux = output
    residual = fidelity_target.unsqueeze(-1) - quantile
    tau = quantile.new_tensor([.1, .5, .9])
    signs = (fidelity_target[1::2] - fidelity_target[::2]).sign()
    ranks = ranking[1::2] - ranking[::2]
    valid = signs != 0
    rank_loss = (F.softplus(-signs * ranks) * valid).sum() / valid.sum().clamp_min(1)
    return dict(fidelity=F.mse_loss(fidelity, fidelity_target),
                quantile=torch.maximum(tau * residual, (tau - 1) * residual).mean(),
                ranking=rank_loss, counterfactual=F.smooth_l1_loss(delta, delta_target), compression=aux)


def training_loss(output, fidelity, delta, ablation=None, weights=None):
    terms = loss_terms(output, fidelity, delta)
    coefficients = weights or {"fidelity": 1, "quantile": .2, "ranking": .1,
                               "counterfactual": .4, "compression": .05}
    excluded = {"no_cf": {"counterfactual"}, "single_task": {"quantile", "ranking", "counterfactual"}}
    return sum(coef * terms[key] for key, coef in coefficients.items() if key not in excluded.get(ablation, set())), terms
