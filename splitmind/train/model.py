"""SplitMind micro encoder: a bidirectional transformer that emits decisions, not text.

Architecture (per block, pre-norm):
    x = x + Attention(RMSNorm(x))   bidirectional, RoPE positions, no biases
    x = x + SwiGLU(RMSNorm(x))

Two heads sit on the same encoder:
  * MLMHead       - pretraining only (masked-token prediction, tied to the embeddings)
  * DecisionModel - fine-tuning/deploy: one softmax head per categorical schema field
                    and one bounded value + uncertainty head per numeric field

ONNX-safety rules from CLAUDE.md apply to everything reachable from
DecisionModel.forward / ExportWrapper.forward: no data-dependent Python control
flow, no in-place tensor writes, no numpy.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MAX_PARAMS, ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(head_dim: int, max_len: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, attn_mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, attn_mask):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, attn_mask))
        return x + self.drop(self.ffn(self.ffn_norm(x)))


class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(_init_weights)
        for block in self.blocks:  # GPT-2 style scaled init on residual projections
            std = 0.02 / math.sqrt(2 * cfg.n_layers)
            nn.init.normal_(block.attn.out.weight, std=std)
            nn.init.normal_(block.ffn.down.weight, std=std)

    def forward(self, input_ids, attention_mask):
        T = input_ids.shape[1]
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        mask = attention_mask.bool()[:, None, None, :]  # (B, 1, 1, T): True = attend
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        return self.norm(x)


def _init_weights(m):
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, std=0.02)
    if isinstance(m, nn.Linear) and m.bias is not None:
        nn.init.zeros_(m.bias)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ----------------------------------------------------------------------------- pretraining
class MLMModel(nn.Module):
    """Encoder + masked-language-model head. Decoder weights are tied to the embeddings."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.transform = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), RMSNorm(cfg.d_model, cfg.norm_eps))
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.transform.apply(_init_weights)
        n = count_params(self)
        assert n < MAX_PARAMS, f"{n:,} params exceeds the {MAX_PARAMS:,} ceiling"

    def forward(self, input_ids, attention_mask, labels):
        h = self.encoder(input_ids, attention_mask)
        sel = labels != -100
        h = self.transform(h[sel])  # only masked positions: saves the big vocab matmul elsewhere
        logits = h @ self.encoder.embed.weight.t() + self.bias
        target = labels[sel]
        loss = F.cross_entropy(logits.float(), target)
        acc = (logits.argmax(-1) == target).float().mean()
        return loss, acc


# ----------------------------------------------------------------------------- decisions
class DecisionModel(nn.Module):
    """Encoder + typed heads built from a Schema (see splitmind/schema.py)."""

    def __init__(self, cfg: ModelConfig, schema):
        super().__init__()
        self.cat_names = list(schema.cat_names)
        self.n_num = len(schema.num_names)
        self.encoder = Encoder(cfg)
        # MLM encoders are anisotropic: every sentence's pooled vector shares one large
        # common direction (cosine ~0.99 between unrelated commands), which starves
        # the heads. BatchNorm removes it; in eval it is a fixed affine op (ONNX-safe).
        self.pool_norm = nn.BatchNorm1d(cfg.d_model)
        self.pool_proj = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout))
        self.cat_heads = nn.ModuleList(nn.Linear(cfg.d_model, len(schema.categories[n])) for n in self.cat_names)
        self.num_head = nn.Linear(cfg.d_model, 2 * max(self.n_num, 1))  # [mean logit | log variance]
        # Per-field softmax temperature, fitted on validation data after fine-tuning.
        self.register_buffer("temperature", torch.ones(len(self.cat_names)))
        for m in (self.pool_proj, self.cat_heads, self.num_head):
            m.apply(_init_weights)
        n = count_params(self)
        assert n < MAX_PARAMS, f"{n:,} params exceeds the {MAX_PARAMS:,} ceiling"

    def forward(self, input_ids, attention_mask):
        """Returns (list of raw logits per categorical field, num_mean in [0,1], num_logvar)."""
        h = self.encoder(input_ids, attention_mask)
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)  # masked mean pool
        pooled = self.pool_proj(self.pool_norm(pooled.float()))
        cat_logits = [head(pooled) for head in self.cat_heads]
        mean_logit, logvar = self.num_head(pooled).float().chunk(2, dim=-1)
        return cat_logits, torch.sigmoid(mean_logit), logvar.clamp(-10.0, 4.0)


class ExportWrapper(nn.Module):
    """What ships to the Pi: calibrated probabilities and real-unit numbers, all in-graph."""

    def __init__(self, model: DecisionModel, schema):
        super().__init__()
        self.model = model
        bounds = schema.number_bounds() or [(0.0, 1.0, False)]
        self.register_buffer("lo", torch.tensor([b[0] for b in bounds]))
        self.register_buffer("hi", torch.tensor([b[1] for b in bounds]))
        self.register_buffer("is_log", torch.tensor([b[2] for b in bounds]))

    def forward(self, input_ids, attention_mask):
        cat_logits, mean, logvar = self.model(input_ids, attention_mask)
        probs = [F.softmax(l.float() / self.model.temperature[i], dim=-1) for i, l in enumerate(cat_logits)]
        v = self.lo + mean * (self.hi - self.lo)
        numbers = torch.where(self.is_log, torch.exp(v) - 1.0, v)  # expm1 has no ONNX op
        numbers_std = torch.exp(0.5 * logvar)  # uncertainty on the normalised [0, 1] scale
        return (*probs, numbers, numbers_std)
