"""Micro decision encoder: a bidirectional transformer that answers typed questions
with calibrated probabilities instead of generating text (the Jev "System 1" idea).

Architecture (per block, pre-norm):
    x = x + Attention(RMSNorm(x))   bidirectional, RoPE positions, no biases
    x = x + SwiGLU(RMSNorm(x))

Two heads sit on the same encoder:
  * MLMModel      - pretraining only (masked-token prediction, tied to the embeddings)
  * QuestionModel - decisions. Input is one question, evaluated in isolation:
                        [CLS] state [SEP] question [SEP] [OPT] option 1 [OPT] option 2 ... [SEP]
                    Every [OPT] position is scored and a softmax over the options
                    gives the answer distribution. Options are text, so new
                    questions and option sets need no new weights.

ONNX-safety rules from CLAUDE.md apply to everything reachable from
QuestionModel.forward / ExportWrapper.forward: no data-dependent Python control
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
NEG_INF = -1e4  # masked-out option logit (finite: keeps softmax NaN-free in fp16/bf16 too)


class QuestionModel(nn.Module):
    """Encoder + option scorer. Returns one logit per option slot, padded slots masked."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = Encoder(cfg)
        # A shared direction in every option vector adds the same score to every
        # option and cancels in the softmax, so no pooled-feature normalisation is needed.
        self.scorer = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(),
                                    nn.Dropout(cfg.dropout), nn.Linear(cfg.d_model, 1))
        self.scorer.apply(_init_weights)
        # Softmax temperature, fitted on validation questions after training.
        self.register_buffer("temperature", torch.ones(1))
        n = count_params(self)
        assert n < MAX_PARAMS, f"{n:,} params exceeds the {MAX_PARAMS:,} ceiling"

    def forward(self, input_ids, attention_mask, option_positions, option_mask):
        """input_ids/attention_mask: (B, T). option_positions/option_mask: (B, K) with
        the index of each option's [OPT] token and 1 for real options, 0 for padding."""
        h = self.encoder(input_ids, attention_mask)
        idx = option_positions.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        logits = self.scorer(torch.gather(h, 1, idx)).squeeze(-1).float()
        return torch.where(option_mask.bool(), logits, torch.full_like(logits, NEG_INF))


class ExportWrapper(nn.Module):
    """What ships: calibrated probabilities over each question's options, in-graph."""

    def __init__(self, model: QuestionModel):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, option_positions, option_mask):
        logits = self.model(input_ids, attention_mask, option_positions, option_mask)
        return F.softmax(logits / self.model.temperature, dim=-1)
