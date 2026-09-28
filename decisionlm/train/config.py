from dataclasses import asdict, dataclass, replace

MAX_PARAMS = 50_000_000  # hard ceiling for this project: a micro language model


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_dim: int = 1408      # SwiGLU hidden size (~2.75x d_model keeps params ~= a 4x GELU MLP)
    max_len: int = 128       # CLAUDE.md: do not raise without measuring Pi 4 latency
    dropout: float = 0.1
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    def to_dict(self):
        return asdict(self)


PRESETS = {
    # ~7.5M params: smoke tests and quick ablations on a laptop CPU
    "nano": ModelConfig(d_model=256, n_layers=4, n_heads=4, ffn_dim=704),
    # ~34M params: default starting point
    "micro": ModelConfig(),
    # ~45M params: largest preset under the 50M ceiling
    "max": ModelConfig(d_model=576, n_layers=9, n_heads=9, ffn_dim=1536),
}


def get_config(preset: str, **overrides) -> ModelConfig:
    return replace(PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None})
