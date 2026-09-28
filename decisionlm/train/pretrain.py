"""Stage 1: pretrain the micro encoder from scratch with masked-language modelling.

    python -m decisionlm.train.pretrain --data decisionlm/data/pretrain --preset micro \
        --steps 100000 --batch 256 --out decisionlm/train/checkpoints/pretrain

Runs anywhere PyTorch runs (a rented GPU is ~100x faster than a Pi); the Pi 4 only
ever sees the exported ONNX file. Re-running the same command resumes from the
latest checkpoint. Output: <out>/encoder_final.pt for stage 2 (finetune.py).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from decisionlm.tokenization import CLS_ID, MASK_ID, PAD_ID, SEP_ID, SPECIAL_TOKENS
from decisionlm.train.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from decisionlm.train.config import get_config
from decisionlm.train.model import MLMModel, count_params

N_SPECIAL = len(SPECIAL_TOKENS)


def sample_windows(tokens: np.ndarray, batch: int, max_len: int, rng: np.random.Generator, short_frac: float):
    """Rows are [CLS] + corpus tokens + [SEP], padded to max_len.

    Most rows are full packed windows (documents separated by the [SEP]s written by
    prepare_pretrain.py). A `short_frac` share is cut to a random 3..32 tokens and
    padded: without these the encoder never sees short, padded inputs, and its
    features for 3-10 token commands collapse (every command pools to ~the same
    vector, cosine ~0.98), which wrecks fine-tuning.
    """
    span = max_len - 2
    starts = rng.integers(0, len(tokens) - span, size=batch)
    body = np.stack([tokens[s:s + span] for s in starts]).astype(np.int64)
    lengths = np.where(rng.random(batch) < short_frac, rng.integers(3, 33, size=batch), span)
    ids = np.full((batch, max_len), PAD_ID, dtype=np.int64)
    ids[:, 0] = CLS_ID
    for i, n in enumerate(lengths):
        ids[i, 1:n + 1] = body[i, :n]
        ids[i, n + 1] = SEP_ID
    return torch.from_numpy(ids), torch.from_numpy((ids != PAD_ID).astype(np.int64))


def mask_tokens(ids: torch.Tensor, vocab_size: int, mask_prob: float, gen: torch.Generator):
    """BERT masking: of the selected positions, 80% -> [MASK], 10% -> random token, 10% unchanged."""
    labels = ids.clone()
    maskable = ids >= N_SPECIAL
    selected = (torch.rand(ids.shape, generator=gen) < mask_prob) & maskable
    labels[~selected] = -100
    roll = torch.rand(ids.shape, generator=gen)
    inputs = torch.where(selected & (roll < 0.8), torch.full_like(ids, MASK_ID), ids)
    random_ids = torch.randint(N_SPECIAL, vocab_size, ids.shape, generator=gen)
    inputs = torch.where(selected & (roll >= 0.8) & (roll < 0.9), random_ids, inputs)
    return inputs, labels


def lr_at(step, total, warmup, peak, floor_frac=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return peak * (floor_frac + (1 - floor_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def param_groups(model, weight_decay):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]  # norms and biases
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, val_tokens, args, cfg, device, n_batches=20):
    model.eval()
    rng = np.random.default_rng(1234)  # fixed windows + masks: comparable across evals
    gen = torch.Generator().manual_seed(1234)
    losses, accs = [], []
    for _ in range(n_batches):
        ids, attn = sample_windows(val_tokens, args.batch, cfg.max_len, rng, args.short_frac)
        inputs, labels = mask_tokens(ids, cfg.vocab_size, args.mask_prob, gen)
        with autocast(device):
            loss, acc = model(inputs.to(device), attn.to(device), labels.to(device))
        losses.append(loss.item())
        accs.append(acc.item())
    model.train()
    return float(np.mean(losses)), float(np.mean(accs))


def autocast(device):
    # bf16 on GPU for speed; fp32 on CPU (CPU bf16 autocast is slower on most x86/ARM).
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="decisionlm/data/pretrain")
    ap.add_argument("--preset", default="micro", choices=["nano", "micro", "max"])
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--mask-prob", type=float, default=0.2)  # >15% helps small encoders
    ap.add_argument("--short-frac", type=float, default=0.3)  # share of short, padded rows
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="decisionlm/train/checkpoints/pretrain")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(args.data, "meta.json")) as f:
        meta = json.load(f)
    cfg = get_config(args.preset, vocab_size=meta["vocab_size"])
    train_tokens = np.memmap(os.path.join(args.data, "train.bin"), dtype=np.uint16, mode="r")
    val_tokens = np.memmap(os.path.join(args.data, "val.bin"), dtype=np.uint16, mode="r")

    torch.manual_seed(args.seed)
    model = MLMModel(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    start_step = 0
    resume = latest_checkpoint(args.out, "step")
    if resume:
        ckpt = load_checkpoint(resume)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"resumed from {resume} at step {start_step}")

    print(f"device={device} params={count_params(model):,} (encoder {count_params(model.encoder):,}) "
          f"train_tokens={len(train_tokens):,} config={cfg.to_dict()}")
    tokens_per_step = args.batch * cfg.max_len  # upper bound: short rows are padded
    print(f"planned tokens seen: {args.steps * tokens_per_step:,} "
          f"(~{args.steps * tokens_per_step / max(len(train_tokens), 1):.1f} passes over the corpus)")

    def state(step, loss):
        return {"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "config": cfg.to_dict(), "args": vars(args), "loss": loss}

    step, loss_val, t0 = start_step, float("nan"), time.time()
    last_done = start_step - 1  # last step whose optimizer update completed
    model.train()
    try:
        for step in range(start_step, args.steps):
            # Seeded per step: a resumed run sees exactly the batches it would have seen.
            rng = np.random.default_rng(args.seed * 1_000_003 + step)
            gen = torch.Generator().manual_seed(args.seed * 1_000_003 + step)
            ids, attn = sample_windows(train_tokens, args.batch, cfg.max_len, rng, args.short_frac)
            inputs, labels = mask_tokens(ids, cfg.vocab_size, args.mask_prob, gen)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.steps, args.warmup, args.lr)
            with autocast(device):
                loss, acc = model(inputs.to(device), attn.to(device), labels.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            last_done = step
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"non-finite loss at step {step}")

            if step % args.log_every == 0:
                dt = time.time() - t0
                t0 = time.time()
                tps = tokens_per_step * (args.log_every if step > start_step else 1) / max(dt, 1e-9)
                print(f"step {step:7d} | loss {loss_val:.4f} | mlm_acc {acc.item():.3f} | "
                      f"lr {opt.param_groups[0]['lr']:.2e} | gnorm {gnorm:.2f} | {tps:,.0f} tok/s", flush=True)
            if step > 0 and step % args.eval_every == 0:
                vl, va = evaluate(model, val_tokens, args, cfg, device)
                print(f"  eval step {step} | val_loss {vl:.4f} | val_mlm_acc {va:.3f}", flush=True)
            if step > 0 and step % args.ckpt_every == 0:
                save_checkpoint(state(step, loss_val), args.out, f"step_{step:08d}")
    except BaseException:
        # CLAUDE.md 5.2: never lose progress on a crash or Ctrl-C.
        if last_done >= start_step:
            path = save_checkpoint(state(last_done, loss_val), args.out, f"step_{last_done:08d}")
            print(f"\ninterrupted; saved {path}. Re-run the same command to resume.")
        raise

    save_checkpoint(state(step, loss_val), args.out, f"step_{step:08d}")
    vl, va = evaluate(model, val_tokens, args, cfg, device)
    final = os.path.join(args.out, "encoder_final.pt")
    torch.save({"encoder": model.encoder.state_dict(), "config": cfg.to_dict(),
                "tokenizer": meta["tokenizer"], "val_loss": vl, "val_mlm_acc": va}, final)
    print(f"done | val_loss {vl:.4f} | val_mlm_acc {va:.3f} | saved {final}")


if __name__ == "__main__":
    main()
