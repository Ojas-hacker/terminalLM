"""Stage 2: fine-tune the pretrained encoder into a typed decision model.

    python -m splitmind.train.finetune --pretrained splitmind/train/checkpoints/pretrain/encoder_final.pt \
        --schema splitmind/schemas/splitmind_action.json \
        --train splitmind/data/train.jsonl --val splitmind/data/val.jsonl \
        --out splitmind/train/checkpoints/finetune

Losses: cross-entropy per categorical field, Gaussian NLL per numeric field (the
model learns a value and how sure it is). After training, a softmax temperature is
fitted on the validation set so `confidence` means what it says, which the
clarify-below-0.4 rule depends on. Output: <out>/decision_best.pt.
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from splitmind.schema import Schema
from splitmind.tokenization import load_tokenizer
from splitmind.train.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from splitmind.train.config import ModelConfig, get_config
from splitmind.train.model import DecisionModel, count_params


def load_split(path, schema, tok):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    encs = tok.encode_batch([r["text"] for r in rows])
    targets = [schema.encode_targets(r) for r in rows]
    return {
        "input_ids": torch.tensor([e.ids for e in encs]),
        "attention_mask": torch.tensor([e.attention_mask for e in encs]),
        "cats": torch.tensor([t[0] for t in targets]),
        "nums": torch.tensor([t[1] for t in targets], dtype=torch.float32),
        "num_mask": torch.tensor([t[2] for t in targets], dtype=torch.float32),
        "rows": rows,
    }


def batches(data, batch_size, shuffle, gen=None):
    n = len(data["input_ids"])
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield {k: v[idx] for k, v in data.items() if k != "rows"}


def compute_loss(model, b, device, label_smoothing):
    cat_logits, mean, logvar = model(b["input_ids"].to(device), b["attention_mask"].to(device))
    cats = b["cats"].to(device)
    loss = sum(F.cross_entropy(l.float(), cats[:, i], ignore_index=-100, label_smoothing=label_smoothing)
               for i, l in enumerate(cat_logits))
    mask = b["num_mask"].to(device)
    if mask.sum() > 0:
        nll = F.gaussian_nll_loss(mean, b["nums"].to(device), torch.exp(logvar), reduction="none")
        loss = loss + (nll * mask).sum() / mask.sum()
    return loss, cat_logits, mean


@torch.no_grad()
def evaluate(model, data, schema, device, batch_size=128):
    model.eval()
    all_logits = [[] for _ in schema.cat_names]
    means = []
    for b in batches(data, batch_size, shuffle=False):
        cat_logits, mean, _ = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        for i, l in enumerate(cat_logits):
            all_logits[i].append(l.float().cpu())
        means.append(mean.cpu())
    model.train()
    logits = [torch.cat(l) for l in all_logits]
    mean = torch.cat(means)
    metrics = {}
    for i, name in enumerate(schema.cat_names):
        t = data["cats"][:, i]
        ok = t != -100
        metrics[f"{name}_acc"] = (logits[i].argmax(-1)[ok] == t[ok]).float().mean().item()
    for j, name in enumerate(schema.num_names):  # MAE in real units, only where labelled + relevant
        m = data["num_mask"][:, j].bool()
        if m.any():
            pred = [schema.denormalize(name, z) for z in mean[m, j].tolist()]
            gold = [schema.denormalize(name, z) for z in data["nums"][m, j].tolist()]
            metrics[f"{name}_mae"] = sum(abs(p - g) for p, g in zip(pred, gold)) / len(pred)
    return metrics, logits


def lr_scale(step, warmup, total):
    """Linear warmup, then cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min((step - warmup) / max(total - warmup, 1), 1.0)))


def fit_temperature(logits, targets):
    """Temperature scaling (Guo et al. 2017): one scalar per field, minimising val NLL."""
    ok = targets != -100
    logits, targets = logits[ok], targets[ok]
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), targets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0))


def expected_calibration_error(logits, targets, temperature, n_bins=10):
    ok = targets != -100
    probs = F.softmax(logits[ok] / temperature, dim=-1)
    conf, pred = probs.max(-1)
    correct = (pred == targets[ok]).float()
    ece = 0.0
    for lo in range(n_bins):
        in_bin = (conf > lo / n_bins) & (conf <= (lo + 1) / n_bins)
        if in_bin.any():
            ece += in_bin.float().mean().item() * abs(conf[in_bin].mean().item() - correct[in_bin].mean().item())
    return ece


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", help="encoder_final.pt from pretrain.py (omit only for ablations)")
    ap.add_argument("--preset", default="micro", help="used only without --pretrained")
    ap.add_argument("--tokenizer", default="splitmind/models/tokenizer.json")
    ap.add_argument("--schema", default="splitmind/schemas/splitmind_action.json")
    ap.add_argument("--train", default="splitmind/data/train.jsonl")
    ap.add_argument("--val", default="splitmind/data/val.jsonl")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-encoder", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="splitmind/train/checkpoints/finetune")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema = Schema.load(args.schema)

    if args.pretrained:
        pre = load_checkpoint(args.pretrained)
        cfg = ModelConfig(**pre["config"])
        tokenizer_path = pre.get("tokenizer", args.tokenizer)
        if not os.path.exists(tokenizer_path):
            tokenizer_path = args.tokenizer
    else:
        pre, tokenizer_path = None, args.tokenizer
    tok = load_tokenizer(tokenizer_path, max_len=schema.max_len)
    if not pre:
        cfg = get_config(args.preset, vocab_size=tok.get_vocab_size())
    assert cfg.max_len >= schema.max_len, "schema max_len exceeds the model's RoPE table"
    assert tok.get_vocab_size() == cfg.vocab_size, "tokenizer does not match the pretrained model"

    model = DecisionModel(cfg, schema).to(device)
    if pre:
        model.encoder.load_state_dict(pre["encoder"])
        print(f"loaded pretrained encoder (val_mlm_acc={pre.get('val_mlm_acc')})")
    else:
        print("WARNING: no --pretrained encoder; training from random init")
    print(f"params: {count_params(model):,}")

    train = load_split(args.train, schema, tok)
    val = load_split(args.val, schema, tok)
    print(f"train {len(train['rows'])} | val {len(val['rows'])}")

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([
        {"params": list(model.encoder.parameters()), "lr": args.lr_encoder},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=args.weight_decay)
    peak = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = math.ceil(len(train["rows"]) / args.batch)
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(args.warmup_frac * total))

    start_epoch, best_score = 0, -1.0
    resume = latest_checkpoint(args.out, "epoch")
    if resume:
        ckpt = load_checkpoint(resume)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch, best_score = ckpt["epoch"] + 1, ckpt["best_score"]
        print(f"resumed from {resume}")

    def state(epoch, metrics):
        return {"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "config": cfg.to_dict(), "schema": schema.spec, "tokenizer": os.path.abspath(tokenizer_path),
                "metrics": metrics, "best_score": best_score}

    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "decision_best.pt")
    gen = torch.Generator().manual_seed(args.seed)
    step = start_epoch * steps_per_epoch
    epoch = start_epoch
    try:
        for epoch in range(start_epoch, args.epochs):
            gen.manual_seed(args.seed + epoch)
            total_loss = 0.0
            for b in batches(train, args.batch, shuffle=True, gen=gen):
                scale = lr_scale(step, warmup, total)
                for g, lr in zip(opt.param_groups, peak):
                    g["lr"] = lr * scale
                loss, _, _ = compute_loss(model, b, device, args.label_smoothing)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += loss.item()
                step += 1
            metrics, _ = evaluate(model, val, schema, device)
            score = metrics[f"{schema.decision_field}_acc"]
            print(f"epoch {epoch} | train_loss {total_loss / steps_per_epoch:.4f} | "
                  + " | ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)
            if score > best_score:
                best_score = score
                torch.save(state(epoch, metrics), best_path)
            save_checkpoint(state(epoch, metrics), args.out, f"epoch_{epoch:03d}")
    except BaseException:
        save_checkpoint(state(epoch, {}), args.out, f"crash_epoch_{epoch:03d}")
        print(f"\ninterrupted during epoch {epoch}; partial weights saved as crash_epoch_{epoch:03d}.pt. "
              "Re-running resumes from the last completed epoch.")
        raise

    # Calibrate the best model's confidence on validation data.
    best = load_checkpoint(best_path)
    model.load_state_dict(best["model"])
    metrics, logits = evaluate(model, val, schema, device)
    temps = []
    for i, name in enumerate(schema.cat_names):
        t = fit_temperature(logits[i], val["cats"][:, i])
        before = expected_calibration_error(logits[i], val["cats"][:, i], 1.0)
        after = expected_calibration_error(logits[i], val["cats"][:, i], t)
        print(f"calibration {name}: T={t:.3f}  ECE {before:.4f} -> {after:.4f}")
        temps.append(t)
    model.temperature.copy_(torch.tensor(temps))
    best["model"] = model.state_dict()
    best["metrics"] = metrics
    torch.save(best, best_path)
    print(f"best {schema.decision_field}_acc {best_score:.4f} | saved {best_path}")


if __name__ == "__main__":
    main()
