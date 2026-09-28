"""Stage 2: teach the pretrained encoder to answer typed questions.

    python -m decisionlm.train.train_decisions \
        --pretrained decisionlm/train/checkpoints/pretrain/encoder_final.pt \
        --train decisionlm/data/questions/train.jsonl --val decisionlm/data/questions/val.jsonl \
        --out decisionlm/train/checkpoints/decisions

Rows: {"state", "question", "type": choice|score|bool, "options"/"levels", "answer" or
"probs", optional "task"}. The loss is cross-entropy against the target
distribution. Log loss is a proper scoring rule (it is lowest when the predicted
probabilities match the true frequencies), so the model is pushed toward honest
probabilities; a temperature fitted on validation data then corrects what is
left. Soft "probs" targets let a row say "70/30" when the answer is genuinely
uncertain. Output: <out>/decision_best.pt.
"""
import argparse
import json
import math
import os
import random
from collections import defaultdict

import torch
import torch.nn.functional as F

from decisionlm.questions import MAX_OPTIONS, collate, options_of, pack, target_distribution
from decisionlm.tokenization import load_tokenizer
from decisionlm.train.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from decisionlm.train.config import ModelConfig, get_config
from decisionlm.train.model import QuestionModel, count_params


def encode_rows(rows, tok, max_len, rng=None):
    """Packs rows; with rng, each row's options are shuffled (fresh every epoch)."""
    packed, targets = [], []
    for r in rows:
        opts = options_of(r)
        tgt = target_distribution(r, opts)
        if rng is not None:
            order = list(range(len(opts)))
            rng.shuffle(order)
            opts, tgt = [opts[i] for i in order], [tgt[i] for i in order]
        packed.append(pack(tok, r["state"], r["question"], opts, max_len))
        targets.append(tgt)
    return packed, targets


def to_batch(packed, targets, device):
    ids, attn, pos, mask = (torch.from_numpy(a).to(device) for a in collate(packed))
    tgt = torch.zeros(mask.shape, dtype=torch.float32)
    for i, t in enumerate(targets):
        tgt[i, :len(t)] = torch.tensor(t)
    tgt = tgt / tgt.sum(-1, keepdim=True).clamp(min=1e-9)
    return ids, attn, pos, mask, tgt.to(device)


def soft_ce(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()


@torch.no_grad()
def predict(model, packed, targets, device, batch_size=64):
    model.eval()
    logits, tgts = [], []
    for i in range(0, len(packed), batch_size):
        ids, attn, pos, mask, tgt = to_batch(packed[i:i + batch_size], targets[i:i + batch_size], device)
        l = model(ids, attn, pos, mask).cpu()
        k = l.shape[1]  # batches differ in option count: pad all to MAX_OPTIONS slots
        logits.append(F.pad(l, (0, MAX_OPTIONS - k), value=-1e4))
        tgts.append(F.pad(tgt.cpu(), (0, MAX_OPTIONS - k)))
    model.train()
    return torch.cat(logits), torch.cat(tgts)


def metrics(logits, tgt, rows, temperature=1.0, n_bins=10):
    probs = F.softmax(logits / temperature, dim=-1)
    conf, pred = probs.max(-1)
    correct = (pred == tgt.argmax(-1)).float()
    ece = 0.0
    for b in range(n_bins):
        in_bin = (conf > b / n_bins) & (conf <= (b + 1) / n_bins)
        if in_bin.any():
            ece += in_bin.float().mean().item() * abs(conf[in_bin].mean().item() - correct[in_bin].mean().item())
    out = {"acc": correct.mean().item(), "log_loss": soft_ce(logits / temperature, tgt).item(), "ece": ece}
    by_task = defaultdict(list)
    for r, c in zip(rows, correct.tolist()):
        by_task[r.get("task", "all")].append(c)
    out["by_task"] = {t: sum(v) / len(v) for t, v in sorted(by_task.items())}
    return out


def fit_temperature(logits, tgt):
    """Temperature scaling (Guo et al. 2017): one scalar minimising validation log loss."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = soft_ce(logits / log_t.exp(), tgt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0))


def lr_scale(step, warmup, total):
    """Linear warmup, then cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min((step - warmup) / max(total - warmup, 1), 1.0)))


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", help="encoder_final.pt from pretrain.py (omit only for ablations)")
    ap.add_argument("--preset", default="micro", help="used only without --pretrained")
    ap.add_argument("--tokenizer", default="decisionlm/models/tokenizer.json")
    ap.add_argument("--train", default="decisionlm/data/questions/train.jsonl")
    ap.add_argument("--val", default="decisionlm/data/questions/val.jsonl")
    ap.add_argument("--heldout", help="optional: questions never seen in training (zero-shot check)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-encoder", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="decisionlm/train/checkpoints/decisions")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pre, tokenizer_path = None, args.tokenizer
    if args.pretrained:
        pre = load_checkpoint(args.pretrained)
        cfg = ModelConfig(**pre["config"])
        if os.path.exists(pre.get("tokenizer", "")):
            tokenizer_path = pre["tokenizer"]
    tok = load_tokenizer(tokenizer_path)
    if not pre:
        cfg = get_config(args.preset, vocab_size=tok.get_vocab_size())
    assert tok.get_vocab_size() == cfg.vocab_size, "tokenizer does not match the pretrained model"

    model = QuestionModel(cfg).to(device)
    if pre:
        model.encoder.load_state_dict(pre["encoder"])
        print(f"loaded pretrained encoder (val_mlm_acc={pre.get('val_mlm_acc')})")
    else:
        print("WARNING: no --pretrained encoder; training from random init")
    print(f"params: {count_params(model):,} | max_len {cfg.max_len}")

    train_rows, val_rows = read_jsonl(args.train), read_jsonl(args.val)
    val_packed, val_tgt = encode_rows(val_rows, tok, cfg.max_len)
    held = None
    if args.heldout:
        held_rows = read_jsonl(args.heldout)
        held = (held_rows, *encode_rows(held_rows, tok, cfg.max_len))
    print(f"train {len(train_rows)} | val {len(val_rows)}" + (f" | heldout {len(held[0])}" if held else ""))

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([
        {"params": list(model.encoder.parameters()), "lr": args.lr_encoder},
        {"params": head_params, "lr": args.lr_head},
    ], weight_decay=args.weight_decay)
    peak = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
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

    def state(epoch, m):
        return {"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                "config": cfg.to_dict(), "tokenizer": os.path.abspath(tokenizer_path),
                "metrics": m, "best_score": best_score}

    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "decision_best.pt")
    step = start_epoch * steps_per_epoch
    epoch = start_epoch
    try:
        for epoch in range(start_epoch, args.epochs):
            rng = random.Random(args.seed * 1000 + epoch)  # per-epoch: resume-safe
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            packed, targets = encode_rows([train_rows[i] for i in order], tok, cfg.max_len, rng)
            total_loss = 0.0
            for i in range(0, len(packed), args.batch):
                for g, lr in zip(opt.param_groups, peak):
                    g["lr"] = lr * lr_scale(step, warmup, total)
                ids, attn, pos, mask, tgt = to_batch(packed[i:i + args.batch], targets[i:i + args.batch], device)
                loss = soft_ce(model(ids, attn, pos, mask), tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += loss.item()
                step += 1
            m = metrics(*predict(model, val_packed, val_tgt, device), val_rows)
            line = f"epoch {epoch} | train_loss {total_loss / steps_per_epoch:.4f} | val_acc {m['acc']:.4f} | val_log_loss {m['log_loss']:.4f}"
            if held:
                hm = metrics(*predict(model, held[1], held[2], device), held[0])
                line += f" | heldout_acc {hm['acc']:.4f}"
            print(line, flush=True)
            if m["acc"] > best_score:
                best_score = m["acc"]
                torch.save(state(epoch, m), best_path)
            save_checkpoint(state(epoch, m), args.out, f"epoch_{epoch:03d}")
    except BaseException:
        save_checkpoint(state(epoch, {}), args.out, f"crash_epoch_{epoch:03d}")
        print(f"\ninterrupted during epoch {epoch}; partial weights saved as crash_epoch_{epoch:03d}.pt. "
              "Re-running resumes from the last completed epoch.")
        raise

    # Calibrate the best model on validation questions.
    best = load_checkpoint(best_path)
    model.load_state_dict(best["model"])
    val_logits, val_t = predict(model, val_packed, val_tgt, device)
    t = fit_temperature(val_logits, val_t)
    before, after = metrics(val_logits, val_t, val_rows), metrics(val_logits, val_t, val_rows, t)
    print(f"calibration: T={t:.3f} | ECE {before['ece']:.4f} -> {after['ece']:.4f} | "
          f"log loss {before['log_loss']:.4f} -> {after['log_loss']:.4f}")
    print("val accuracy by task: " + ", ".join(f"{k} {v:.3f}" for k, v in after["by_task"].items()))
    if held:
        hm = metrics(*predict(model, held[1], held[2], device), held[0], t)
        print(f"heldout (zero-shot) acc {hm['acc']:.4f} | ECE {hm['ece']:.4f} | by task: "
              + ", ".join(f"{k} {v:.3f}" for k, v in hm["by_task"].items()))
    model.temperature.fill_(t)
    best["model"] = model.state_dict()
    best["metrics"] = after
    torch.save(best, best_path)
    print(f"best val_acc {best_score:.4f} | saved {best_path}")


if __name__ == "__main__":
    main()
