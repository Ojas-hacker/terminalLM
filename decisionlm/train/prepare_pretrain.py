"""Tokenise a raw text corpus once into flat uint16 token streams for pretraining.

    python -m decisionlm.train.prepare_pretrain --files corpus/*.txt corpus/*.jsonl \
        --tokenizer decisionlm/models/tokenizer.json --out decisionlm/data/pretrain

Writes train.bin / val.bin (documents joined by [SEP]) and meta.json. Pretraining
then samples random 128-token windows from these, so tokenisation cost is paid once.
"""
import argparse
import json
import os
import random

import numpy as np

from decisionlm.tokenization import SEP_ID, iter_texts, load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--tokenizer", default="decisionlm/models/tokenizer.json")
    ap.add_argument("--out", default="decisionlm/data/pretrain")
    ap.add_argument("--val-fraction", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    assert tok.get_vocab_size() < 2**16, "uint16 storage needs vocab < 65536"
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    files = {s: open(os.path.join(args.out, f"{s}.bin"), "wb") for s in ("train", "val")}
    counts = {"train": 0, "val": 0}
    docs = 0

    def flush(batch):
        for enc in tok.encode_batch(batch, add_special_tokens=False):
            split = "val" if rng.random() < args.val_fraction else "train"
            arr = np.array(enc.ids + [SEP_ID], dtype=np.uint16)
            arr.tofile(files[split])
            counts[split] += len(arr)

    batch = []
    for text in iter_texts(args.files):
        batch.append(text)
        docs += 1
        if len(batch) == args.batch:
            flush(batch)
            batch = []
            if docs % 200_000 == 0:
                print(f"{docs:,} docs, {counts['train']:,} train tokens")
    if batch:
        flush(batch)
    for f in files.values():
        f.close()

    meta = {"docs": docs, "train_tokens": counts["train"], "val_tokens": counts["val"],
            "vocab_size": tok.get_vocab_size(), "tokenizer": os.path.abspath(args.tokenizer)}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
