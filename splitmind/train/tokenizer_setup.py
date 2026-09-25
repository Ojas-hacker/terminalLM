"""Train the SplitMind tokenizer on the pretraining corpus, then sanity-check it.

    python -m splitmind.train.tokenizer_setup --files corpus/*.txt corpus/*.jsonl \
        --vocab-size 16384 --out splitmind/models/tokenizer.json

Train it on the same mix you pretrain on (Hindi + English + Hinglish). The
vocabulary is fixed after this step: changing it later means pretraining again.
"""
import argparse

from splitmind.tokenization import UNK_ID, load_tokenizer, train_tokenizer

PROBES = [
    "आगे बढ़ो",
    "3 सेकंड तक धीरे से पीछे जाओ",
    "thoda aage chalo, dheere",
    "Turn left slowly for 2 seconds",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--out", default="splitmind/models/tokenizer.json")
    args = ap.parse_args()

    train_tokenizer(args.files, args.vocab_size, args.out)
    tok = load_tokenizer(args.out)
    print(f"vocab size: {tok.get_vocab_size()}")
    for text in PROBES:
        enc = tok.encode(text)
        assert UNK_ID not in enc.ids, f"<unk> in {text!r}"
        assert tok.decode(enc.ids) == text, f"round-trip failed: {tok.decode(enc.ids)!r} != {text!r}"
        print(f"{len(enc.ids):3d} tokens  {text!r}  ->  {enc.tokens}")
    print("Tokenizer verified ✓ (no <unk>, lossless round-trip)")


if __name__ == "__main__":
    main()
