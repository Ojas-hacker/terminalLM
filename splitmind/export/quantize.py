"""Dynamic INT8 quantization with the CLAUDE.md 5.4 quality gate.

    python -m splitmind.export.quantize --fp32 splitmind/models/splitmind.onnx \
        --out splitmind/models/splitmind_int8.onnx

Runs FP32 and INT8 on the same inputs (every language in the val set). The INT8
model is kept only if mean cosine similarity of the outputs is >= 0.92, the
decision matches FP32 on >= 98% of inputs, and no language falls below the gate.
Otherwise the FP32 model is copied to --out so the deployed path always works.
"""
import argparse
import json
import os
import shutil
from collections import defaultdict

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from splitmind.tokenization import load_tokenizer

MIN_COSINE = 0.92
MIN_AGREEMENT = 0.98


def run(path, ids, mask):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sess.run(None, {"input_ids": ids, "attention_mask": mask})


def cosine(a, b):
    a, b = a.ravel(), b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="splitmind/models/splitmind.onnx")
    ap.add_argument("--out", default="splitmind/models/splitmind_int8.onnx")
    ap.add_argument("--val", default="splitmind/data/val.jsonl")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    model_dir = os.path.dirname(os.path.abspath(args.fp32))
    schema = json.load(open(os.path.join(model_dir, "schema.json"), encoding="utf-8"))
    tok = load_tokenizer(os.path.join(model_dir, "tokenizer.json"), max_len=schema["max_len"])

    pre = args.fp32.replace(".onnx", "_pre.onnx")
    candidate = args.out.replace(".onnx", "_candidate.onnx")
    # ORT's symbolic shape inference cannot resolve the RoPE slice; ONNX inference suffices.
    quant_pre_process(args.fp32, pre, skip_symbolic_shape=True)
    quantize_dynamic(pre, candidate, weight_type=QuantType.QInt8, per_channel=True)
    os.remove(pre)

    rows = [json.loads(l) for l in open(args.val, encoding="utf-8")][:args.n]
    encs = tok.encode_batch([r["text"] for r in rows])
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    fp = run(args.fp32, ids, mask)
    q8 = run(candidate, ids, mask)

    # Per-input similarity of the full output vector (all probabilities + numbers).
    # Numbers are divided by their range first, or duration_ms (up to 60000) would
    # dominate the vector and hide any damage to the probabilities.
    n_cat = len(schema["categories"])
    ranges = np.array([s["max"] - s["min"] for s in schema["numbers"].values()], dtype=np.float32)

    def as_vector(outs):
        parts = list(outs[:n_cat]) + [outs[n_cat] / ranges, outs[n_cat + 1]]
        return np.concatenate([o.reshape(len(rows), -1) for o in parts], axis=1)

    fp_vec, q8_vec = as_vector(fp), as_vector(q8)
    sims = np.array([cosine(a, b) for a, b in zip(fp_vec, q8_vec)])
    agree = fp[0].argmax(-1) == q8[0].argmax(-1)
    by_lang = defaultdict(list)
    for r, s in zip(rows, sims):
        by_lang[r.get("lang", "all")].append(s)

    print(f"size: fp32 {os.path.getsize(args.fp32) / 1e6:.1f} MB -> int8 {os.path.getsize(candidate) / 1e6:.1f} MB")
    print(f"mean cosine {sims.mean():.4f} (min {sims.min():.4f}) | decision agreement {agree.mean():.4f}")
    for lang, s in sorted(by_lang.items()):
        print(f"  {lang:5s} mean cosine {np.mean(s):.4f} over {len(s)}")

    passed = (sims.mean() >= MIN_COSINE and agree.mean() >= MIN_AGREEMENT
              and all(np.mean(s) >= MIN_COSINE for s in by_lang.values()))
    if passed:
        os.replace(candidate, args.out)
        print(f"INT8 accepted ✓ -> {args.out}")
    else:
        os.remove(candidate)
        shutil.copy(args.fp32, args.out)
        print(f"INT8 REJECTED: quality gate failed; deployed FP32 copy at {args.out}")


if __name__ == "__main__":
    main()
