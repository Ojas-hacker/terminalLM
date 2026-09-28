"""Dynamic INT8 quantization with the CLAUDE.md 5.4 quality gate.

    python -m decisionlm.export.quantize --fp32 decisionlm/models/decisionlm.onnx \
        --out decisionlm/models/decisionlm_int8.onnx --val decisionlm/data/questions/val.jsonl

Runs FP32 and INT8 on the same validation questions. INT8 is kept only if the
mean cosine similarity of the probability vectors is >= 0.92, the answer
matches FP32 on >= 98% of questions, and no language or task group falls below
the cosine gate. Otherwise the FP32 model is copied to --out, so the deploy
path always holds a working model.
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

from decisionlm.export.export_onnx import INPUTS, val_inputs
from decisionlm.tokenization import load_tokenizer

MIN_COSINE = 0.92
MIN_AGREEMENT = 0.98


def run(path, arrays):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return sess.run(None, dict(zip(INPUTS, arrays)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="decisionlm/models/decisionlm.onnx")
    ap.add_argument("--out", default="decisionlm/models/decisionlm_int8.onnx")
    ap.add_argument("--val", default="decisionlm/data/questions/val.jsonl")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()

    model_dir = os.path.dirname(os.path.abspath(args.fp32))
    info = json.load(open(os.path.join(model_dir, "model_info.json")))
    tok = load_tokenizer(os.path.join(model_dir, "tokenizer.json"))

    pre = args.fp32.replace(".onnx", "_pre.onnx")
    candidate = args.out.replace(".onnx", "_candidate.onnx")
    # ORT's symbolic shape inference cannot resolve the RoPE slice; ONNX inference suffices.
    quant_pre_process(args.fp32, pre, skip_symbolic_shape=True)
    quantize_dynamic(pre, candidate, weight_type=QuantType.QInt8, per_channel=True)
    os.remove(pre)

    rows, arrays = val_inputs(args.val, tok, info["max_len"], args.n)
    fp, q8 = run(args.fp32, arrays), run(candidate, arrays)
    sims = (fp * q8).sum(-1) / (np.linalg.norm(fp, axis=-1) * np.linalg.norm(q8, axis=-1) + 1e-12)
    agree = fp.argmax(-1) == q8.argmax(-1)
    groups = defaultdict(list)
    for r, s in zip(rows, sims):
        groups[f"lang:{r.get('lang', '?')}"].append(s)
        groups[f"task:{r.get('task', '?')}"].append(s)

    print(f"size: fp32 {os.path.getsize(args.fp32) / 1e6:.1f} MB -> int8 {os.path.getsize(candidate) / 1e6:.1f} MB")
    print(f"mean cosine {sims.mean():.4f} (min {sims.min():.4f}) | answer agreement {agree.mean():.4f}")
    for g, s in sorted(groups.items()):
        print(f"  {g:28s} mean cosine {np.mean(s):.4f} over {len(s)}")

    passed = (sims.mean() >= MIN_COSINE and agree.mean() >= MIN_AGREEMENT
              and all(np.mean(s) >= MIN_COSINE for s in groups.values()))
    if passed:
        os.replace(candidate, args.out)
        print(f"INT8 accepted ✓ -> {args.out}")
    else:
        os.remove(candidate)
        shutil.copy(args.fp32, args.out)
        print(f"INT8 REJECTED: quality gate failed; deployed FP32 copy at {args.out}")


if __name__ == "__main__":
    main()
