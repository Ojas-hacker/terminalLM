"""Export the question model to FP32 ONNX and verify it (CLAUDE.md 5.3).

    python -m decisionlm.export.export_onnx --ckpt decisionlm/train/checkpoints/decisions/decision_best.pt \
        --out decisionlm/models/decisionlm.onnx --val decisionlm/data/questions/val.jsonl

Inputs: input_ids, attention_mask (B, T); option_positions, option_mask (B, K).
Output: probs (B, K), calibrated. Verification: onnx.checker, an ONNX Runtime run,
and parity with PyTorch on real validation questions. Quantize only after all pass.
"""
import argparse
import json
import os
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch

from decisionlm.questions import collate, options_of, pack
from decisionlm.tokenization import load_tokenizer
from decisionlm.train.config import ModelConfig
from decisionlm.train.model import ExportWrapper, QuestionModel

INPUTS = ["input_ids", "attention_mask", "option_positions", "option_mask"]


def val_inputs(path, tok, max_len, n):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")][:n]
    packed = [pack(tok, r["state"], r["question"], options_of(r), max_len) for r in rows]
    return rows, collate(packed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="decisionlm/train/checkpoints/decisions/decision_best.pt")
    ap.add_argument("--out", default="decisionlm/models/decisionlm.onnx")
    ap.add_argument("--val", default="decisionlm/data/questions/val.jsonl")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    model = QuestionModel(cfg)
    model.load_state_dict(ckpt["model"])
    wrapper = ExportWrapper(model).eval()

    # Ship tokenizer + model info next to the model: the device needs nothing else.
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    tok_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.abspath(ckpt["tokenizer"]) != tok_dst:
        shutil.copy(ckpt["tokenizer"], tok_dst)
    with open(os.path.join(out_dir, "model_info.json"), "w") as f:
        json.dump({"max_len": cfg.max_len, "temperature": float(model.temperature), "config": cfg.to_dict()}, f, indent=2)

    tok = load_tokenizer(tok_dst)
    rows, arrays = val_inputs(args.val, tok, cfg.max_len, 64)
    dummy = tuple(torch.from_numpy(a[:2]) for a in arrays)
    torch.onnx.export(
        wrapper, dummy, args.out, export_params=True, opset_version=17, do_constant_folding=True,
        input_names=INPUTS, output_names=["probs"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}, "attention_mask": {0: "batch", 1: "seq_len"},
                      "option_positions": {0: "batch", 1: "n_options"}, "option_mask": {0: "batch", 1: "n_options"},
                      "probs": {0: "batch", 1: "n_options"}},
    )
    onnx.checker.check_model(onnx.load(args.out))
    print("ONNX export verified ✓")

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ort_probs = sess.run(None, dict(zip(INPUTS, arrays)))[0]
    print("Runtime inference verified ✓", ort_probs.shape)
    with torch.no_grad():
        torch_probs = wrapper(*(torch.from_numpy(a) for a in arrays)).numpy()
    diff = float(np.abs(ort_probs - torch_probs).max())
    agree = float((ort_probs.argmax(-1) == torch_probs.argmax(-1)).mean())
    print(f"parity vs PyTorch: max abs diff {diff:.2e}, answer agreement {agree:.3f}")
    assert diff < 1e-4 and agree == 1.0, "ONNX output diverges from PyTorch"
    print(f"Parity verified ✓  ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
