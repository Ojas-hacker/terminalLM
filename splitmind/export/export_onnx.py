"""Export the fine-tuned decision model to FP32 ONNX and verify it (CLAUDE.md 5.3).

    python -m splitmind.export.export_onnx --ckpt splitmind/train/checkpoints/finetune/decision_best.pt \
        --out splitmind/models/splitmind.onnx

Verification: onnx.checker, an ONNX Runtime run, and a numeric parity check
against PyTorch on real validation sentences. Do not quantize until all pass.
"""
import argparse
import json
import os
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch

from splitmind.schema import Schema
from splitmind.tokenization import load_tokenizer
from splitmind.train.config import ModelConfig
from splitmind.train.model import DecisionModel, ExportWrapper


def output_names(schema):
    return [f"{n}_probs" for n in schema.cat_names] + ["numbers", "numbers_std"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="splitmind/train/checkpoints/finetune/decision_best.pt")
    ap.add_argument("--out", default="splitmind/models/splitmind.onnx")
    ap.add_argument("--val", default="splitmind/data/val.jsonl")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    schema = Schema(ckpt["schema"])
    cfg = ModelConfig(**ckpt["config"])
    model = DecisionModel(cfg, schema)
    model.load_state_dict(ckpt["model"])
    wrapper = ExportWrapper(model, schema).eval()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    # Ship tokenizer + schema next to the model so the Pi needs nothing from the training tree.
    tok_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.abspath(ckpt["tokenizer"]) != tok_dst:
        shutil.copy(ckpt["tokenizer"], tok_dst)
    with open(os.path.join(out_dir, "schema.json"), "w", encoding="utf-8") as f:
        json.dump(schema.spec, f, ensure_ascii=False, indent=2)

    dummy_ids = torch.zeros(1, schema.max_len, dtype=torch.long)
    dummy_mask = torch.ones(1, schema.max_len, dtype=torch.long)
    names = output_names(schema)
    torch.onnx.export(
        wrapper, (dummy_ids, dummy_mask), args.out,
        export_params=True, opset_version=17, do_constant_folding=True,
        input_names=["input_ids", "attention_mask"], output_names=names,
        dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_len"},
                      "attention_mask": {0: "batch_size", 1: "seq_len"},
                      **{n: {0: "batch_size"} for n in names}},
    )
    onnx.checker.check_model(onnx.load(args.out))
    print("ONNX export verified ✓")

    tok = load_tokenizer(ckpt["tokenizer"], max_len=schema.max_len)
    texts = [json.loads(l)["text"] for l in open(args.val, encoding="utf-8")][:64]
    encs = tok.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input_ids": ids, "attention_mask": mask})
    print("Runtime inference verified ✓", [o.shape for o in ort_out])

    with torch.no_grad():
        torch_out = wrapper(torch.from_numpy(ids), torch.from_numpy(mask))
    # Relative tolerance: "numbers" is in real units (duration_ms up to 60000).
    ok = True
    for name, a, b in zip(names, ort_out, torch_out):
        b = b.numpy()
        rel = float((np.abs(a - b) / (np.abs(b) + 1e-3)).max())
        ok &= bool(np.allclose(a, b, rtol=1e-3, atol=1e-4))
        print(f"parity {name:12s} max rel diff {rel:.2e}")
    agree = float((ort_out[0].argmax(-1) == torch_out[0].numpy().argmax(-1)).mean())
    print(f"decision agreement {agree:.3f}")
    assert ok and agree == 1.0, "ONNX output diverges from PyTorch"
    print(f"Parity verified ✓  ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
