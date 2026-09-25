"""On-device decision runtime for the Pi 4: text -> action JSON. Needs only numpy,
onnxruntime and tokenizers (no PyTorch).

The model directory must contain the .onnx file plus tokenizer.json and
schema.json (export_onnx.py writes all three).
"""
import json
import os
import time

import numpy as np
import onnxruntime as ort

from splitmind.schema import Schema
from splitmind.tokenization import load_tokenizer


class ActionGenerator:
    def __init__(self, model_path: str = "splitmind/models/splitmind_int8.onnx", threads: int = 4):
        model_dir = os.path.dirname(os.path.abspath(model_path))
        self.schema = Schema.load(os.path.join(model_dir, "schema.json"))
        self.tok = load_tokenizer(os.path.join(model_dir, "tokenizer.json"), max_len=self.schema.max_len)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = threads
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.n_cat = len(self.schema.cat_names)

    def decide(self, text: str) -> dict:
        """Returns {"ok": True, "action": {...}} or {"ok": False, "clarify": ...} when the
        model is not confident enough to move the robot."""
        t0 = time.perf_counter()
        enc = self.tok.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        t1 = time.perf_counter()
        outs = self.session.run(None, {"input_ids": ids, "attention_mask": mask})
        t2 = time.perf_counter()
        cat_probs = {name: outs[i][0].tolist() for i, name in enumerate(self.schema.cat_names)}
        numbers, numbers_std = outs[self.n_cat][0], outs[self.n_cat + 1][0]
        action = self.schema.to_action(cat_probs, numbers.tolist())
        timing = {"tokenize_ms": round((t1 - t0) * 1e3, 2), "inference_ms": round((t2 - t1) * 1e3, 2)}
        uncertainty = {n: round(float(s), 3) for n, s in zip(self.schema.num_names, numbers_std) if n in action}
        if action["confidence"] < self.schema.clarify_below:
            probs = cat_probs[self.schema.decision_field]
            top = sorted(zip(self.schema.categories[self.schema.decision_field], probs), key=lambda x: -x[1])[:2]
            return {"ok": False, "clarify": f"Did you mean {top[0][0]} or {top[1][0]}?",
                    "confidence": action["confidence"], "timing": timing}
        return {"ok": True, "action": action, "uncertainty": uncertainty, "timing": timing}


if __name__ == "__main__":
    import sys
    gen = ActionGenerator(sys.argv[1] if len(sys.argv) > 1 else "splitmind/models/splitmind_int8.onnx")
    for line in sys.stdin:
        if line.strip():
            print(json.dumps(gen.decide(line.strip()), ensure_ascii=False), flush=True)
