"""On-device decision engine: state + typed questions -> typed, calibrated answers.

Needs only numpy, onnxruntime and tokenizers (no PyTorch). The model directory
must hold the .onnx file plus tokenizer.json and model_info.json (export_onnx.py
writes all three).

    engine = DecisionEngine("decisionlm/models/decisionlm_int8.onnx")
    engine.ask("3 सेकंड तक धीरे पीछे जाओ", {
        "action": {"type": "choice", "question": "Which action does this command ask the robot to do?",
                   "options": ["move forward", "move backward", "stop"]},
        "moving": {"type": "bool", "question": "Does this ask the robot to drive or turn?"},
    })
    -> {"action": {"type": "choice", "answer": "move backward", "confidence": 0.97, "distribution": {...}},
        "moving": {"type": "bool", "answer": true, "probability": 0.99, "confidence": 0.99},
        "_timing_ms": {...}}
"""
import json
import os
import sys
import time

import onnxruntime as ort

from decisionlm.questions import answer, collate, options_of, pack
from decisionlm.tokenization import load_tokenizer

INPUTS = ["input_ids", "attention_mask", "option_positions", "option_mask"]


class DecisionEngine:
    def __init__(self, model_path: str = "decisionlm/models/decisionlm_int8.onnx", threads: int = 4):
        model_dir = os.path.dirname(os.path.abspath(model_path))
        self.max_len = json.load(open(os.path.join(model_dir, "model_info.json")))["max_len"]
        self.tok = load_tokenizer(os.path.join(model_dir, "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = threads
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def ask(self, state: str, questions: dict) -> dict:
        """Every question is its own sequence (isolated); all run in one batch (parallel)."""
        t0 = time.perf_counter()
        names = list(questions)
        packed = [pack(self.tok, state, questions[n]["question"], options_of(questions[n]), self.max_len)
                  for n in names]
        arrays = collate(packed)
        t1 = time.perf_counter()
        probs = self.session.run(None, dict(zip(INPUTS, arrays)))[0]
        t2 = time.perf_counter()
        out = {n: answer(questions[n], p) for n, p in zip(names, probs)}
        out["_timing_ms"] = {"tokenize": round((t1 - t0) * 1e3, 2), "inference": round((t2 - t1) * 1e3, 2)}
        return out


if __name__ == "__main__":
    # stdin: one JSON request per line: {"state": "...", "questions": {...}}
    engine = DecisionEngine(sys.argv[1] if len(sys.argv) > 1 else "decisionlm/models/decisionlm_int8.onnx")
    for line in sys.stdin:
        if line.strip():
            req = json.loads(line)
            print(json.dumps(engine.ask(req["state"], req["questions"]), ensure_ascii=False), flush=True)
