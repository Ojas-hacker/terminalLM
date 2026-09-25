"""Final smoke test + latency benchmark of the deployable model (run this on the Pi 4).

    python -m splitmind.export.verify_runtime --model splitmind/models/splitmind_int8.onnx

Checks against the CLAUDE.md section 8 budgets: tokenization < 20 ms,
inference < 300 ms target (500 ms hard limit).
"""
import argparse
import json
import os

import numpy as np

from splitmind.inference.action_generator import ActionGenerator

SAMPLES = ["आगे बढ़ो", "3 सेकंड तक धीरे पीछे जाओ", "thoda left mudo", "Stop!", "isko zor se pakdo",
           "raise the arm", "look around", "haath neeche karo", "turn right quickly for two seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="splitmind/models/splitmind_int8.onnx")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    gen = ActionGenerator(args.model, threads=args.threads)
    for text in SAMPLES:
        result = gen.decide(text)
        print(f"{text!r:45s} -> {json.dumps(result.get('action', result), ensure_ascii=False)}")

    gen.decide(SAMPLES[0])  # warm-up
    tok_ms, inf_ms = [], []
    for i in range(args.runs):
        t = gen.decide(SAMPLES[i % len(SAMPLES)])["timing"]
        tok_ms.append(t["tokenize_ms"])
        inf_ms.append(t["inference_ms"])
    p50, p95 = np.percentile(inf_ms, [50, 95])
    print(f"model {os.path.getsize(args.model) / 1e6:.1f} MB | tokenize p50 {np.median(tok_ms):.2f} ms | "
          f"inference p50 {p50:.1f} ms, p95 {p95:.1f} ms")
    verdict = "PASS" if p95 < 300 else ("WITHIN HARD LIMIT" if p95 < 500 else "FAIL")
    print(f"latency vs 300 ms target / 500 ms hard limit: {verdict}")


if __name__ == "__main__":
    main()
