"""Final smoke test + latency benchmark of the deployable model (run this on the device).

    python -m decisionlm.export.verify_runtime --model decisionlm/models/decisionlm_int8.onnx

Latency budget from CLAUDE.md section 8: < 300 ms target, < 500 ms hard limit,
here per request (all questions of a request share one batched run).
"""
import argparse
import json
import os

import numpy as np

from decisionlm.inference.engine import DecisionEngine

ROBOT_QUESTIONS = {
    "action": {"type": "choice", "question": "Which action does this command ask the robot to do?",
               "options": ["move forward", "move backward", "turn left", "turn right", "stop",
                           "grab an object", "release the object", "change the arm height", "look around"]},
    "moving": {"type": "bool", "question": "Does this ask the robot to drive or turn?"},
    "speed": {"type": "score", "question": "How fast should the robot move?", "levels": ["slow", "normal speed", "fast"]},
}
TERMINAL_QUESTIONS = {
    "tool": {"type": "choice", "question": "Which program would carry this out?",
             "options": ["find", "tar", "grep", "ssh", "df", "chmod"]},
    "deletes": {"type": "bool", "question": "Would doing this delete files or folders?"},
}
SAMPLES = [("आगे बढ़ो", ROBOT_QUESTIONS), ("3 सेकंड तक धीरे पीछे जाओ", ROBOT_QUESTIONS),
           ("thoda left mudo, jaldi", ROBOT_QUESTIONS), ("isko zor se pakdo", ROBOT_QUESTIONS),
           ("remove every .log file under /var/tmp", TERMINAL_QUESTIONS),
           ("compress the photos folder into an archive", TERMINAL_QUESTIONS)]


def brief(result):
    return {k: (v["answer"], v["confidence"]) for k, v in result.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="decisionlm/models/decisionlm_int8.onnx")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    engine = DecisionEngine(args.model, threads=args.threads)
    for state, qs in SAMPLES:
        print(f"{state!r:45s} -> {json.dumps(brief(engine.ask(state, qs)), ensure_ascii=False)}")

    engine.ask(*SAMPLES[0])  # warm-up
    tok_ms, inf_ms = [], []
    for i in range(args.runs):
        t = engine.ask(*SAMPLES[i % len(SAMPLES)])["_timing_ms"]
        tok_ms.append(t["tokenize"])
        inf_ms.append(t["inference"])
    p50, p95 = np.percentile(inf_ms, [50, 95])
    print(f"model {os.path.getsize(args.model) / 1e6:.1f} MB | tokenize p50 {np.median(tok_ms):.2f} ms | "
          f"inference per request (2-3 questions) p50 {p50:.1f} ms, p95 {p95:.1f} ms")
    verdict = "PASS" if p95 < 300 else ("WITHIN HARD LIMIT" if p95 < 500 else "FAIL")
    print(f"latency vs 300 ms target / 500 ms hard limit: {verdict} (measured on this machine)")


if __name__ == "__main__":
    main()
