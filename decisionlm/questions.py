"""Typed questions: request format, model input packing, and typed answers.

Torch-free: the on-device runtime imports this with only numpy + tokenizers.

A request is one shared *state* plus named questions, as in Jev:

    engine.ask(
        state="thoda aage chalo, dheere",
        questions={
            "action": {"type": "choice", "question": "Which action is requested?",
                       "options": ["move forward", "move backward", "stop", "grip"]},
            "speed":  {"type": "score", "question": "How fast should the robot go?",
                       "levels": ["slow", "normal", "fast"]},
            "moving": {"type": "bool", "question": "Does this ask the robot to move?"},
        })

Each question is packed into its own sequence (evaluated in isolation) and all of
them run together in one batched forward pass (in parallel).
"""
import numpy as np

from decisionlm.tokenization import CLS_ID, OPT_ID, PAD_ID, SEP_ID

TYPES = ("choice", "score", "bool")
BOOL_OPTIONS = ["yes", "no"]
MAX_QUESTION_TOKENS = 48
MAX_OPTION_TOKENS = 16
MAX_OPTIONS = 32


def options_of(q: dict) -> list:
    kind = q.get("type", "choice")
    if kind not in TYPES:
        raise ValueError(f"unknown question type {kind!r}; expected one of {TYPES}")
    if kind == "bool":
        return list(BOOL_OPTIONS)
    opts = list(q["levels"] if kind == "score" else q["options"])
    if not 2 <= len(opts) <= MAX_OPTIONS:
        raise ValueError(f"a question needs 2..{MAX_OPTIONS} options, got {len(opts)}")
    return opts


def pack(tok, state: str, question: str, options: list, max_len: int):
    """[CLS] state [SEP] question [SEP] [OPT] opt ... [SEP], truncated to max_len.

    The question and options are never cut except to their per-item caps; the
    state gets whatever room is left. Returns (ids, option_positions).
    `tok` must be a tokenizer loaded without padding/truncation.
    """
    q_ids = tok.encode(question, add_special_tokens=False).ids[:MAX_QUESTION_TOKENS]
    tail = [SEP_ID] + q_ids + [SEP_ID]
    positions = []
    for opt in options:
        o_ids = tok.encode(opt, add_special_tokens=False).ids[:MAX_OPTION_TOKENS]
        positions.append(len(tail))
        tail += [OPT_ID] + o_ids
    tail.append(SEP_ID)
    room = max_len - 1 - len(tail)
    if room < 0:
        raise ValueError(f"question + {len(options)} options need {len(tail) + 1} tokens; max_len is {max_len}")
    s_ids = tok.encode(state, add_special_tokens=False).ids[:room]
    offset = 1 + len(s_ids)
    return [CLS_ID] + s_ids + tail, [offset + p for p in positions]


def collate(packed: list, max_len: int | None = None):
    """Pads a list of (ids, option_positions) into the four model input arrays."""
    T = max_len or max(len(ids) for ids, _ in packed)
    K = max(len(pos) for _, pos in packed)
    ids = np.full((len(packed), T), PAD_ID, dtype=np.int64)
    attn = np.zeros((len(packed), T), dtype=np.int64)
    opt_pos = np.zeros((len(packed), K), dtype=np.int64)
    opt_mask = np.zeros((len(packed), K), dtype=np.int64)
    for i, (seq, pos) in enumerate(packed):
        ids[i, :len(seq)] = seq
        attn[i, :len(seq)] = 1
        opt_pos[i, :len(pos)] = pos
        opt_mask[i, :len(pos)] = 1
    return ids, attn, opt_pos, opt_mask


def answer(q: dict, probs) -> dict:
    """Typed answer from the probability vector over options_of(q)."""
    kind = q.get("type", "choice")
    opts = options_of(q)
    p = [float(x) for x in probs[:len(opts)]]
    best = int(np.argmax(p))
    dist = {o: round(v, 4) for o, v in zip(opts, p)}
    if kind == "bool":
        return {"type": "bool", "answer": p[0] >= 0.5, "probability": round(p[0], 4),
                "confidence": round(max(p), 4)}
    out = {"type": kind, "answer": opts[best], "confidence": round(p[best], 4), "distribution": dist}
    if kind == "score":  # expected position on the ordered scale, 0 = first level, 1 = last
        out["expected"] = round(sum(i * v for i, v in enumerate(p)) / (len(opts) - 1), 4)
    return out


def target_distribution(row: dict, options: list) -> list:
    """Training target over `options`: one-hot from "answer", or soft from "probs"."""
    if "probs" in row:
        return [float(row["probs"].get(o, 0.0)) for o in options]
    gold = row["answer"]
    if row.get("type") == "bool":
        gold = "yes" if gold is True or gold == "yes" else "no"
    if gold not in options:
        raise ValueError(f"answer {gold!r} not among options {options}")
    return [1.0 if o == gold else 0.0 for o in options]
