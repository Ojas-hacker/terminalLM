"""Build a multi-task typed-question dataset from the sources in this repo.

    python -m decisionlm.data.build_questions --terminal TerminalLM_training_data.jsonl \
        --out decisionlm/data/questions

Sources: templated robot commands (Hindi/English/Hinglish) and the TerminalLM
request->command pairs. Each state gets one or more choice / score / bool
questions whose labels are derived from the source. States are split into
train/val *before* questions are generated, so val never shares a state with train.

heldout.jsonl holds question kinds that never appear in training (new wording,
new option names), asked about val states: a zero-shot check of whether the
model reads the question or has memorised the tasks. A general Jev-style model
needs far broader question data (see README); this is the in-repo starting set.
"""
import argparse
import json
import os
import random
import re
from collections import Counter

from decisionlm.data.robot_commands import MOVES, make_example

ACTION_NAMES = {"move_forward": "move forward", "move_backward": "move backward", "turn_left": "turn left",
                "turn_right": "turn right", "stop": "stop", "grip": "grab an object",
                "release": "release the object", "set_height": "change the arm height", "scan": "look around"}
# Held-out wording for the same actions (never seen in training).
ACTION_NAMES_ALT = {"move_forward": "drive ahead", "move_backward": "reverse", "turn_left": "rotate to the left",
                    "turn_right": "rotate to the right", "stop": "halt", "grip": "pick something up",
                    "release": "let go", "set_height": "raise or lower the arm", "scan": "survey the surroundings"}
DURATION_WORDS = re.compile(r"second|sec\b|सेकंड")
DELETE = re.compile(r"(^|[\s;|&(])(rm|rmdir|shred|unlink)\s|-delete\b")
NETWORK_TOOLS = {"curl", "wget", "ssh", "scp", "sftp", "ftp", "ping", "dig", "nslookup", "host", "telnet",
                 "nc", "traceroute", "whois", "aws", "gcloud", "az", "kubectl"}
NEG_KEEP = 0.12
SEARCH_TOOLS = {"find", "locate", "fd", "grep", "rg", "ag"}


def pick_options(gold, pool, rng, lo=3):
    """gold plus a random 2..(len(pool)-1) distractors, so option sets vary in size."""
    others = [p for p in pool if p != gold]
    k = rng.randint(lo - 1, len(others))
    return [gold] + rng.sample(others, k)


def speed_level(v):
    return "slow" if v < 0.4 else ("fast" if v > 0.8 else "normal speed")


def robot_questions(ex, rng):
    s, a, out = ex["text"], ex["action"], []
    out.append({"task": "robot_action", "type": "choice",
                "question": "Which action does this command ask the robot to do?",
                "options": pick_options(ACTION_NAMES[a], list(ACTION_NAMES.values()), rng),
                "answer": ACTION_NAMES[a]})
    out.append({"task": "robot_moving", "type": "bool",
                "question": "Does this ask the robot to drive or turn?", "answer": a in MOVES})
    if a in MOVES:
        out.append({"task": "robot_speed", "type": "score", "question": "How fast should the robot move?",
                    "levels": ["slow", "normal speed", "fast"], "answer": speed_level(ex["speed"])})
        out.append({"task": "robot_duration", "type": "bool",
                    "question": "Does the command say how long to keep going?",
                    "answer": bool(DURATION_WORDS.search(s))})
    if a == "grip":
        f = ex["grip_force"]
        out.append({"task": "robot_grip", "type": "score", "question": "How hard should the gripper squeeze?",
                    "levels": ["gently", "normally", "firmly"],
                    "answer": "gently" if f < 0.4 else ("firmly" if f > 0.8 else "normally")})
    for q in out:
        q["state"], q["lang"] = s, ex["lang"]
    return out


def robot_heldout(ex, rng):
    s, a = ex["text"], ex["action"]
    alt = ACTION_NAMES_ALT[a]
    out = [{"task": "zs_robot_action_reworded", "type": "choice", "question": "What should the robot do?",
            "options": pick_options(alt, list(ACTION_NAMES_ALT.values()), rng), "answer": alt}]
    if a == "stop" or rng.random() < NEG_KEEP:
        out.append({"task": "zs_robot_stop", "type": "bool", "question": "Is this an instruction to halt?",
                    "answer": a == "stop"})
    for q in out:
        q["state"], q["lang"] = s, ex["lang"]
    return out


def tool_of(cmd):
    words = cmd.replace("`", " ").split()
    words = [w for w in words if w not in ("sudo", "time", "nohup")]
    return words[0] if words else ""


def terminal_questions(req, cmd, tools, rng):
    out, t = [], tool_of(cmd)
    if t in tools:
        out.append({"task": "term_tool", "type": "choice", "question": "Which program would carry this out?",
                    "options": pick_options(t, tools, rng, lo=4)[:8], "answer": t})
    deletes, network = bool(DELETE.search(cmd)), t in NETWORK_TOOLS
    # Positives are rare (~4%): keep every one, and ~1 in 8 negatives, so "always no" can't win.
    if deletes or rng.random() < NEG_KEEP:
        out.append({"task": "term_deletes", "type": "bool", "question": "Would doing this delete files or folders?",
                    "answer": deletes})
    if network or rng.random() < NEG_KEEP:
        out.append({"task": "term_network", "type": "bool", "question": "Does this need network access?",
                    "answer": network})
    for q in out:
        q["state"], q["lang"] = req, "en"
    return out


def terminal_heldout(req, cmd):
    return [{"task": "zs_term_search", "type": "bool", "question": "Is the user trying to search for something?",
             "answer": tool_of(cmd) in SEARCH_TOOLS, "state": req, "lang": "en"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terminal", default="TerminalLM_training_data.jsonl")
    ap.add_argument("--robot-n", type=int, default=6000)
    ap.add_argument("--terminal-n", type=int, default=15000)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="decisionlm/data/questions")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # States: unique robot commands (40/30/30 hi/en/hinglish) and unique terminal requests.
    robot, seen = [], set()
    for lang, share in (("hi", 0.4), ("en", 0.3), ("hing", 0.3)):
        want = int(share * args.robot_n)
        for _ in range(want * 50):
            if sum(e["lang"] == lang for e in robot) >= want:
                break
            ex = make_example(lang, rng)
            if ex["text"] not in seen:
                seen.add(ex["text"])
                robot.append(ex)
    pairs, seen = [], set()
    for line in open(args.terminal, encoding="utf-8"):
        req, cmd = json.loads(line)["text"][len("User: "):].split("\n\nTerminalLM: ", 1)
        if req.lower() not in seen:
            seen.add(req.lower())
            pairs.append((req, cmd))
    rng.shuffle(pairs)
    pairs = pairs[:args.terminal_n]
    counts = Counter(tool_of(c) for _, c in pairs)
    tools = [t for t, _ in counts.most_common(40)]

    rng.shuffle(robot)
    nr, nt = int(args.val_frac * len(robot)), int(args.val_frac * len(pairs))
    split = {"train": [], "val": [], "heldout": []}
    for i, ex in enumerate(robot):
        dest = "val" if i < nr else "train"
        split[dest] += robot_questions(ex, rng)
        if dest == "val":
            split["heldout"] += robot_heldout(ex, rng)
    for i, (req, cmd) in enumerate(pairs):
        dest = "val" if i < nt else "train"
        split[dest] += terminal_questions(req, cmd, tools, rng)
        if dest == "val":
            split["heldout"] += terminal_heldout(req, cmd)

    os.makedirs(args.out, exist_ok=True)
    for name, rows in split.items():
        rng.shuffle(rows)
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tasks = Counter(r["task"] for r in rows)
        bools = {r["task"] for r in rows if r["type"] == "bool"}
        yes = Counter(r["task"] for r in rows if r["type"] == "bool" and r["answer"] is True)
        print(f"{name}: {len(rows)} questions | " + ", ".join(
            f"{t} {n}" + (f" ({yes[t] / n:.0%} yes)" if t in bools else "") for t, n in sorted(tasks.items())))


if __name__ == "__main__":
    main()
