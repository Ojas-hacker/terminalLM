"""Bootstrap fine-tuning data: templated robot commands in Hindi / English / Hinglish.

    python -m splitmind.data.make_synthetic --n 6000 --out splitmind/data

Writes train.jsonl / val.jsonl / calibration.jsonl in the CLAUDE.md sample format
({"text": ..., "action": ..., "speed": ...}) with the 40/30/30 Hindi/English/Hinglish
mix. Templates only get the pipeline working: mix in real spoken commands before
trusting the model, since a model trained only on templates learns the templates.
"""
import argparse
import json
import os
import random

# action -> {lang: phrases}. Hindi follows SOV order, so modifiers go before the verb.
PHRASES = {
    "move_forward": {
        "en": ["move forward", "go forward", "go ahead", "drive forward", "move ahead", "go straight"],
        "hi": ["आगे बढ़ो", "आगे चलो", "आगे जाओ", "सीधे चलो"],
        "hing": ["aage badho", "aage chalo", "aage jao", "forward jao", "seedha chalo", "aage move karo"],
    },
    "move_backward": {
        "en": ["move back", "go backward", "reverse", "back up", "move backwards"],
        "hi": ["पीछे जाओ", "पीछे हटो", "पीछे चलो"],
        "hing": ["peeche jao", "peeche hato", "back jao", "reverse karo", "peeche chalo"],
    },
    "turn_left": {
        "en": ["turn left", "go left", "rotate left", "take a left"],
        "hi": ["बाएँ मुड़ो", "बाईं ओर मुड़ो", "बाएं घूमो"],
        "hing": ["left mudo", "baayen mudo", "left turn karo", "left ghoomo", "left le lo"],
    },
    "turn_right": {
        "en": ["turn right", "go right", "rotate right", "take a right"],
        "hi": ["दाएँ मुड़ो", "दाईं ओर मुड़ो", "दाएं घूमो"],
        "hing": ["right mudo", "daayen mudo", "right turn karo", "right ghoomo", "right le lo"],
    },
    "stop": {
        "en": ["stop", "halt", "stop moving", "freeze", "stop right now"],
        "hi": ["रुको", "रुक जाओ", "ठहरो", "बंद करो"],
        "hing": ["ruko", "ruk jao", "stop karo", "bas karo", "ruk ja"],
    },
    "grip": {
        "en": ["grab it", "grip the object", "pick it up", "hold it", "close the gripper"],
        "hi": ["पकड़ो", "इसे पकड़ो", "उठाओ", "इसे उठा लो"],
        "hing": ["pakdo", "isko pakdo", "grip karo", "utha lo", "pakad lo"],
    },
    "release": {
        "en": ["release", "let go", "drop it", "open the gripper", "put it down"],
        "hi": ["छोड़ो", "छोड़ दो", "इसे छोड़ दो", "नीचे रख दो"],
        "hing": ["chodo", "chhod do", "release karo", "gira do", "neeche rakh do"],
    },
    "set_height": {  # direction words are added by the height modifier
        "en": ["the arm", "the lift", "yourself"],
        "hi": ["हाथ", "ऊँचाई"],
        "hing": ["haath", "height", "arm"],
    },
    "scan": {
        "en": ["scan the area", "look around", "what do you see", "scan ahead", "check your surroundings"],
        "hi": ["देखो", "चारों ओर देखो", "स्कैन करो", "आसपास देखो"],
        "hing": ["dekho", "aas paas dekho", "scan karo", "check karo aage kya hai", "idhar udhar dekho"],
    },
}

SPEED = {  # (en, hi, hing) words, value range
    "slow": (["slowly", "slow", "carefully"], ["धीरे", "धीरे धीरे", "आराम से"], ["dheere", "dheere dheere", "aaram se", "slow"], (0.2, 0.35)),
    "fast": (["quickly", "fast", "at full speed"], ["तेज़", "जल्दी", "तेज़ी से"], ["tez", "jaldi", "fast", "speed se"], (0.85, 1.0)),
}
FORCE = {
    "soft": (["gently", "softly"], ["धीरे से", "हल्के से"], ["dheere se", "halke se", "aaram se"], (0.2, 0.35)),
    "hard": (["firmly", "tightly"], ["ज़ोर से", "कसकर"], ["zor se", "kaske", "tight"], (0.85, 1.0)),
}
HEIGHT = {
    "up": (["raise", "lift", "move up"], ["ऊपर करो", "ऊपर उठाओ"], ["upar karo", "upar uthao", "badhao"], (0.8, 1.0)),
    "down": (["lower", "bring down", "move down"], ["नीचे करो", "नीचे लाओ"], ["neeche karo", "neeche lao", "kam karo"], (0.0, 0.2)),
    "half": (["set to half height", "bring to the middle"], ["आधा करो", "बीच में लाओ"], ["aadha karo", "beech mein lao"], (0.45, 0.55)),
}
NUM_WORDS = {1: ("one", "एक", "ek"), 2: ("two", "दो", "do"), 3: ("three", "तीन", "teen"),
             4: ("four", "चार", "chaar"), 5: ("five", "पाँच", "paanch"), 6: ("six", "छह", "chhe"),
             8: ("eight", "आठ", "aath"), 10: ("ten", "दस", "das")}
PREFIX = {"en": ["", "", "please ", "robot, ", "hey robot "], "hi": ["", "", "कृपया ", "रोबोट, ", "ज़रा ", "अब ", "रोबोट अब "],
          "hing": ["", "", "please ", "zara ", "robot "]}
LANG_IDX = {"en": 0, "hi": 1, "hing": 2}
DEFAULT_SPEED, DEFAULT_DURATION_MS, DEFAULT_FORCE = 0.6, 1000, 0.6
MOVES = {"move_forward", "move_backward", "turn_left", "turn_right"}


def duration_phrase(lang, rng):
    secs = rng.choice(list(NUM_WORDS))
    word = NUM_WORDS[secs][LANG_IDX[lang]] if rng.random() < 0.5 else str(secs)
    if lang == "en":
        text = f"for {word} second{'s' if secs > 1 else ''}"
    elif lang == "hi":
        text = rng.choice([f"{word} सेकंड तक", f"{word} सेकंड के लिए", f"{word} सेकंड"])
    else:
        text = rng.choice([f"{word} second ke liye", f"{word} sec tak", f"{word} second"])
    return text, secs * 1000


def modifier(table, lang, rng):
    key = rng.choice(list(table))
    words = table[key][LANG_IDX[lang]]
    lo, hi = table[key][3]
    return rng.choice(words), round(rng.uniform(lo, hi), 2)


def typo(text, rng):
    """Drop, double or swap one Latin character (Devanagari is left intact)."""
    idx = [i for i, c in enumerate(text) if c.isascii() and c.isalpha()]
    if len(idx) < 4:
        return text
    i = rng.choice(idx[1:-1])
    op = rng.choice(["drop", "double", "swap"])
    if op == "drop":
        return text[:i] + text[i + 1:]
    if op == "double":
        return text[:i] + text[i] + text[i:]
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def make_example(lang, rng):
    action = rng.choice(list(PHRASES))
    verb = rng.choice(PHRASES[action][lang])
    parts_pre, parts_post = [], []  # hi: modifiers before the verb; en: after; hing: either
    ex = {"action": action}

    def place(phrase):
        before = lang == "hi" or (lang == "hing" and rng.random() < 0.5)
        (parts_pre if before else parts_post).append(phrase)

    if action in MOVES:
        ex["speed"], ex["duration_ms"] = DEFAULT_SPEED, DEFAULT_DURATION_MS
        if rng.random() < 0.6:
            word, ex["speed"] = modifier(SPEED, lang, rng)
            place(word)
        if rng.random() < 0.5:
            word, ex["duration_ms"] = duration_phrase(lang, rng)
            place(word)
    elif action == "grip":
        ex["grip_force"] = DEFAULT_FORCE
        if rng.random() < 0.6:
            word, ex["grip_force"] = modifier(FORCE, lang, rng)
            place(word)
    elif action == "set_height":
        word, ex["height"] = modifier(HEIGHT, lang, rng)
        # en: "raise the arm"; hi/hing: "हाथ ऊपर करो" / "arm upar karo"
        verb = f"{word} {verb}" if lang == "en" else f"{verb} {word}"

    text = " ".join(parts_pre + [verb] + parts_post)
    text = rng.choice(PREFIX[lang]) + text
    if lang != "hi" and rng.random() < 0.15:
        text = typo(text, rng)
    if rng.random() < 0.3:
        text = text.capitalize() if lang == "en" else text
    ex["text"] = text
    ex["lang"] = lang
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="splitmind/data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    quota = {"hi": int(0.4 * args.n), "en": int(0.3 * args.n)}  # CLAUDE.md section 7 mix
    quota["hing"] = args.n - sum(quota.values())
    seen, rows = set(), []
    for lang, want in quota.items():
        got = 0
        for _ in range(want * 50):
            if got == want:
                break
            ex = make_example(lang, rng)
            if ex["text"] not in seen:  # no duplicates, so val never repeats a train row
                seen.add(ex["text"])
                rows.append(ex)
                got += 1
        if got < want:
            print(f"WARNING: only {got}/{want} unique {lang} commands; add more {lang} templates")
    rng.shuffle(rows)

    n_val, n_cal = int(0.1 * len(rows)), min(500, int(0.1 * len(rows)))
    splits = {"val": rows[:n_val], "calibration": rows[n_val:n_val + n_cal], "train": rows[n_val + n_cal:]}
    os.makedirs(args.out, exist_ok=True)
    for name, data in splits.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    mix = {l: sum(r["lang"] == l for r in rows) / len(rows) for l in LANG_IDX}
    print({k: len(v) for k, v in splits.items()}, "mix:", {k: round(v, 2) for k, v in mix.items()})


if __name__ == "__main__":
    main()
