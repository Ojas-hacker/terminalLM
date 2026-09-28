# DecisionLM: a micro "System 1" decision model

A language model under 50M parameters, built from scratch, that works like
TypeSafe's Jev: it never writes text. You send a **state** (any text) and a set
of **named, typed questions**; it returns a calibrated probability for every
option of every question in one batched forward pass.

```python
engine = DecisionEngine("decisionlm/models/decisionlm_int8.onnx")
engine.ask("3 सेकंड तक धीरे पीछे जाओ", {
    "action": {"type": "choice", "question": "Which action does this command ask the robot to do?",
               "options": ["move forward", "move backward", "stop"]},
    "speed":  {"type": "score",  "question": "How fast should the robot move?",
               "levels": ["slow", "normal speed", "fast"]},
    "moving": {"type": "bool",   "question": "Does this ask the robot to drive or turn?"},
})
# {"action": {"type": "choice", "answer": "move backward", "confidence": 0.97, "distribution": {...}},
#  "speed":  {"type": "score",  "answer": "slow", "expected": 0.12, ...},
#  "moving": {"type": "bool",   "answer": true, "probability": 0.99, ...}}
```

| Jev (public description) | This model |
|---|---|
| Decision model, returns typed values, no text generation | Same: probabilities over options, no decoder |
| Request = state + dictionary of named typed questions | Same (`engine.ask(state, questions)`) |
| Question types: choice, score over levels, yes/no | `choice`, `score` (+ expected value), `bool` |
| Each question evaluated in isolation, all in parallel | One sequence per question, all in one batch |
| Calibrated probabilities (trained with "RLCD") | Log loss (a proper scoring rule) + temperature scaling. RLCD itself is unpublished |
| Proprietary architecture | Open: the encoder below |

## Architecture

```
[CLS] state [SEP] question [SEP] [OPT] option 1 [OPT] option 2 ... [SEP]
                         │
      bidirectional encoder (RoPE · RMSNorm · SwiGLU · pre-norm, no biases)
                         │
        hidden state at every [OPT] ─► MLP ─► one score per option
                         │
          softmax over the options ÷ temperature ─► calibrated probabilities
```

Options are ordinary text, so a new question or a new option set needs no new
weights; how well that works on unseen questions depends on how varied the
training questions were (see below). Options are shuffled every epoch so the
model cannot learn "the answer is usually first".

| preset | d_model | layers | heads | FFN | params |
|---|---|---|---|---|---|
| nano  | 256 | 4 | 4 | 704  | 7.5M |
| micro | 512 | 8 | 8 | 1408 | 34.4M |
| max   | 576 | 9 | 9 | 1536 | 45.6M |

(16k vocabulary. `MAX_PARAMS = 50M` is enforced in code.) Sequences are 128
tokens: state + question + options must fit, and the state is truncated first.

## Pipeline

Run from the repo root. Training runs anywhere PyTorch runs (use a GPU for
stage 1); the device only needs `requirements-pi.txt` and the exported files.

```bash
pip install -r decisionlm/requirements.txt

# 1. tokenizer, trained on your pretraining corpus (.txt lines or .jsonl {"text": ...})
python -m decisionlm.train.tokenizer_setup --files corpus/* --vocab-size 16384 --out decisionlm/models/tokenizer.json
# 2-3. stage 1: masked-language pretraining (re-run the same command to resume)
python -m decisionlm.train.prepare_pretrain --files corpus/* --out decisionlm/data/pretrain
python -m decisionlm.train.pretrain --preset micro --steps 100000 --batch 256
# 4. question data (builder for the in-repo sources; add your own rows in the same format)
python -m decisionlm.data.build_questions --terminal TerminalLM_training_data.jsonl
# 5. stage 2: train on typed questions + calibrate
python -m decisionlm.train.train_decisions --pretrained decisionlm/train/checkpoints/pretrain/encoder_final.pt \
    --heldout decisionlm/data/questions/heldout.jsonl
# 6-8. export + verify, INT8 with quality gate, benchmark on the device
python -m decisionlm.export.export_onnx
python -m decisionlm.export.quantize
python -m decisionlm.export.verify_runtime
```

Question rows (`.jsonl`):

```json
{"state": "...", "question": "...", "type": "choice", "options": ["a", "b", "c"], "answer": "b", "task": "my_task"}
{"state": "...", "question": "...", "type": "score", "levels": ["low", "mid", "high"], "answer": "high"}
{"state": "...", "question": "...", "type": "bool", "answer": true}
{"state": "...", "question": "...", "type": "choice", "options": ["a", "b"], "probs": {"a": 0.7, "b": 0.3}}
```

Use `probs` when the honest answer is uncertain: training on it teaches the
model to say 70/30 instead of forcing a guess.

## What makes it general: data

Two stages, two kinds of data:

1. **Pretraining text**: ~20 tokens per parameter, so ~0.7B tokens for micro
   and ~1B for max. Use the languages you need (e.g. Hindi/English Wikipedia,
   AI4Bharat IndicCorp, Hinglish chat text). Check each source's license.
2. **Question data**: this decides how well unseen questions work. The
   in-repo builder only covers robot commands and shell requests (8 tasks). A
   general model needs hundreds of question types. Public classification, NLI
   (entailment → bool), sentiment/topic (→ choice), rating (→ score) and
   multiple-choice QA datasets all convert directly into this format.

`build_questions.py` also writes `heldout.jsonl`: questions whose wording or
options never appear in training. Its accuracy is the honest measure of
generality; the in-distribution validation accuracy is not.

## Design decisions (and the bugs they fix)

- **Tokenizer keeps Devanagari words whole** (`आगे बढ़ो` = 2 tokens; the original
  TerminalLM tokenizer used 22) and has a working decoder (the original's
  `decode()` gave `"User : Ġshow ..."`).
- **Short padded rows in pretraining** (`--short-frac 0.3`): questions are short, padded inputs.
- **Scoring at `[OPT]` positions, compared by softmax.** MLM encoders give every
  vector a large shared direction; a fixed-head classifier needed BatchNorm to
  cope, but here the shared part adds the same score to every option and cancels.
- **Rare-positive yes/no questions are rebalanced** (about 1 in 8 negatives kept),
  so "always no" cannot score 96%.
- **INT8 gate** checks cosine similarity and answer agreement per language and per task.

## Verified in the dev container (x86 CPU, nano preset, short runs)

Pretraining: 600 steps on 3.1M tokens (TerminalLM data + robot commands), masked-token
accuracy 50%. Stage 2: 3 epochs on 18.7k questions (8 tasks).

| | pretrained encoder | random init |
|---|---|---|
| validation accuracy (seen question types) | **91.1%** | 72.9% |
| held-out accuracy (unseen questions) | 54.8% | 53.4% |

- Held-out results are about at chance-or-majority baselines (reworded action choice 28% vs 19%
  chance; "halt?" 34% vs 72% always-no; "searching?" 70% vs 73% always-no). With only
  8 training tasks the model has not learned to read new questions, and it is
  overconfident on them (calibration error 0.31). Broad question data is the next step.
- Validation calibration error 0.018 after temperature scaling.
- ONNX parity max diff 6e-7; INT8 5.6 MB, 99.2% same answers as FP32; ~6 ms per
  request **on x86**: measure on the target device with `verify_runtime`.
