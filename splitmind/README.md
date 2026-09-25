# SplitMind micro decision model

A language model under 50M parameters, built from scratch in two stages:
**pretrain** a small bidirectional encoder on raw Hindi/English/Hinglish text,
then **fine-tune** it into a *decision model*. Like Jev (TypeSafe AI's "System 1"
model), it does not generate text token by token: one forward pass returns
typed values (the action, speed, duration, and so on) with calibrated
confidence, which is what a robot control loop needs.

```
text ─► tokenizer (byte BPE, Devanagari-aware) ─► encoder (RoPE · RMSNorm · SwiGLU)
                                                        │ masked mean pool + BatchNorm
                    ┌───────────────────────────────────┼─────────────────────────┐
             action softmax (9)           numbers: value + uncertainty    temperature-calibrated
                    └──────────────► {"action": "move_forward", "speed": 0.7, "confidence": 0.93}
```

## Model sizes

| preset | d_model | layers | heads | FFN | params | FP32 ONNX |
|---|---|---|---|---|---|---|
| nano  | 256 | 4 | 4 | 704  | 7.5M | 22 MB |
| micro | 512 | 8 | 8 | 1408 | 34.4M | 138 MB |
| max   | 576 | 9 | 9 | 1536 | 45.6M | 183 MB |

(Params assume a 16k vocabulary; nano's 22 MB is with the 8k test tokenizer. INT8 is about ¼ of FP32.)
`MAX_PARAMS = 50M` is enforced in code: a model over the limit refuses to build.

## Pipeline

Run from the repo root. Training runs on any machine with PyTorch (GPU strongly
recommended for stage 1). Only the exported `.onnx` goes to the Pi.

```bash
pip install -r splitmind/requirements.txt

# 0. corpus: any mix of .txt (one document per line) or .jsonl ({"text": ...}) files
# 1. tokenizer (train it on the same mix you pretrain on)
python -m splitmind.train.tokenizer_setup --files corpus/* --vocab-size 16384 --out splitmind/models/tokenizer.json
# 2. tokenise the corpus once
python -m splitmind.train.prepare_pretrain --files corpus/* --out splitmind/data/pretrain
# 3. pretrain (re-run the same command to resume after a crash)
python -m splitmind.train.pretrain --preset micro --steps 100000 --batch 256
# 4. labelled data: bootstrap templates now, add real spoken commands as you collect them
python -m splitmind.data.make_synthetic --n 6000 --out splitmind/data
# 5. fine-tune + calibrate confidence
python -m splitmind.train.finetune --pretrained splitmind/train/checkpoints/pretrain/encoder_final.pt
# 6. export + verify, 7. INT8 with quality gate, 8. check on the Pi 4
python -m splitmind.export.export_onnx
python -m splitmind.export.quantize
python -m splitmind.export.verify_runtime     # on the Pi: pip install -r splitmind/requirements-pi.txt
```

## Pretraining data

The size of the pretraining corpus decides how capable the model is. A rough
guide is ~20 tokens per parameter: **~0.7B tokens for micro, ~1B for max**.
Aim for about the same Hindi / English / Hinglish balance as the commands.
Sources that fit: Hindi and English Wikipedia dumps, AI4Bharat IndicCorp
(Hindi), Samanantar (Hindi–English pairs), romanised-Hindi / Hinglish
chat and social text, plus instruction-like text (how-tos, recipes, manuals).
Check each source's license before use.

## Design decisions (and the bugs they fix)

- **Tokenizer keeps Devanagari words whole.** The GPT-2 pre-tokenizer regex
  treats vowel signs (Unicode category M) as punctuation, so Hindi words are
  split at every matra. Here `आगे बढ़ो` is 2 tokens; the original TerminalLM
  tokenizer used 22. The original also had no decoder (`decode()` gave back
  `"User : Ġshow ..."`); this one round-trips exactly.
- **Short padded rows in pretraining** (`--short-frac 0.3`), because commands
  are 3–10 tokens, not 128-token windows.
- **BatchNorm on the pooled vector.** MLM encoders give every sentence a
  large shared direction (unrelated commands had cosine ≈ 0.99). Without this,
  fine-tuning a pretrained encoder reached 67% accuracy; with it, 97.5% (same
  data, same steps). In the exported model it becomes a fixed affine op.
- **Gaussian NLL numeric heads**: each number comes with its own uncertainty
  (`uncertainty` in the runtime output).
- **Temperature scaling** after fine-tuning, so `confidence < 0.4 → clarify`
  (CLAUDE.md) is based on calibrated probabilities.
- **The INT8 gate normalises numbers by their range** before the cosine check,
  and checks each language separately. Otherwise `duration_ms` dominates and
  the gate always passes.

## Verified in the dev container (x86 CPU, nano preset, short runs)

All eight steps ran end to end. Pretraining ran 400 steps on 3.1M tokens
(TerminalLM data + synthetic commands); masked-token accuracy reached 44%.
Fine-tuning (4 epochs, synthetic data): 97.5% action accuracy, calibration
error 0.055 → 0.011. INT8 5.6 MB, 99.7% decision agreement with FP32. Inference
took 4 ms per command **on x86**. These numbers only show the pipeline works:
the validation set is templated and easy, and Pi 4 latency must be measured on
the Pi with `verify_runtime`.

## Not done yet

- A real pretraining corpus and a real pretraining run (needs a GPU and the data above).
- Real labelled commands. Templates alone teach the templates (e.g. the smoke-test
  model maps "Stop!" to `release`: it never saw capitals and `!`).
- `inference/ipc_sender.py` (JSON → UART/socket to the Pi Zero 2W) and the
  audio/camera inputs.
