"""Tokenizer loading (torch-free, used on the Pi) and training.

Byte-level BPE, so no input is ever <unk>, with a pre-tokenizer regex that keeps
Devanagari combining marks (matras, nukta, virama: Unicode category M) inside the
word. The stock GPT-2 regex puts \\p{M} in the "punctuation" branch, which splits
"बढ़ो" at every vowel sign; that is the main reason English-first byte BPEs
tokenise Hindi so badly. Digits are split one per token so numbers such as
durations are composed digit by digit instead of memorised.

Always use this module's decoder: the original TerminalLM tokenizer.json shipped
without one, so decode() returned "User : Ġshow ..." instead of text.
"""
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

# [OPT] opens each answer option in a question: the model scores the option at that position.
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[OPT]"]
PAD_ID, UNK_ID, CLS_ID, SEP_ID, MASK_ID, OPT_ID = range(len(SPECIAL_TOKENS))

SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"""


def build_empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    # NFC: one canonical form for Devanagari (e.g. precomposed vs. combining nukta).
    # Leading space: the first word gets the same "Ġword" token as everywhere else.
    tok.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Prepend(" ")])
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.Sequence([decoders.ByteLevel(), decoders.Strip(" ", 1, 0)])
    return tok


def train_tokenizer(files, vocab_size: int, out_path: str) -> Tokenizer:
    tok = build_empty_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_texts(files), trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", CLS_ID), ("[SEP]", SEP_ID)],
    )
    tok.save(out_path)
    return tok


def load_tokenizer(path: str, max_len: int | None = None) -> Tokenizer:
    """With max_len set, every encoding is [CLS] ... [SEP] padded/truncated to max_len."""
    tok = Tokenizer.from_file(path)
    if max_len:
        tok.enable_truncation(max_length=max_len)
        tok.enable_padding(length=max_len, pad_id=PAD_ID, pad_token="[PAD]")
    return tok


def iter_texts(files):
    """Yields documents from .txt (one per line) or .jsonl (a "text" field) files."""
    import json
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if path.endswith(".jsonl"):
                    line = json.loads(line).get("text", "")
                if line:
                    yield line

