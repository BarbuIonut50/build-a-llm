"""Complete a sentence beginning taken from the corpus, 100 times.

Picks a short sentence that appears exactly in fineweb_corpus.txt, preferring
common openings such as "The" or "It", and uses its first few words as the
beginning. Every token of that beginning must be in the trained model's saved
vocabulary; if one is missing, the next sentence is tried. The model then
writes 100 completions, saved together with the chosen sentence and the
beginning in outputs/corpus_completions.txt.

Run:  python corpus_completions.py
"""
import argparse
import re
import sys
from pathlib import Path

import tiktoken
import torch

from train_tiny_transformer import MAX_NEW_TOKENS, TEMPERATURE, TOP_K, TinyGPT, stream_generate
from validate_tokens import DEFAULT_CORPUS, decode_text, use_utf8_console

HERE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = HERE / "outputs" / "tiny_transformer_checkpoint.pt"
DEFAULT_OUT = HERE / "outputs" / "corpus_completions.txt"

# Common English sentence openings, most preferred first
COMMON_OPENINGS = ["The", "It", "This", "In", "A", "If", "We", "They", "He", "She", "There", "I"]
MIN_WORDS, MAX_WORDS = 6, 20  # what counts as a short sentence
# A sentence ends with . ! or ? followed by a space and a capital letter
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def write(text):
    """Print a piece of text at once (used to stream tokens)."""
    sys.stdout.write(text)
    sys.stdout.flush()


def load_model(path):
    """Rebuild the model from the checkpoint, with its weights and vocabulary."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["model_config"]
    model = TinyGPT(cfg["vocab_size"], cfg["block_size"], cfg["d_model"], cfg["n_layer"], cfg["n_head"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def candidate_sentences(corpus, min_words):
    """Short, clean sentences that appear exactly in the corpus, best first:
    common openings ("The", "It", ...) before others, then shorter before longer."""
    low = max(MIN_WORDS, min_words)
    found = {}
    for piece in SENTENCE_BREAK.split(corpus):
        sentence = piece.strip()
        n_words = len(sentence.split())
        if not (low <= n_words <= MAX_WORDS):
            continue
        if not ("A" <= sentence[0] <= "Z") or sentence[-1] not in ".!?":
            continue  # must start with a capital letter and end like a sentence
        if any(mark in sentence for mark in ("|", "*", "...", "http", "www.")):
            continue  # skip table cells, teasers cut off with "..." and links
        pos = corpus.find(sentence)
        if pos >= 0 and sentence not in found:
            found[sentence] = pos

    def rank(sentence):
        first = sentence.split()[0]
        opening = COMMON_OPENINGS.index(first) if first in COMMON_OPENINGS else len(COMMON_OPENINGS)
        return (opening, len(sentence.split()), found[sentence])

    return [(s, found[s]) for s in sorted(found, key=rank)]


def first_words(sentence, n):
    """The first n words, exactly as they are written in the sentence."""
    ends = [m.end() for m in re.finditer(r"\S+", sentence)]
    return sentence[:ends[n - 1]]


def main():
    parser = argparse.ArgumentParser(description="Complete a sentence beginning taken from the corpus.")
    parser.add_argument("--words", type=int, default=3,
                        help="number of words of the sentence used as the beginning (default: 3)")
    parser.add_argument("--n", type=int, default=100, help="number of completions (default: 100)")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="corpus text file")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="trained model")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="results file")
    args = parser.parse_args()
    use_utf8_console()
    if args.words < 1 or args.n < 1:
        raise SystemExit("--words and --n must be at least 1")

    checkpoint_path, corpus_path, out_path = Path(args.checkpoint), Path(args.corpus), Path(args.out)
    for path in (checkpoint_path, corpus_path):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    model, ckpt = load_model(checkpoint_path)
    enc = tiktoken.get_encoding(ckpt["tokenizer"])
    compact_to_o200k = ckpt["compact_to_o200k"]                 # internal ID -> o200k_base ID
    o200k_to_compact = {t: i for i, t in enumerate(compact_to_o200k)}
    seed = ckpt["seed"]
    corpus = decode_text(corpus_path.read_bytes())

    # 1. Choose the sentence: the first candidate whose beginning the model can read
    chosen, rejected = None, []
    for sentence, pos in candidate_sentences(corpus, args.words + 3):
        beginning = first_words(sentence, args.words)
        # Inside the corpus the sentence follows a space, so the beginning is fed with it
        fed = (" " if pos > 0 and corpus[pos - 1] == " " else "") + beginning
        ids = enc.encode_ordinary(fed)
        missing = [t for t in ids if t not in o200k_to_compact]
        if missing:
            rejected.append((sentence, missing))
            continue
        chosen = (sentence, pos, beginning, fed, ids)
        break

    header = [
        f"Model      : {checkpoint_path.name} ({ckpt['updates']:,} updates, "
        f"loss after training {ckpt['loss_after']:.4f})",
        f"Vocabulary : {len(compact_to_o200k):,} o200k_base tokens, all taken from {corpus_path.name}",
        "",
    ]
    rejected_lines = [f"  {s!r}: not in the vocabulary " + ", ".join(repr(enc.decode([t])) for t in miss)
                      for s, miss in rejected]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if chosen is None:
        lines = header + ["No short sentence was found whose beginning uses only tokens from the vocabulary."]
        if rejected:
            lines += ["Sentences tried:"] + rejected_lines
        text = "\n".join(lines) + "\n"
        write(text)
        out_path.write_text(text, encoding="utf-8")
        raise SystemExit(1)

    sentence, pos, beginning, fed, ids = chosen
    tokens = " | ".join(f"{t} {enc.decode([t])!r}" for t in ids)
    header += [
        f"Chosen sentence (appears exactly in {corpus_path.name}, starting at character {pos:,}):",
        f"  {sentence}",
        f"Beginning  : {beginning!r} (first {args.words} words), fed to the model as {fed!r}",
        f"Tokens     : {tokens} (all in the vocabulary)",
        f"Rejected   : {len(rejected)} earlier candidate(s) had tokens outside the vocabulary",
        *rejected_lines,
        "",
        f"Sampling   : {args.n} completions, {MAX_NEW_TOKENS} new tokens each, temperature {TEMPERATURE}, "
        f"top-k {TOP_K}, seeds {seed}..{seed + args.n - 1}",
        "The beginning is in [brackets]; everything after it was generated by the model.",
        "",
    ]
    write("\n".join(header) + "\n")

    # 2. Generate the completions, streaming each token as it is chosen
    prompt_compact = [o200k_to_compact[t] for t in ids]
    completions = []
    for i in range(args.n):
        write(f"{i + 1:03d} [{beginning}]")
        new_ids = stream_generate(model, enc, prompt_compact, compact_to_o200k, seed + i, write)
        write("\n")
        completions.append(enc.decode(new_ids))

    # 3. Compare the completions with the corpus
    full = [(beginning + c).rstrip("�") for c in completions]
    same_sentence = sum(text.startswith(sentence) for text in full)
    verbatim = sum(text in corpus for text in full)
    summary = [
        "",
        "Summary",
        f"  distinct completions             : {len(set(completions))} of {args.n}",
        f"  complete the chosen sentence     : {same_sentence} of {args.n}"
        "  (beginning + completion starts with the whole sentence)",
        f"  copied word for word from corpus : {verbatim} of {args.n}"
        "  (beginning + completion appears in the corpus)",
    ]
    lines = header + [f"{i + 1:03d} [{beginning}]{c}" for i, c in enumerate(completions)] + summary
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write("\n".join(summary) + f"\n\nSaved to {out_path}\n")


if __name__ == "__main__":
    main()
