"""Check fineweb_tokens.txt against fineweb_corpus.txt with GPT-4o's tokenizer.

GPT-4o uses the o200k_base encoding. This script encodes the corpus with it,
compares the result with the token IDs in fineweb_tokens.txt (for example the
IDs copied from Tiktokenizer) and explains any difference. If the file is
missing, empty or different, the IDs are regenerated from the corpus and
written to fineweb_tokens.txt. A non-empty old file is first renamed with a
time stamp, so nothing is lost.

Run:  python validate_tokens.py
train_tiny_transformer.py runs the same check before it trains.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import tiktoken

ENCODING_NAME = "o200k_base"  # the encoding GPT-4o uses
HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE / "fineweb_corpus.txt"
DEFAULT_TOKENS = HERE / "fineweb_tokens.txt"


def use_utf8_console():
    """Let print() show any character, also when the output goes to a file."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def decode_text(raw, errors="strict"):
    """Text from bytes saved as UTF-8 (with or without a BOM) or as UTF-16."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors=errors)
    return raw.decode("utf-8-sig", errors=errors)


def parse_token_ids(text):
    """Every whole number in the text, in order. Commas, spaces, brackets and
    line breaks between the numbers are all fine."""
    return [int(number) for number in re.findall(r"\d+", text)]


def find_sublist(haystack, needle):
    """Position where `needle` starts inside `haystack`, or None."""
    n, m = len(haystack), len(needle)
    if m == 0 or m > n:
        return None
    for i in range(n - m + 1):
        if haystack[i] == needle[0] and haystack[i:i + m] == needle:
            return i
    return None


def first_difference(a, b):
    """First position where the two lists differ."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def show_token(enc, token_id):
    """A token as  ID 'text', so leading spaces are visible."""
    piece = enc.decode_single_token_bytes(token_id).decode("utf-8", errors="replace")
    return f"{token_id} {piece!r}"


def explain_mismatch(enc, file_ids, expected):
    """Plain-language lines describing how the file differs from the corpus."""
    lines = [f"the file has {len(file_ids):,} IDs; the corpus encodes to {len(expected):,}"]
    too_big = sorted({t for t in file_ids if t > enc.max_token_value})
    if too_big:
        lines.append(f"{len(too_big)} distinct IDs are above {enc.max_token_value:,}, the largest "
                     f"o200k_base ID, e.g. {too_big[:5]} (usually chat-format tokens)")
    start = find_sublist(file_ids, expected)
    if start is not None:
        after = len(file_ids) - start - len(expected)
        lines.append(f"all corpus tokens are there, in order, plus {start} extra IDs before them "
                     f"and {after} after them (e.g. a chat template or a system message)")
    else:
        i = first_difference(file_ids, expected)
        lines.append(f"first difference at position {i:,}: file {file_ids[i:i + 5]} "
                     f"vs corpus {expected[i:i + 5]}")
        lines.append(f"corpus text there: {enc.decode(expected[max(0, i - 5):i + 5])!r}")
    return lines


def save_regenerated(tokens_path, ids):
    """Write the IDs as '1, 2, 3' (the Tiktokenizer style). A non-empty old
    file is renamed first. Returns the new name of the old file, or None."""
    backup = None
    if tokens_path.is_file() and tokens_path.stat().st_size > 0:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = tokens_path.with_name(f"{tokens_path.stem}_original_{stamp}{tokens_path.suffix}")
        tokens_path.replace(backup)
    tokens_path.write_text(", ".join(str(t) for t in ids) + "\n", encoding="utf-8")
    return backup


def load_validated_tokens(corpus_path=DEFAULT_CORPUS, tokens_path=DEFAULT_TOKENS, log=print):
    """Return (encoding, corpus_text, token_ids), where token_ids is exactly the
    o200k_base encoding of the corpus. `log` is called with one line at a time."""
    corpus_path, tokens_path = Path(corpus_path), Path(tokens_path)
    if not corpus_path.is_file():
        raise SystemExit(f"Corpus not found: {corpus_path}\n"
                         f"Put fineweb_corpus.txt in the same folder as the scripts.")
    raw = corpus_path.read_bytes()
    try:
        corpus = decode_text(raw)  # a byte-order mark, if an editor added one, is dropped
    except UnicodeDecodeError as err:
        raise SystemExit(f"{corpus_path.name} is not UTF-8 text ({err}).")
    if not corpus:
        raise SystemExit(f"{corpus_path.name} is empty.")

    enc = tiktoken.get_encoding(ENCODING_NAME)  # downloaded on the first run, then cached
    expected = enc.encode_ordinary(corpus)       # '<|...|>' in the text counts as plain text
    if enc.decode(expected) != corpus:
        raise SystemExit("Decoding the corpus tokens did not give back the corpus text.")

    log(f"Token check with {ENCODING_NAME}, the GPT-4o tokenizer")
    log(f"  corpus          : {corpus_path.name}, {len(corpus):,} characters, {len(raw):,} bytes")
    log(f"  corpus tokens   : {len(expected):,} ({len(set(expected)):,} distinct IDs, "
        f"{len(corpus) / len(expected):.2f} characters per token)")

    if not tokens_path.is_file():
        file_ids, status = [], "missing"
    else:
        file_ids = parse_token_ids(decode_text(tokens_path.read_bytes(), errors="replace"))
        if file_ids == expected:
            status = "match"
        elif not file_ids:
            status = "empty"
        else:
            status = "mismatch"

    if status == "match":
        log(f"  token file      : {tokens_path.name}, {len(file_ids):,} IDs, "
            f"identical to the corpus encoding -> OK")
    else:
        reason = {"missing": "not found",
                  "empty": "contains no token IDs",
                  "mismatch": f"{len(file_ids):,} IDs that do NOT match the corpus"}[status]
        log(f"  token file      : {tokens_path.name} - {reason}")
        if status == "mismatch":
            for line in explain_mismatch(enc, file_ids, expected):
                log(f"                    {line}")
        backup = save_regenerated(tokens_path, expected)
        if backup is not None:
            log(f"  old file kept as: {backup.name}")
        if parse_token_ids(tokens_path.read_text(encoding="utf-8")) != expected:
            raise SystemExit(f"Could not write {tokens_path.name} correctly.")
        log(f"  regenerated     : {len(expected):,} IDs from the corpus, saved to {tokens_path.name}")

    log("  first 12 tokens : " + "  ".join(show_token(enc, t) for t in expected[:12]))
    return enc, corpus, expected


def main():
    parser = argparse.ArgumentParser(
        description="Check fineweb_tokens.txt against fineweb_corpus.txt with o200k_base.")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="corpus text file")
    parser.add_argument("--tokens", default=str(DEFAULT_TOKENS), help="token ID file")
    parser.add_argument("--outdir", default=str(HERE / "outputs"), help="folder for the report")
    args = parser.parse_args()
    use_utf8_console()

    lines = []

    def log(line=""):
        print(line, flush=True)
        lines.append(line)

    load_validated_tokens(args.corpus, args.tokens, log)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report = outdir / "token_validation.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport saved to {report}")


if __name__ == "__main__":
    main()
