"""Train a tiny, randomly initialised causal transformer on fineweb_corpus.txt.

What it does
  1. Checks fineweb_tokens.txt against the corpus with GPT-4o's o200k_base
     tokenizer and regenerates it from the corpus if needed (validate_tokens.py).
  2. Remaps the o200k_base IDs that occur in the corpus to a compact internal
     vocabulary 0..V-1. Generated tokens are mapped back to o200k_base IDs
     before they are decoded to text.
  3. Trains next-token prediction on the CPU for about 60 seconds, printing one
     live line per update: step | loss | elapsed time | tokens/second.
  4. Generates text from the same sentence beginning and random seed before
     training, every 20 updates and at the end, printing each token as soon
     as it is chosen.
  5. Saves the log, per-update metrics, loss plot, samples and a checkpoint
     in the outputs folder.

Run:  python train_tiny_transformer.py
      python train_tiny_transformer.py --seconds 90 --prompt "Kraft Foods has"
Press Ctrl+C to stop early; the final sample and all files are still saved.
"""
import argparse
import codecs
import csv
import math
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")  # draw the plot straight into a PNG file, no window
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from validate_tokens import (DEFAULT_CORPUS, DEFAULT_TOKENS, ENCODING_NAME,
                             load_validated_tokens, use_utf8_console)

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
TRAIN_SECONDS = 60.0     # wall-clock training budget (sampling included)
SAMPLE_EVERY = 20        # updates between samples
PROMPT = "The company is"
SEED = 1234              # model init, batch order and every sample
MAX_NEW_TOKENS = 40
TEMPERATURE = 0.8
TOP_K = 40

BLOCK_SIZE = 64          # context window, in tokens
BATCH_SIZE = 32          # windows per update
N_LAYER = 2
N_HEAD = 4
D_MODEL = 128
LEARNING_RATE = 3e-3     # peak, reached after the warm-up
MIN_LR_FRACTION = 0.1    # cosine decay ends at 10% of the peak
WARMUP_STEPS = 20
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

# Plot colours: one blue for the loss, grey inks for text, grid and axes
BLUE, LIGHT_BLUE = "#257de0", "#9dc8f7"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# --------------------------------------------------------------------------
# Model: a minimal GPT-style decoder (pre-LayerNorm, causal self-attention)
# --------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0, "D_MODEL must be divisible by N_HEAD"
        self.n_head = n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head size)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # is_causal=True: each position sees only itself and earlier positions
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)


class MLP(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.up = nn.Linear(d_model, 4 * d_model)
        self.down = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_layer, n_head):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)          # random initialisation
        self.head.weight = self.tok_emb.weight  # input and output embeddings are shared

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        positions = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
class Logger:
    """Write text to the console at once and copy it to the log file."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", encoding="utf-8")

    def write(self, text):
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()
            self.file.write(text)
            self.file.flush()

    def line(self, text=""):
        self.write(text + "\n")

    def close(self):
        self.file.close()


def get_batch(data, generator):
    """BATCH_SIZE random windows of the corpus; targets are the inputs shifted by one token."""
    starts = torch.randint(0, len(data) - BLOCK_SIZE, (BATCH_SIZE,), generator=generator)
    offsets = torch.arange(BLOCK_SIZE)
    x = data[starts[:, None] + offsets]
    y = data[starts[:, None] + offsets + 1]
    return x, y


def learning_rate(step, progress):
    """Linear warm-up over WARMUP_STEPS updates, then cosine decay over the time budget."""
    warmup = min(1.0, step / WARMUP_STEPS)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * warmup * (MIN_LR_FRACTION + (1.0 - MIN_LR_FRACTION) * cosine)


def encode_prompt(enc, prompt, o200k_to_compact):
    """o200k_base IDs for the prompt, using only tokens the model has seen.
    Inside the corpus a sentence starts after a space, so ' The' (with the
    space) is the token the model learns; that form is tried first."""
    prompt = prompt.strip()
    for candidate in (" " + prompt, prompt):
        ids = enc.encode_ordinary(candidate)
        if ids and all(t in o200k_to_compact for t in ids):
            return ids
    unseen = [enc.decode([t]) for t in enc.encode_ordinary(" " + prompt) if t not in o200k_to_compact]
    raise SystemExit(f"The prompt {prompt!r} contains tokens that never occur in the corpus: {unseen}. "
                     f"Use words from the corpus, e.g. --prompt \"{PROMPT}\".")


@torch.no_grad()
def stream_generate(model, enc, prompt_compact, compact_to_o200k, seed, write):
    """Sample MAX_NEW_TOKENS tokens and write each one as soon as it is chosen.
    The sampler is re-seeded every time, so every sample uses the same random numbers."""
    generator = torch.Generator().manual_seed(seed)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")  # a token can end mid-character
    was_training = model.training
    model.eval()
    idx = torch.tensor([prompt_compact], dtype=torch.long)
    new_ids = []
    for _ in range(MAX_NEW_TOKENS):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[:, -1, :] / TEMPERATURE
        if TOP_K < logits.size(-1):
            kth_best = torch.topk(logits, TOP_K).values[:, -1:]
            logits = logits.masked_fill(logits < kth_best, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        next_compact = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_compact], dim=1)
        token_id = compact_to_o200k[next_compact.item()]  # back to the real o200k_base ID
        new_ids.append(token_id)
        write(decoder.decode(enc.decode_single_token_bytes(token_id)))
    write(decoder.decode(b"", final=True))
    if was_training:
        model.train()
    return new_ids


@torch.no_grad()
def corpus_loss(model, data):
    """Average next-token loss over the whole corpus, cut into BLOCK_SIZE windows."""
    was_training = model.training
    model.eval()
    n = (len(data) - 1) // BLOCK_SIZE
    x = data[:n * BLOCK_SIZE].view(n, BLOCK_SIZE)
    y = data[1:n * BLOCK_SIZE + 1].view(n, BLOCK_SIZE)
    total = 0.0
    for i in range(0, n, 64):
        _, loss = model(x[i:i + 64], y[i:i + 64])
        total += loss.item() * len(x[i:i + 64])
    if was_training:
        model.train()
    return total / n


def moving_average(values, window):
    """Mean of each run of `window` consecutive values."""
    out, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out.append(total / window)
    return out


def save_loss_plot(path, history, random_guess, vocab_size, wall_s):
    steps = [h["step"] for h in history]
    losses = [h["loss"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, losses, color=LIGHT_BLUE, linewidth=0.9, solid_joinstyle="round",
            solid_capstyle="round", label="loss of each update")
    end_x, end_y = steps[-1], losses[-1]
    smoothed = len(losses) >= 10
    if smoothed:
        window = max(5, len(losses) // 25)
        smooth = moving_average(losses, window)
        ax.plot(steps[window - 1:], smooth, color=BLUE, linewidth=1.6, solid_joinstyle="round",
                solid_capstyle="round", label=f"moving average of {window} updates")
        end_y = smooth[-1]
    # end point with a white ring, labelled with its value
    ax.plot([end_x], [end_y], marker="o", markersize=5, color=BLUE, markeredgecolor="white",
            markeredgewidth=1.2, linestyle="none")
    ax.annotate(f"{end_y:.2f}", xy=(end_x, end_y), xytext=(6, 0), textcoords="offset points",
                ha="left", va="center", fontsize=9, color=INK)
    # reference: the loss of a model that guesses uniformly over the compact vocabulary
    ax.axhline(random_guess, color=INK_2, linewidth=0.8)
    ax.annotate(f"random guessing: ln({vocab_size:,}) = {random_guess:.2f}",
                xy=(1, random_guess), xycoords=("axes fraction", "data"), xytext=(-4, -4),
                textcoords="offset points", ha="right", va="top", fontsize=8.5, color=INK_2)

    ax.set_xlim(0, end_x * 1.07 + 1)
    ax.set_ylim(0, 1.25 * max(random_guess, max(losses)))
    ax.set_title(f"Training loss - {len(steps):,} updates in {wall_s:.0f} s on the CPU",
                 loc="left", fontsize=11, color=INK)
    ax.set_xlabel("update step", color=INK_2)
    ax.set_ylabel("cross-entropy loss (nats)", color=INK_2)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(colors=INK_2, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    if smoothed:
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def save_metrics(path, history):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "elapsed_s", "tokens_per_s", "learning_rate"])
        for h in history:
            writer.writerow([h["step"], f"{h['loss']:.6f}", f"{h['elapsed_s']:.3f}",
                             f"{h['tokens_per_s']:.1f}", f"{h['lr']:.6g}"])


def save_samples(path, samples, prompt_text, seed):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Prompt {prompt_text!r} | seed {seed} | {MAX_NEW_TOKENS} new tokens | "
                f"temperature {TEMPERATURE} | top-k {TOP_K}\n")
        f.write("The prompt is in [brackets]; everything after it was generated by the model.\n")
        for s in samples:
            f.write(f"\n=== {s['label']} | step {s['step']:,} | elapsed {s['elapsed_s']:.2f} s | "
                    f"loss {s['loss']:.4f} ===\n")
            f.write(f"[{prompt_text}]{s['text']}\n")
            f.write(f"generated o200k_base IDs: {', '.join(str(t) for t in s['o200k_ids'])}\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a tiny causal transformer on fineweb_corpus.txt (CPU).")
    parser.add_argument("--seconds", type=float, default=TRAIN_SECONDS,
                        help="training time budget in seconds (default: 60)")
    parser.add_argument("--prompt", default=PROMPT,
                        help=f"sentence beginning used for every sample (default: {PROMPT!r})")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed (default: 1234)")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="corpus text file")
    parser.add_argument("--tokens", default=str(DEFAULT_TOKENS), help="token ID file")
    parser.add_argument("--outdir", default=str(HERE / "outputs"), help="folder for all results")
    return parser.parse_args()


# --------------------------------------------------------------------------
# Main run
# --------------------------------------------------------------------------
def run(args, outdir, log):
    log.line("=" * 72)
    log.line(f"Tiny causal transformer - run started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log.line(f"Python {platform.python_version()} | torch {torch.__version__} | "
             f"{platform.platform()} | {torch.get_num_threads()} CPU threads")
    log.line("=" * 72)

    # 1. Token IDs, checked against the corpus
    enc, _, ids = load_validated_tokens(args.corpus, args.tokens, log.line)
    if len(ids) < BLOCK_SIZE + 2:
        raise SystemExit(f"The corpus has only {len(ids)} tokens; at least {BLOCK_SIZE + 2} are needed.")

    # 2. Compact vocabulary: only the IDs that occur in the corpus
    compact_to_o200k = sorted(set(ids))                       # internal ID -> o200k_base ID
    o200k_to_compact = {t: i for i, t in enumerate(compact_to_o200k)}
    data = torch.tensor([o200k_to_compact[t] for t in ids], dtype=torch.long)
    vocab_size = len(compact_to_o200k)
    log.line(f"  compact vocab   : {vocab_size:,} distinct o200k_base IDs -> internal IDs 0..{vocab_size - 1:,}")
    log.line(f"  remap example   : o200k_base {ids[:6]} -> internal {data[:6].tolist()}")

    prompt_ids = encode_prompt(enc, args.prompt, o200k_to_compact)
    prompt_compact = [o200k_to_compact[t] for t in prompt_ids]
    prompt_text = enc.decode(prompt_ids).strip()

    # 3. Randomly initialised model
    torch.manual_seed(args.seed)
    model = TinyGPT(vocab_size, BLOCK_SIZE, D_MODEL, N_LAYER, N_HEAD)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.99),
                                  weight_decay=WEIGHT_DECAY)
    batch_rng = torch.Generator().manual_seed(args.seed)
    random_guess = math.log(vocab_size)

    log.line()
    log.line("Model and training")
    log.line(f"  model           : {N_LAYER} layers x {N_HEAD} heads x {D_MODEL} dims, context "
             f"{BLOCK_SIZE} tokens, {n_params:,} parameters, random init (seed {args.seed})")
    log.line(f"  training        : {BATCH_SIZE} windows x {BLOCK_SIZE} tokens per update, AdamW, "
             f"peak lr {LEARNING_RATE:g}, about {args.seconds:g} s on the CPU")
    log.line(f"  random guessing : loss ln({vocab_size:,}) = {random_guess:.4f}")
    log.line(f"  samples         : prompt {prompt_text!r}, seed {args.seed}, {MAX_NEW_TOKENS} new tokens, "
             f"temperature {TEMPERATURE}, top-k {TOP_K}, every {SAMPLE_EVERY} updates")

    samples = []

    def take_sample(step, label, loss_value, elapsed):
        log.line()
        log.line(f"--- sample | {label} | step {step:,} | loss {loss_value:.4f} | seed {args.seed} ---")
        log.write(f"[{prompt_text}]")
        new_ids = stream_generate(model, enc, prompt_compact, compact_to_o200k, args.seed, log.write)
        log.line()
        log.line()
        samples.append({"step": step, "label": label, "loss": loss_value, "elapsed_s": elapsed,
                        "text": enc.decode(new_ids), "o200k_ids": new_ids})

    # 4. Before training
    initial_loss = corpus_loss(model, data)
    log.line()
    log.line("Before training (step 0 is the random model; its loss is over the whole corpus)")
    log.line(f"step {0:5d} | loss {initial_loss:7.4f} | elapsed {0.0:6.2f} s | {'-':>9} tok/s")
    take_sample(0, "before training", initial_loss, 0.0)

    # 5. Training, about args.seconds of wall-clock time
    log.line("Training - one line per update: step | loss | elapsed time | tokens/second")
    log.line("(tokens/second = training tokens so far / time spent in updates, sampling excluded)")
    history = []
    tokens_seen, compute_s = 0, 0.0
    stopped_early = False
    t_start = time.perf_counter()
    try:
        while time.perf_counter() - t_start < args.seconds:
            step = len(history) + 1
            lr = learning_rate(step, (time.perf_counter() - t_start) / args.seconds)
            for group in optimizer.param_groups:
                group["lr"] = lr

            t0 = time.perf_counter()
            x, y = get_batch(data, batch_rng)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            loss_value = loss.item()
            t1 = time.perf_counter()

            compute_s += t1 - t0
            tokens_seen += x.numel()
            elapsed = t1 - t_start
            tok_per_s = tokens_seen / compute_s
            history.append({"step": step, "loss": loss_value, "elapsed_s": elapsed,
                            "tokens_per_s": tok_per_s, "lr": lr})
            log.line(f"step {step:5d} | loss {loss_value:7.4f} | elapsed {elapsed:6.2f} s | "
                     f"{tok_per_s:9,.0f} tok/s")
            if step % SAMPLE_EVERY == 0:
                take_sample(step, f"after {step} updates", loss_value, elapsed)
    except KeyboardInterrupt:
        stopped_early = True
        log.line()
        log.line("Stopped with Ctrl+C - finishing with what has been trained so far.")

    wall_s = time.perf_counter() - t_start
    updates = len(history)
    last_loss = history[-1]["loss"] if history else initial_loss

    # 6. At the end
    take_sample(updates, "end of training", last_loss, wall_s)
    final_loss = corpus_loss(model, data)

    log.line("Summary")
    log.line(f"  updates         : {updates:,}" + ("  (stopped early with Ctrl+C)" if stopped_early else ""))
    log.line(f"  time            : {wall_s:.1f} s in total, {compute_s:.1f} s of it in training updates "
             f"(the rest is sampling and printing)")
    if compute_s > 0:
        log.line(f"  tokens trained  : {tokens_seen:,} = {tokens_seen / len(data):.1f} passes over the corpus, "
                 f"{tokens_seen / compute_s:,.0f} tokens/s on average")
    log.line(f"  loss            : {initial_loss:.4f} before training -> {final_loss:.4f} after "
             f"(whole corpus); last update {last_loss:.4f}")

    # 7. Files
    metrics_path = outdir / "training_metrics.csv"
    plot_path = outdir / "loss_plot.png"
    samples_path = outdir / "generated_samples.txt"
    checkpoint_path = outdir / "tiny_transformer_checkpoint.pt"

    save_metrics(metrics_path, history)
    save_samples(samples_path, samples, prompt_text, args.seed)
    saved = [log.path, metrics_path, samples_path, checkpoint_path]
    if history:
        save_loss_plot(plot_path, history, random_guess, vocab_size, wall_s)
        saved.insert(2, plot_path)
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": {"vocab_size": vocab_size, "block_size": BLOCK_SIZE, "d_model": D_MODEL,
                         "n_layer": N_LAYER, "n_head": N_HEAD},
        "tokenizer": ENCODING_NAME,
        "compact_to_o200k": compact_to_o200k,  # internal ID -> o200k_base ID, needed for decoding
        "prompt": prompt_text,
        "seed": args.seed,
        "updates": updates,
        "train_seconds": compute_s,
        "loss_before": initial_loss,
        "loss_after": final_loss,
    }, checkpoint_path)

    log.line()
    log.line(f"Saved in {outdir}")
    for path in saved:
        log.line(f"  {path.name}")
    log.line("Done.")


def main():
    args = parse_args()
    use_utf8_console()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    log = Logger(outdir / "training_log.txt")
    try:
        run(args, outdir, log)
    finally:
        log.close()


if __name__ == "__main__":
    main()
