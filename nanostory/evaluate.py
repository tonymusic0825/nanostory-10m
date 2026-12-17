"""Measure trained models on the held-out test set.

Run from the repo root:
    python -m nanostory.evaluate baseline_s1 baseline_s2 baseline_s3

With no run names, every checkpoint in checkpoints/ is evaluated.

For each run it reports, on the *test* half (never used during training):
    loss        average cross-entropy per token (lower is better)
    perplexity  e^loss: roughly how many tokens the model is "choosing
                between" at each step (lower is better)
    bpc         bits per character: loss converted to a per-character
                number, which doesn't depend on the tokenizer, so it can be
                compared with models that use a different tokenizer

Runs named <group>_s<seed> are grouped, and the mean ± std over seeds is
printed. Results are saved to results/test_results.csv.
"""
import argparse
import csv
import math
import re
import statistics
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from nanostory.model import GPT, GPTConfig
from nanostory.tokenizer import load_tokenizer
from nanostory.train import load_eval_splits

CKPT_DIR = Path("checkpoints")
RESULTS = Path("results/test_results.csv")


def load_model(run, device):
    ckpt = torch.load(CKPT_DIR / f"{run}.pt", map_location=device)
    model = GPT(GPTConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def test_loss(model, data, device, batch_size=128):
    """Average loss over the whole test set.

    The test tokens are cut into back-to-back windows of block_size, so every
    token is predicted exactly once (unlike training, which samples random
    windows). Leftover tokens at the very end are skipped.
    """
    T = model.cfg.block_size
    n_windows = (len(data) - 1) // T
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if device.startswith("cuda") else nullcontext())
    total, count = 0.0, 0
    for i in range(0, n_windows, batch_size):
        starts = range(i * T, min(i + batch_size, n_windows) * T, T)
        x = torch.from_numpy(np.stack([data[s : s + T] for s in starts]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[s + 1 : s + 1 + T] for s in starts]).astype(np.int64))
        with autocast:
            _, loss = model(x.to(device), y.to(device))
        total += loss.item() * x.numel()
        count += x.numel()
    return total / count, count


def group_name(run):
    """'baseline_s2' -> 'baseline'. Runs without a seed suffix are their own group."""
    return re.sub(r"_s\d+$", "", run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", help="run names (default: all checkpoints)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    runs = args.runs or sorted(p.stem for p in CKPT_DIR.glob("*.pt"))
    if not runs:
        raise SystemExit("No checkpoints found.")

    _, test_data = load_eval_splits()
    tokenizer = load_tokenizer()

    n_chars = len(tokenizer.decode(test_data.tolist(), skip_special_tokens=True))

    rows = []
    for run in runs:
        model, ckpt = load_model(run, args.device)
        loss, n_tokens = test_loss(model, test_data, args.device)
        bpc = loss * n_tokens / math.log(2) / n_chars
        rows.append({
            "run": run,
            "group": group_name(run),
            "params": model.num_params(),
            "step": ckpt["step"],
            "val_loss": round(ckpt["val_loss"], 4),
            "test_loss": round(loss, 4),
            "test_ppl": round(math.exp(loss), 3),
            "test_bpc": round(bpc, 4),
        })
        print(f"{run:20s} test loss {loss:.4f} | ppl {math.exp(loss):6.3f} | bpc {bpc:.4f}")

    # Mean ± std per group (std needs at least 2 seeds).
    print(f"\n{'group':20s} {'n':>2s}  {'test loss':>17s}  {'perplexity':>17s}  {'bpc':>17s}")
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    for g, rs in groups.items():
        def fmt(key, digits):
            vals = [r[key] for r in rs]
            sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
            return f"{statistics.mean(vals):.{digits}f} ± {sd:.{digits}f}"
        print(f"{g:20s} {len(rs):2d}  {fmt('test_loss', 4):>17s}  "
              f"{fmt('test_ppl', 3):>17s}  {fmt('test_bpc', 4):>17s}")

    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {RESULTS} ({n_tokens:,} test tokens, {n_chars:,} characters)")


if __name__ == "__main__":
    main()