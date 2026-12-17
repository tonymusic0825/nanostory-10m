"""Train nanostory on the tokenized TinyStories data.

Run from the repo root:
    python -m nanostory.train --run baseline

Every setting in TrainConfig can be overridden from the command line, e.g.
    python -m nanostory.train --run quick_test --max_steps 200

Outputs (runs/ is small, commit it; checkpoints/ is git-ignored):
    runs/<run>/config.json      every setting, plus git commit, GPU, versions
    runs/<run>/log.csv          val + train loss every eval_interval steps
    runs/<run>/train_log.csv    train loss, lr, grad norm, speed every log_interval
    runs/<run>/summary.json     final numbers: best val loss, time, speed, memory
    checkpoints/<run>.pt        model weights with the best val loss
"""
import argparse
import csv
import json
import math
import platform
import subprocess
import time
from datetime import datetime
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from nanostory.model import ARCHS, GPT, GPTConfig
from nanostory.tokenizer import DATA_DIR, EOT, load_tokenizer


@dataclass
class TrainConfig:
    run: str = "baseline"       # name of this experiment
    arch: str = "baseline"      # model architecture, one of ARCHS in model.py
    seed: int = 1337

    # Batch: each step sees batch_size * grad_accum sequences of block_size
    # tokens. 128 * 256 = 32,768 tokens per step.
    batch_size: int = 128
    grad_accum: int = 1         # raise this if you run out of GPU memory
    max_steps: int = 15_000     # 15k * 32,768 ≈ 490M tokens ≈ one pass over the data

    # Optimizer (AdamW) and learning-rate schedule
    lr: float = 1e-3            # peak learning rate
    min_lr: float = 1e-4        # learning rate at the end
    warmup_steps: int = 500     # ramp up from 0 to lr over these steps
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # Evaluation, logging and checkpoints
    eval_interval: int = 250    # measure validation loss every N steps
    eval_batches: int = 50      # how many validation batches per measurement
    log_interval: int = 50      # print training progress every N steps
    sample_tokens: int = 120    # length of the sample story printed at each eval

    device: str = "cuda"
    compile: bool = True        # torch.compile: slower start, faster training


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_tokens(split):
    # memmap reads the file lazily from disk instead of loading it all at once.
    return np.memmap(DATA_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


def load_eval_splits():
    """Split valid.bin in two halves, cut at a story boundary.

    - val:  used during training to watch progress and pick the best checkpoint
    - test: never looked at during training; used once at the end for the
            numbers we report. Because val influences which checkpoint we keep
            (and later, which variant we prefer), its numbers are slightly
            optimistic. The test half stays untouched, so it's honest.
    """
    data = load_tokens("valid")
    eot_id = load_tokenizer().token_to_id(EOT)
    story_starts = np.flatnonzero(data == eot_id)
    cut = int(story_starts[np.searchsorted(story_starts, len(data) // 2)])
    return data[:cut], data[cut:]


def git_info():
    """Commit hash and whether there were uncommitted changes."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip())
        return {"commit": commit, "uncommitted_changes": dirty}
    except Exception:
        return {"commit": None, "uncommitted_changes": None}


def make_batch(data, starts, block_size, device):
    """Cut sequences out of the token array.

    x is the input, y is the same sequence shifted one token to the left:
    at every position, the target is the token that comes next.
    """
    x = np.stack([data[s : s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + 1 + block_size] for s in starts]).astype(np.int64)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if device.startswith("cuda"):
        # pinned memory + non_blocking lets the copy overlap with GPU work
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# Learning-rate schedule: linear warmup, then cosine decay to min_lr
# ---------------------------------------------------------------------------

def get_lr(step, cfg):
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(progress, 1.0)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg.lr - cfg.min_lr)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def make_optimizer(model, cfg, device):
    # Weight decay gently pulls weights toward zero (regularization). It's
    # applied to the big weight matrices only, not to LayerNorm or position
    # parameters.
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=cfg.lr, betas=(0.9, 0.95), fused=device.startswith("cuda")
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, data, starts_list, block_size, device, autocast):
    model.eval()
    losses = []
    for starts in starts_list:
        x, y = make_batch(data, starts, block_size, device)
        with autocast:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample_story(model, tokenizer, eot_id, n_tokens, device):
    model.eval()
    start = torch.tensor([[eot_id]], device=device)  # "a new story begins"
    out = model.generate(start, n_tokens, temperature=0.8, top_k=50, stop_token=eot_id)
    model.train()
    return tokenizer.decode(out[0, 1:].tolist())


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        if f.type is bool or f.type == "bool":
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type, f.type)
            parser.add_argument(f"--{f.name}", type=typ, default=f.default)
    return TrainConfig(**vars(parser.parse_args()))


def main():
    cfg = parse_args()
    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Use --device cpu for a (slow) test run.")

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    # Let matmuls use TF32 tensor cores where bf16 isn't used.
    torch.set_float32_matmul_precision("high")
    # bf16 autocast: most math runs in 16-bit, roughly 2x faster, same results
    # in practice. Your RTX 5070 supports it natively.
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda") else nullcontext()
    )

    # --- data ---
    train_data = load_tokens("train")
    valid_data, _test_data = load_eval_splits()  # test is NOT used here
    tokenizer = load_tokenizer()
    eot_id = tokenizer.token_to_id(EOT)

    if cfg.arch not in ARCHS:
        raise SystemExit(f"unknown --arch {cfg.arch}; choose from {list(ARCHS)}")
    model_cfg = GPTConfig(vocab_size=tokenizer.get_vocab_size(), **ARCHS[cfg.arch])
    T = model_cfg.block_size
    tokens_per_step = cfg.batch_size * cfg.grad_accum * T

    # Fixed validation batches: every eval (and every run with the same seed)
    # measures loss on exactly the same text, so numbers are comparable.
    val_rng = np.random.default_rng(0)
    val_starts = [
        val_rng.integers(0, len(valid_data) - T - 1, size=cfg.batch_size)
        for _ in range(cfg.eval_batches)
    ]

    # --- model ---
    model = GPT(model_cfg).to(device)
    optimizer = make_optimizer(model, cfg, device)
    # Compiled version is used for training; `model` itself shares the same
    # weights and is used for saving and sampling.
    train_model = torch.compile(model) if cfg.compile else model

    # --- logging ---
    run_dir = Path("runs") / cfg.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    log_file = open(run_dir / "log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "tokens", "train_loss", "val_loss", "lr", "elapsed_s"])
    train_log_file = open(run_dir / "train_log.csv", "w", newline="")
    train_log = csv.writer(train_log_file)
    train_log.writerow(["step", "tokens", "train_loss", "lr", "grad_norm", "tok_per_s"])

    # Record everything needed to reproduce this run and describe it later.
    run_info = {
        "run": cfg.run,
        "started": datetime.now().isoformat(timespec="seconds"),
        "train_cfg": asdict(cfg),
        "model_cfg": asdict(model_cfg),
        "num_params": model.num_params(),
        "tokens_per_step": tokens_per_step,
        "data_tokens": {"train": len(train_data), "val": len(valid_data), "test": len(_test_data)},
        "git": git_info(),
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(run_info, indent=2))
    if run_info["git"]["uncommitted_changes"]:
        print("WARNING: uncommitted changes. Commit first so this run can be reproduced.\n")

    print(f"run: {cfg.run} | arch: {cfg.arch} {ARCHS[cfg.arch]}")
    print(f"model parameters: {model.num_params():,}")
    print(f"train tokens: {len(train_data):,} | tokens per step: {tokens_per_step:,}")
    print(f"total: {cfg.max_steps:,} steps = {cfg.max_steps * tokens_per_step / 1e6:,.0f}M tokens "
          f"({cfg.max_steps * tokens_per_step / len(train_data):.2f} passes over the data)\n")

    best_val = float("inf")
    best_step = 0
    t_start = time.time()
    t_last = t_start
    # Sum of training losses since the last eval, kept on the GPU so we don't
    # have to wait for it every step. Averaged when we log it.
    loss_sum = torch.zeros((), device=device)
    loss_count = 0
    interval_sum = torch.zeros((), device=device)  # same, per log_interval
    interval_count = 0
    # Speed is measured after the first log interval, so torch.compile's
    # one-time warmup doesn't drag the average down.
    t_speed, step_speed = None, None

    for step in range(cfg.max_steps + 1):
        # ---- evaluate, log, checkpoint ----
        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            val_loss = evaluate(train_model, valid_data, val_starts, T, device, autocast)
            train_loss = (loss_sum / loss_count).item() if loss_count else None
            loss_sum.zero_()
            loss_count = 0
            elapsed = time.time() - t_start
            lr_now = get_lr(step, cfg)
            log.writerow([step, step * tokens_per_step,
                          f"{train_loss:.4f}" if train_loss is not None else "",
                          f"{val_loss:.4f}", f"{lr_now:.6f}", f"{elapsed:.0f}"])
            log_file.flush()
            print(f"\n== step {step} | val loss {val_loss:.4f} | {elapsed / 60:.1f} min ==")

            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                torch.save({
                    "model": model.state_dict(),
                    "model_cfg": asdict(model_cfg),
                    "train_cfg": asdict(cfg),
                    "step": step,
                    "val_loss": val_loss,
                }, ckpt_dir / f"{cfg.run}.pt")

            if step > 0:
                print("sample:", sample_story(model, tokenizer, eot_id, cfg.sample_tokens, device))
            print()

        if step == cfg.max_steps:
            break

        # ---- one optimization step ----
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        for _ in range(cfg.grad_accum):
            starts = rng.integers(0, len(train_data) - T - 1, size=cfg.batch_size)
            x, y = make_batch(train_data, starts, T, device)
            with autocast:
                _, loss = train_model(x, y)
            # Divide so the accumulated gradient is an average, not a sum.
            (loss / cfg.grad_accum).backward()

        # Gradient clipping: cap the size of the update so one bad batch
        # can't throw training off.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.detach()
        loss_count += 1
        interval_sum += loss.detach()
        interval_count += 1

        # ---- progress printout ----
        if step % cfg.log_interval == 0:
            # .item() waits for the GPU to finish, so only do it here.
            loss_val = (interval_sum / interval_count).item()
            interval_sum.zero_()
            interval_count = 0
            now = time.time()
            dt = (now - t_last) / (cfg.log_interval if step > 0 else 1)
            t_last = now
            tok_s = tokens_per_step / dt
            if t_speed is None and step > 0:
                t_speed, step_speed = now, step
            train_log.writerow([step, (step + 1) * tokens_per_step, f"{loss_val:.4f}",
                                f"{lr:.6f}", f"{grad_norm.item():.4f}", f"{tok_s:.0f}"])
            train_log_file.flush()
            print(f"step {step:6d} | loss {loss_val:.4f} | lr {lr:.2e} | "
                  f"grad norm {grad_norm:.2f} | {dt * 1000:.0f} ms/step | "
                  f"{tok_s:,.0f} tok/s")

    log_file.close()
    train_log_file.close()
    total = time.time() - t_start

    # Average speed, excluding eval time would be nicer, but this is honest
    # wall-clock throughput including evals.
    avg_tok_s = None
    if t_speed is not None:
        avg_tok_s = (cfg.max_steps - step_speed) * tokens_per_step / (time.time() - t_speed)
    summary = {
        "finished": datetime.now().isoformat(timespec="seconds"),
        "best_val_loss": best_val,
        "best_step": best_step,
        "final_val_loss": val_loss,
        "total_minutes": total / 60,
        "avg_tokens_per_s": avg_tok_s,
        "peak_gpu_memory_gb": (torch.cuda.max_memory_allocated() / 1e9
                               if device.startswith("cuda") else None),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done in {total / 60:.1f} min | best val loss {best_val:.4f}")
    print(f"checkpoint: {ckpt_dir / cfg.run}.pt | log: {run_dir / 'log.csv'}")


if __name__ == "__main__":
    main()