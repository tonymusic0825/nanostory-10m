# nanostory-10m

A ~10M-parameter GPT-style language model, built and trained from scratch in PyTorch to write short children's stories. It's trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on a single consumer GPU.

The project also includes a controlled experiment: replacing GPT-2-era components with Llama-era ones (**RMSNorm, RoPE, SwiGLU**) at the same parameter count and training budget lowers test loss by **0.030 ± 0.002**, a gap about 20× larger than the run-to-run variation across seeds.

> **Tony was climbing a tree when** suddenly he heard a strange noise. He stopped and listened carefully. Then he heard a tiny voice coming from behind the tree. Tony stopped, smiled and carefully moved closer. He found a small, brown, orange creature.
>
> The creature said, "Hello! I am an honest creature who can grant you a wish. What do you want?" Tony said, "I want to find a special treasure!" The creature said, "I can help you look for it. All you have to do is say the magic spell and all you have to do is say it three times."
>
> Tony was so excited! He said the spell and said the magic word. He felt a warm and dusty feeling in his heart. He thanked the wise creature and kept exploring.
>
> Tony and the creature eventually found the treasure. It glowed in the light! Tony was so happy and excited. He thanked the creature for his help and they said their goodbyes. Tony went on his way, feeling very grateful for the honest creature. He knew he had found a very special treasure.
>
> — *final model, given the bold opening*

---

## Results at a glance

| Model | Params | Training tokens | Test loss ↓ | Perplexity ↓ | Bits per char ↓ |
|---|---:|---:|---:|---:|---:|
| Baseline (GPT-2 style), 3 seeds | 10.22M | 492M (0.89 epochs) | 1.3253 ± 0.0016 | 3.763 ± 0.006 | 0.4834 ± 0.0006 |
| Modern (Llama style), 3 seeds | 10.14M | 492M (0.89 epochs) | **1.2952 ± 0.0012** | **3.652 ± 0.004** | **0.4724 ± 0.0005** |
| Baseline, long run | 10.22M | 1.64B (2.97 epochs) | 1.2467 | 3.479 | 0.4547 |
| **Modern, long run (final model)** | 10.14M | 1.64B (2.97 epochs) | **1.2244** | **3.402** | **0.4466** |

All numbers are measured on a held-out test set of 2.79M tokens that was never used during training or for model selection. ± is the standard deviation across 3 random seeds.

---

## Contents

- [What this is](#what-this-is)
- [Experiment: GPT-2 vs. Llama-style architecture](#experiment-gpt-2-vs-llama-style-architecture)
- [Longer training](#longer-training)
- [Sample stories](#sample-stories)
- [Model](#model)
- [Data and tokenizer](#data-and-tokenizer)
- [Training setup](#training-setup)
- [Evaluation method](#evaluation-method)
- [Pretrained model](#pretrained-model)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Limitations and future work](#limitations-and-future-work)
- [References](#references)

---

## What this is

Every part of the model is written by hand: the tokenizer training setup, the transformer, the training loop, evaluation and sampling. The only exceptions are PyTorch's fused attention kernel (`scaled_dot_product_attention`) and the Hugging Face `tokenizers` library, which runs the BPE algorithm. No pretrained weights are used, and the model starts from random numbers.

The setup follows the TinyStories paper (Eldan & Li, 2023). That paper showed that models with only a few million parameters can write fluent, coherent stories when trained on simple text in a limited vocabulary. Each 15k-step run takes about 20 minutes on an RTX 5070.

## Experiment: GPT-2 vs. Llama-style architecture

**Question:** At a fixed size and training budget, do the architecture changes adopted by modern LLMs make a measurable difference at this small scale?

| Component | Baseline (GPT-2 style) | Modern (Llama style) |
|---|---|---|
| Normalization | LayerNorm | RMSNorm |
| Position information | Learned position table | Rotary position embeddings (RoPE) |
| Feed-forward block | GELU MLP, hidden size 4d = 1152 | SwiGLU, hidden size 8d/3 = 768 |
| Parameters | 10,222,272 | 10,143,072 |

The SwiGLU hidden size is reduced to 8/3 × width, so its three weight matrices hold the same number of parameters as the GELU MLP's two. RoPE removes the learned position table (−73,728 parameters), so the modern model is slightly *smaller*.

**Controls.** Both models use the same data, tokenizer, optimizer, learning-rate schedule, batch size and number of steps (15,000 steps = 492M tokens). Each is trained with seeds 1, 2 and 3. A seed fixes both the starting weights and the order of training batches, so runs with the same seed see the same data in the same order.

**Result.**

| | Test loss | Perplexity | Bits per char |
|---|---:|---:|---:|
| Baseline (n=3) | 1.3253 ± 0.0016 | 3.763 ± 0.006 | 0.4834 ± 0.0006 |
| Modern (n=3) | 1.2952 ± 0.0012 | 3.652 ± 0.004 | 0.4724 ± 0.0005 |
| Difference | **−0.0301 (−2.3%)** | −0.111 (−3.0%) | −0.0110 |

Every modern run beats every baseline run. The seed-to-seed spread is about 0.0015, so a 0.030 gap is far outside run-to-run noise (Welch's t ≈ 26 with 3 seeds per group).

![Validation loss, 15k-step runs](figures/val_loss.png)

*Validation loss for all six runs. Faint lines are individual seeds; bold lines are the mean. Right: zoom on the second half of training. The modern model is ahead for the whole run, and the gap stays roughly constant.*

![Training loss, 15k-step runs](figures/train_loss.png)

*Training loss shows the same pattern, so the improvement is not just a validation-set effect.*

**Cost.** In these runs, the modern model was about 8% slower per step (≈411k vs. ≈446k tokens/s on average; 20.0 vs. 18.4 minutes per run), and it used 4.58 GB vs. 4.09 GB of peak GPU memory. The main suspect is the RoPE rotation, which is computed in float32 and isn't fused into the attention kernel. In the long runs the speed gap narrowed to about 2%.

**Not tested:** all three changes were tested together, so this experiment doesn't show how much each one contributes on its own. See [future work](#limitations-and-future-work).

## Longer training

Both architectures were also trained for 50,000 steps (1.64B tokens, about 3 passes over the training set), with everything else unchanged. The modern run is the final model used for sampling.

| | 15k steps (mean of 3 seeds) | 50k steps (1 run) | Improvement |
|---|---:|---:|---:|
| Baseline test loss | 1.3253 | 1.2467 | −0.079 |
| Modern test loss | 1.2952 | **1.2244** | −0.071 |
| Modern advantage | 0.030 | 0.022 | |

![Validation loss, 50k-step runs](figures/val_loss_final.png)

![Training loss, 50k-step runs](figures/train_loss_final.png)

Two observations:

- **The modern advantage holds, but shrinks a little with more training** (0.030 → 0.022). The long runs are single runs (seed 1337), but given the ~0.0015 seed spread at 15k steps, a 0.022 gap is very unlikely to be noise.
- **Neither model has stopped improving.** Validation loss is still falling near the end; the flattening at the very end is mostly the learning rate decaying to its minimum. There's no sign of overfitting: train and validation loss track each other, which is expected when a 10M-parameter model trains on 552M tokens.

## Sample stories

Generated by the final model (`final_modern_3ep`) with `sample.py` at the default settings (temperature 0.8, top-k 50). The example at the top of this README is a third story from the same session.

**No prompt** (the model chooses everything):

> Once upon a time, there was a big cat named Tom. Tom liked to play with his soft toy mouse. He would squeeze the toy all day long. One day, Tom saw a sign near his house. The sign said that a big toy box would open soon.
>
> Tom was very excited about the big toy box. He knew the box had a lock. He wanted to find the big toy box and open it. So, he found a key and put it in the lock. The lock opened, and the big toy box opened.
>
> Inside the box were lots of soft toys. There were cars, dolls, and even a little mouse. Tom played with the little mouse all day long. They had so much fun together. At the end of the day, Tom was very tired but happy. He knew that the key would keep the big toy box safe and open. And tomorrow, he would play with his new friends and the big toy box.

**Prompt: "An orange cat decided to"**

> **An orange cat decided to** wander around the park. He was so excited to explore and he ran towards the meadow. As he was wandering around, he heard a voice saying, "Hey! What are you doing?" It was a little girl.
>
> An orange cat jumped out from behind a tree. "It's just me!" said the little girl. "I'm wandering around the meadow. It's so much fun!"
>
> An excitedly exclaimed, "Can I join you?"
>
> The little girl smiled and said, "Sure! Come on!"
>
> The orange cat and the little girl wandered around the meadow together. They had so much fun.

**What the model does well, and where it slips.** Grammar, spelling and story structure are consistently good: stories have an opening, a goal or problem, dialogue in quotation marks, and a happy ending. The mistakes are mostly about keeping track of things over several sentences, which is typical for models this small:

- **Losing track of characters.** In the orange-cat story, the cat is introduced, then "jumps out from behind a tree" as if it were new, and a sentence loses its subject entirely ("An excitedly exclaimed").
- **Small logic slips.** The key "would keep the big toy box safe and open" at the same time; Tony says the spell and then "the magic word" as if they were two different things.
- **Repetition.** Phrases like "the big toy box" and "all you have to do is" come back more often than a human writer would use them.

## Model

A decoder-only transformer with pre-normalization and tied input/output embeddings.

| Setting | Value |
|---|---|
| Layers | 9 |
| Attention heads | 6 (48 dimensions each) |
| Model width | 288 |
| Context length | 256 tokens |
| Vocabulary | 4,096 (byte-level BPE) |
| Dropout | 0 |
| Weight tying | Input embedding shared with output layer |
| Attention | Causal, via `F.scaled_dot_product_attention` (FlashAttention on GPU) |
| Initialization | Normal(0, 0.02); residual projections scaled by 1/√(2 · n_layer) (GPT-2 style) |

The architecture variant is selected with `--arch`. Four presets are defined in `nanostory/model.py`: `baseline`, `rmsnorm`, `rope` and `modern`. Each adds one change to the previous one. Checkpoints store their configuration, so they load correctly whatever the defaults are.

## Data and tokenizer

**Data:** `TinyStoriesV2-GPT4`, the version of TinyStories in which every story was written by GPT-4. Stories are separated by an end-of-text token, which is also placed at the start of every story so the model can be asked for a story with no prompt at all.

| Split | Tokens | Use |
|---|---:|---|
| Train | 552,454,778 | training |
| Val (first half of the official validation file) | 2,788,876 | progress tracking and picking the checkpoint |
| Test (second half) | 2,788,697 | final reported numbers only |

The official validation file is split in half at a story boundary. The validation half guides decisions during training, which makes its numbers slightly optimistic; the test half is only used for the final evaluation.

**Tokenizer:** byte-level BPE (the GPT-2 method) with a 4,096-token vocabulary, trained on the training split with Hugging Face `tokenizers`. It averages about 3.96 characters per token on the test set. The token ids are stored as `uint16` binary files and read with `numpy.memmap`.

## Training setup

| Setting | 15k-step runs | 50k-step runs |
|---|---|---|
| Steps | 15,000 | 50,000 |
| Batch | 128 sequences × 256 tokens = 32,768 tokens per step | same |
| Tokens seen | 492M (0.89 epochs) | 1.64B (2.97 epochs) |
| Optimizer | AdamW, β = (0.9, 0.95), weight decay 0.1 (weight matrices only) | same |
| Learning rate | 500 warmup steps to 1e-3, cosine decay to 1e-4 | same |
| Gradient clipping | 1.0 | same |
| Precision | bf16 autocast, TF32 matmuls | same |
| Compilation | `torch.compile` | same |
| Seeds | 1, 2, 3 | 1337 |
| Wall-clock time | ~18–20 min per run | ~61 min per run |

Each training step reads 128 windows from random positions in the training data. Validation loss is measured on a fixed set of 50 batches, so the numbers are comparable across runs.

**Hardware and software:** NVIDIA GeForce RTX 5070 (12 GB), Python 3.12, PyTorch 2.11 (CUDA 12.8), Linux. Peak GPU memory was under 5 GB, and throughput was about 410k to 450k tokens/s.

## Evaluation method

`nanostory/evaluate.py` runs each checkpoint over the entire test split, cut into back-to-back 256-token windows, so every test token is predicted exactly once. It reports:

- **Test loss:** mean cross-entropy per token, in nats.
- **Perplexity:** e^loss, roughly the number of tokens the model is effectively choosing between at each step.
- **Bits per character:** total loss converted to bits and divided by the number of characters in the test text. Unlike loss and perplexity, this doesn't depend on the tokenizer, so it can be compared with models that use a different vocabulary.

The checkpoint with the lowest validation loss is saved for each run. In every run here that was the last step.

## Pretrained model

The trained models are attached to the [latest release](../../releases/latest), so you can generate stories without training anything.

| File | What it is | Size |
|---|---|---|
| `final_modern_3ep.pt` | final model (modern architecture, test loss 1.2244) | ~40 MB |
| `final_baseline_3ep.pt` | baseline architecture for comparison (test loss 1.2467) | ~40 MB |
| `tokenizer.json` | the BPE tokenizer both models use (required) | <1 MB |

Put the files here, relative to the repository root:

```
nanostory-10m/
├── checkpoints/
│   ├── final_modern_3ep.pt
│   └── final_baseline_3ep.pt   (optional)
└── data/
    └── tokenizer.json
```

Or download them straight into place:

```bash
git clone <repo-url> nanostory-10m
cd nanostory-10m
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # install PyTorch first, see below

RELEASE=https://github.com/<your-username>/nanostory-10m/releases/latest/download
mkdir -p checkpoints data
curl -L -o checkpoints/final_modern_3ep.pt   $RELEASE/final_modern_3ep.pt
curl -L -o checkpoints/final_baseline_3ep.pt $RELEASE/final_baseline_3ep.pt   # optional
curl -L -o data/tokenizer.json               $RELEASE/tokenizer.json

python sample.py                                  # chat with the final model
python sample.py --run final_baseline_3ep         # or the baseline
```

A GPU is not required for sampling; on a CPU it takes a few seconds per story.

## Reproducing the results

**Requirements:** Linux and an NVIDIA GPU with ~5 GB of memory. RTX 50-series (Blackwell) cards need a PyTorch build for CUDA 12.8 or newer.

```bash
git clone <repo-url> nanostory-10m
cd nanostory-10m
python -m venv .venv && source .venv/bin/activate

# Install PyTorch for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

**1. Data and tokenizer**

```bash
python download_data.py              # TinyStoriesV2-GPT4 into data/ (~2.2 GB)
python -m nanostory.tokenizer        # train the 4,096-token BPE tokenizer
python -m nanostory.prepare_data     # encode into data/train.bin and data/valid.bin
```

**2. Train**

```bash
bash train_baselines.sh              # baseline_s1..s3 (~1 hour)
bash train_moderns.sh                # modern_s1..s3 (~1 hour)

# long runs (~1 hour each)
python -m nanostory.train --run final_baseline_3ep --arch baseline --max_steps 50000 --eval_interval 1000
python -m nanostory.train --run final_modern_3ep   --arch modern   --max_steps 50000 --eval_interval 1000
```

Each run writes `runs/<run>/` (config with git commit and environment, loss logs, summary) and `checkpoints/<run>.pt`.

**3. Evaluate and plot**

```bash
python -m nanostory.evaluate baseline_s1 baseline_s2 baseline_s3 modern_s1 modern_s2 modern_s3 final_baseline_3ep final_modern_3ep
python -m nanostory.plot baseline_s1 baseline_s2 baseline_s3 modern_s1 modern_s2 modern_s3
```

**4. Generate stories**

```bash
python sample.py                          # interactive: type a story opening, or Enter for a random story
python sample.py --run final_baseline_3ep --temperature 1.0
```

## Repository layout

```
nanostory/
  tokenizer.py      BPE tokenizer training
  prepare_data.py   encode the dataset into uint16 token files
  model.py          transformer: baseline and modern variants
  train.py          training loop, logging, checkpoints
  evaluate.py       test loss, perplexity, bits per character
  plot.py           loss-curve figures
download_data.py    fetch TinyStoriesV2-GPT4
sample.py           interactive story generation
train_baselines.sh  train the baseline with 3 seeds
train_moderns.sh    train the modern model with 3 seeds
runs/               per-run configs, loss logs and summaries
results/            test-set results (test_results.csv)
figures/            loss curves used in this README
```

Downloaded data and model checkpoints are not stored in the repository; the trained models are attached to the [releases](../../releases) instead.

## Limitations and future work

- **Contributions of each component are untested.** RMSNorm, RoPE and SwiGLU were only tested together. The `rmsnorm` and `rope` presets are already in the code, so measuring each change on its own takes two more 20-minute runs.
- **The learning rate was not tuned separately for each architecture.** Both use the same settings; tuning each one could change the size of the gap.
- **The long runs use one seed each.** The seed spread at 15k steps suggests the 0.022 gap is real, but this wasn't measured directly at 50k steps.
- **Speed:** the RoPE rotation could be fused into the attention kernel or computed in bf16 to remove most of the ~8% slowdown.
- **Context length:** 256 tokens covers most stories, but long ones are cut off.
- **Story quality isn't measured directly.** Loss shows how well the model predicts text, not how good its stories are. The TinyStories paper had GPT-4 grade stories on grammar, creativity and consistency, which would be a natural next step.
- **No instruction following.** This is a base model: it continues text but can't be asked for a topic. The companion dataset TinyStoriesInstruct (word, feature and summary prompts) could be used to fine-tune it for that.

## References

- R. Eldan, Y. Li. *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* 2023. [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- A. Radford et al. *Language Models are Unsupervised Multitask Learners* (GPT-2). 2019.
- J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- B. Zhang, R. Sennrich. *Root Mean Square Layer Normalization.* 2019. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- N. Shazeer. *GLU Variants Improve Transformer.* 2020. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- H. Touvron et al. *LLaMA: Open and Efficient Foundation Language Models.* 2023. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
- A. Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and [llama2.c](https://github.com/karpathy/llama2.c), which inspired the structure of this project.

## License

See [LICENSE](LICENSE).