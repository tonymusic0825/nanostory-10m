"""Train a byte-level BPE tokenizer on TinyStoriers.

Run from the repo root:
    python -m nanostory.tokenizer
"""

from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers 

DATA_DIR = Path("data")
TRAIN_FILE = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"
TOKENIZER_PATH = DATA_DIR / "tokenizer.json"

VOCAB_SIZE = 4096
EOT = "<|endoftext|>" 

def load_stories(path):
    text = path.read_text(encoding="utf-8")
    stories = (s.strip() for s in text.split(EOT))
    return [s for s in stories if s]

def load_tokenizer(path=TOKENIZER_PATH):
    return Tokenizer.from_file(str(path))

def train_tokenizer(stories, vocab_size=VOCAB_SIZE):
    tokenizer = Tokenizer(models.BPE())
 
    # Split text into word-like chunks before BPE, so merges never cross
    # word boundaries (" cat" and "." stay separate). Spaces are kept and
    # attached to the start of the following word.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
 
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],  # gets id 0 and is never split or merged
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
 
    def batches(batch_size=10_000):
        for i in range(0, len(stories), batch_size):
            yield stories[i : i + batch_size]
 
    tokenizer.train_from_iterator(batches(), trainer=trainer, length=len(stories))

    return tokenizer

def print_sanity(tokenizer):
    sample = "Once upon a time, there was a little girl named Lily."
    ids = tokenizer.encode(sample).ids
    pieces = [tokenizer.decode([i]) for i in ids]
    print(f"\nSample:  {sample}")
    print(f"Tokens:  {len(ids)} (vs {len(sample)} characters)")
    print(f"Pieces:  {pieces}")
    print(f"IDs:     {ids}")
    print(f"Decoded: {tokenizer.decode(ids)}")
    assert tokenizer.decode(ids) == sample, "round trip failed!"
    print(f"\nEOT token id: {tokenizer.token_to_id(EOT)}")

def main():
    print(f"Reading {TRAIN_FILE} ...")
    stories = load_stories(TRAIN_FILE)
    print(f"{len(stories):,} stories. Training BPE with vocab size {VOCAB_SIZE} ...")
 
    tokenizer = train_tokenizer(stories)
    tokenizer.save(str(TOKENIZER_PATH))
    print(f"Saved tokenizer to {TOKENIZER_PATH}")
 
    # Quick sanity check
    print_sanity(tokenizer=tokenizer)
 
 
if __name__ == "__main__":
    main()