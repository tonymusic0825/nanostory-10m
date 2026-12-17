"""Encode TinyStories into token ids and save them as binary files.

Run from the repo root (after training the tokenizer):
    python -m nanostory.prepare

Output:
    data/train.bin, data/valid.bin  -- flat arrays of uint16 token ids
"""
import numpy as np
from tqdm import tqdm

from nanostory.tokenizer import DATA_DIR, EOT, load_stories, load_tokenizer

SPLITS = {
    "train": DATA_DIR / "TinyStoriesV2-GPT4-train.txt",
    "valid": DATA_DIR / "TinyStoriesV2-GPT4-valid.txt",
}
CHUNK = 20_000 # Change batch to whatever you like


def encode_split(tokenizer, stories, eot_id):
    """Return one long uint16 array: [EOT] story1 [EOT] story2 ...

    The EOT before each story acts as a "new story starts here" marker.
    Later, we can sample from the model by giving it just [EOT].
    """
    parts = []
    for i in tqdm(range(0, len(stories), CHUNK), unit="chunk"):
        encodings = tokenizer.encode_batch(stories[i : i + CHUNK])
        ids = []
        for enc in encodings:
            ids.append(eot_id)
            ids.extend(enc.ids)
        parts.append(np.array(ids, dtype=np.uint16))
    return np.concatenate(parts)


def main():
    tokenizer = load_tokenizer()
    eot_id = tokenizer.token_to_id(EOT)
    assert tokenizer.get_vocab_size() < 2**16

    for split, path in SPLITS.items():
        print(f"\n[{split}] reading {path} ...")
        stories = load_stories(path)
        tokens = encode_split(tokenizer, stories, eot_id)

        out = DATA_DIR / f"{split}.bin"
        tokens.tofile(out)

        chars = sum(len(s) for s in stories)
        print(f"[{split}] {len(stories):,} stories -> {len(tokens):,} tokens")
        print(f"[{split}] {chars / len(tokens):.2f} characters per token")
        print(f"[{split}] saved {out} ({out.stat().st_size / 1e6:,.0f} MB)")


if __name__ == "__main__":
    main()