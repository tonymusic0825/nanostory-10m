"""Chat-style story generator: type the start of a story, get the rest.

Run from the repo root:
    python sample.py
    python sample.py --run baseline_s1 --temperature 1.0
"""
import argparse

import torch

from nanostory.evaluate import load_model
from nanostory.tokenizer import EOT, load_tokenizer


def write_story(model, tokenizer, eot_id, prompt, args):
    ids = [eot_id] + tokenizer.encode(prompt).ids
    start = torch.tensor([ids], device=args.device)
    out = model.generate(
        start, args.max_tokens,
        temperature=args.temperature, top_k=args.top_k, stop_token=eot_id,
    )
    story = out[0, 1:].tolist()  # drop the starting EOT
    if eot_id in story:          # cut at the end-of-story token
        story = story[: story.index(eot_id)]
    return tokenizer.decode(story)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="final_modern_3ep", help="checkpoint name in checkpoints/")
    parser.add_argument("--max_tokens", type=int, default=400, help="max new tokens per story")
    parser.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = wilder")
    parser.add_argument("--top_k", type=int, default=50, help="only pick from the k most likely tokens")
    parser.add_argument("--seed", type=int, default=None, help="set for repeatable output")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    print(f"loading {args.run} ...")
    model, _ = load_model(args.run, args.device)
    tokenizer = load_tokenizer()
    eot_id = tokenizer.token_to_id(EOT)
    print("Type the start of a story, or press Enter for a random one. Type 'quit' to exit.")

    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt): 
            print()
            break
        if prompt.lower() in ("quit", "exit", "q"):
            break
        print()
        print(write_story(model, tokenizer, eot_id, prompt, args))


if __name__ == "__main__":
    main()