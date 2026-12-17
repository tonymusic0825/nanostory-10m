"""Download TinyStoriesV2 using hf"""
from pathlib import Path
from huggingface_hub import hf_hub_download

# Note data/ is the default assumed directory
DATA_DIR = Path("data")
FILES = [
    "TinyStoriesV2-GPT4-train.txt",
    "TinyStoriesV2-GPT4-valid.txt",
]

def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name in FILES:
        path = hf_hub_download(
            repo_id="roneneldan/TinyStories",
            repo_type="dataset",
            filename=name,
            local_dir=DATA_DIR,
        )
        size_mb = Path(path).stat().st_size / 1e6
        print(f"{name}: {size_mb:,.0f} MB -> {path}")


if __name__ == "__main__":
    main()