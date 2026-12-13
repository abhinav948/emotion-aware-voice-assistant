"""Fetch the free local models into agent/models/.  Run once:  python download_models.py

- Piper voice (en_US-lessac-medium, ~60 MB) from the rhasspy/piper-voices Hugging Face repo
- faster-whisper base.en is downloaded automatically by faster-whisper on first use (~150 MB)
- The LLM is pulled by Ollama:  ollama pull llama3.2:3b
"""
import sys
from pathlib import Path

from local_models import MODELS_DIR

BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"
FILES = ["en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"]


def main() -> int:
    import httpx

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = Path(MODELS_DIR) / name
        if dest.exists():
            print("have", name)
            continue
        print("downloading", name)
        with httpx.stream("GET", BASE + name, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    print("done ->", MODELS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
