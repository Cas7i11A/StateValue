"""Fetch the pinned Qwen2.5-1.5B-Instruct snapshot into $HF_HOME and verify the weights.

The checkpoint is downloaded in parallel byte ranges, then checked against the
recorded size and SHA-256 before it is moved into the Hugging Face cache layout.
Run it on node-local storage: the home file system's file-count quota does not
fit the full Hugging Face cache.
"""
import concurrent.futures
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

REPO = "Qwen/Qwen2.5-1.5B-Instruct"
WEIGHTS_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
WEIGHTS_BYTES = 3087467144
METADATA = ("config.json", "generation_config.json", "merges.txt", "tokenizer.json",
            "tokenizer_config.json", "vocab.json")
CHUNK = 160 * 2**20


def main():
    revision = os.environ["STATEVALUE_MODEL_REVISION"]
    home = Path(os.environ["HF_HOME"])
    snapshot = home / "hub" / f"models--{REPO.replace('/', '--')}" / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{REPO}/resolve/{revision}"
    parts = home / "range-parts"
    parts.mkdir(exist_ok=True)

    def curl(url, path, *extra):
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "240", *extra,
                        "-o", str(path), url], check=True)

    def metadata(name):
        if not (snapshot / name).exists():
            curl(f"{base}/{name}", snapshot / name)

    def fetch(start):
        stop = min(start + CHUNK, WEIGHTS_BYTES) - 1
        part = parts / f"{start:012}.part"
        if not part.exists() or part.stat().st_size != stop - start + 1:
            curl(f"{base}/model.safetensors", part, "--range", f"{start}-{stop}")
        return part

    target = snapshot / "model.safetensors"
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(metadata, METADATA))
        if not target.exists():
            staged = parts / "complete.safetensors"
            with staged.open("wb") as output:
                for part in pool.map(fetch, range(0, WEIGHTS_BYTES, CHUNK)):
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, output, 8 * 2**20)
            with staged.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if staged.stat().st_size != WEIGHTS_BYTES or digest != WEIGHTS_SHA256:
                raise RuntimeError("Checkpoint size or digest does not match the pinned weights")
            staged.replace(target)
    shutil.rmtree(parts, ignore_errors=True)
    print(f"Verified pinned model at {target}", flush=True)


if __name__ == "__main__":
    main()
