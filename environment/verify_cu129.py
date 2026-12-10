"""Validate the separate CUDA 12.9 runtime; serving is a separate check."""
import argparse
import importlib
from importlib.metadata import version
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmcache", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("This profile requires Python 3.12")
    expected = {"torch": "2.13.0+cu129", "vllm": "0.30.0+cu129",
                "flashinfer-python": "0.6.18.post1", "numpy": "2.2.6",
                "zstandard": "0.25.0"}
    if args.lmcache:
        expected["lmcache"] = "0.5.5"
    for name, wanted in expected.items():
        actual = version(name)
        if actual != wanted:
            raise RuntimeError(f"Expected {name}=={wanted}, got {actual}")
        print(f"{name}=={actual}", flush=True)
    import torch
    if torch.version.cuda != "12.9" or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA 12.9 GPU required; build={torch.version.cuda}")
    x = torch.ones((16, 16), device="cuda", dtype=torch.float16)
    y = x @ x
    torch.cuda.synchronize()
    if y[0, 0].item() != 16:
        raise RuntimeError("CUDA FP16 matrix multiplication failed")
    modules = ["vllm._C_stable_libtorch", "flashinfer", "zstandard"]
    if args.lmcache:
        modules += ["lmcache.cuda_ops", "lmcache.lmcache_native",
                    "lmcache.integration.vllm.lmcache_mp_connector"]
    for name in modules:
        importlib.import_module(name)
        print(f"Import OK: {name}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print("Runtime checks passed; generation and KV restoration need separate acceptance.")


if __name__ == "__main__":
    main()
