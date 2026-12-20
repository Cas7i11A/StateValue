"""Copy the frozen 1.5B probe plan for another Qwen2.5 model: same token IDs, new model fields.

Usage: python make_plan.py BASE_PLAN MODEL REVISION OUTPUT   (HF_HOME must hold the snapshot)
Prints the GPU KV bytes that give the same token capacity as the 1.5B profile (9,360 tokens).
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transformers import AutoConfig, AutoTokenizer  # noqa: E402
from statevalue.baselines.workload import digest  # noqa: E402

BASE_CAPACITY_TOKENS = 9360


def main():
    base_path, model, revision, output = sys.argv[1:5]
    plan = json.loads(Path(base_path).read_text())
    config = AutoConfig.from_pretrained(model, revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
    vocab = tokenizer.get_vocab()
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * 2
    vocab_digest = digest(vocab)
    largest = max(t for tokens in plan["prompts"].values() for t in tokens)
    if largest >= len(vocab):
        raise SystemExit(f"Token ID {largest} is outside the {model} vocabulary")
    base_model = plan["model"]
    plan["model"] = dict(name=model, revision=revision, dtype="half", tensor_parallel_size=1,
                         kv_bytes_per_token=bytes_per_token, tokenizer_vocab_sha256=vocab_digest,
                         derived_from=dict(name=base_model["name"], revision=base_model["revision"],
                                           tokenizer_matches=vocab_digest == base_model["tokenizer_vocab_sha256"]))
    Path(output).write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    gpu_bytes = math.ceil(BASE_CAPACITY_TOKENS * bytes_per_token / 2**20) * 2**20
    print(json.dumps(dict(model=model, kv_bytes_per_token=bytes_per_token, gpu_kv_bytes=gpu_bytes,
                          tokenizer_matches_base=vocab_digest == base_model["tokenizer_vocab_sha256"])), file=sys.stderr)
    print(gpu_bytes)


if __name__ == "__main__":
    main()
