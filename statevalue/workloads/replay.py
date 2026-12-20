"""Streaming OpenAI-compatible requests and small statistics helpers (stdlib only)."""
import json
import math
import statistics
import time
import urllib.error
import urllib.request


def percentile(values, quantile):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * quantile
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def stream_request(url, model, messages, max_tokens, socket_timeout, *,
                   prompt_token_ids=None, seed=None, fixed_output=False):
    payload = dict(model=model, messages=messages, temperature=0,
                   max_tokens=max_tokens, stream=True,
                   stream_options={"include_usage": True})
    endpoint = "/v1/chat/completions"
    if prompt_token_ids is not None:
        payload.pop("messages")
        payload["prompt"] = prompt_token_ids
        endpoint = "/v1/completions"
    if seed is not None:
        payload["seed"] = seed
    if fixed_output:
        payload.update(min_tokens=max_tokens, ignore_eos=True)
    req = urllib.request.Request(url + endpoint,
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first_text = None
    parts, usage, finish, request_id, done = [], {}, None, None, False
    with urllib.request.urlopen(req, timeout=socket_timeout) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            request_id = chunk.get("id", request_id)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                content = choice.get("text") if prompt_token_ids is not None else choice.get("delta", {}).get("content")
                if content:
                    if first_text is None:
                        first_text = time.perf_counter() - start
                    parts.append(content)
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
    elapsed = time.perf_counter() - start
    if not done or finish is None:
        raise RuntimeError("Incomplete SSE response: missing [DONE] or finish_reason")
    return dict(request_id=request_id, request_latency_s=elapsed,
                ttft_s=first_text, finish_reason=finish, usage=usage,
                output_text="".join(parts))
