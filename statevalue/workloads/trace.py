"""Read FreeInference raw session JSONL and convert sessions into tool-chain segments."""
from contextlib import contextmanager
import gzip
import hashlib
import io
import math
from pathlib import Path


def number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def open_trace(path):
    if path.suffix == ".zst":
        try:
            import zstandard
        except ImportError as exc:
            raise ValueError("For .zst input install zstandard, or decompress to JSONL first") from exc
        with path.open("rb") as raw:
            with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
                with io.TextIOWrapper(reader, encoding="utf-8") as text:
                    yield text
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            yield stream


def convert_session(session, allow_tool_batches=False):
    if not isinstance(session, dict):
        raise ValueError("invalid_session")
    requests = session.get("requests")
    if not isinstance(requests, list) or len(requests) < 2:
        raise ValueError("too_few_requests")
    if not session.get("session_id") or not session.get("week"):
        raise ValueError("missing_session_identity")
    steps = []
    previous = None
    for index, request in enumerate(requests):
        if not isinstance(request, dict):
            raise ValueError("invalid_request")
        start, end = request.get("start_ms"), request.get("end_ms")
        if not number(start) or not number(end) or end < start:
            raise ValueError("invalid_timestamps")
        tools = request.get("tool_calls", [])
        if not isinstance(tools, list) or any(not isinstance(t, dict) for t in tools):
            raise ValueError("invalid_tools")
        if any(t.get("subagent") is not None for t in tools):
            raise ValueError("subagent")
        # Gap replay treats a batch as one observed wait, not independent tools.
        if len(tools) > 1 and not allow_tool_batches:
            raise ValueError("parallel_tools")
        source_step = request.get("step")
        if (not isinstance(source_step, int) or isinstance(source_step, bool)
                or source_step < 0 or (previous is not None
                                      and source_step != previous["step"] + 1)):
            raise ValueError("nonsequential_steps")
        if previous is not None:
            if start < previous["end_ms"]:
                raise ValueError("overlapping_requests")
            if (request.get("step_trigger") != "tool"
                    or request.get("turn_index") != requests[0].get("turn_index")
                    or not previous.get("tool_calls")
                    or (not allow_tool_batches and len(previous["tool_calls"]) != 1)):
                raise ValueError("not_serial_tool_chain")
            if (request.get("model"), request.get("provider")) != (
                    previous.get("model"), previous.get("provider")):
                raise ValueError("model_or_provider_change")
            steps[-1]["gap_after_s"] = (start - previous["end_ms"]) / 1000
        categories = [tool.get("category") for tool in tools]
        steps.append(dict(source_step=source_step, gap_after_s=None,
                          tool_category=("multiple" if len(tools) > 1 else
                                         categories[0] if tools else None),
                          tool_categories=categories, tool_count=len(tools)))
        previous = request
    return dict(session_id=f"{session['week']}:{session['session_id']}",
                source_start_ms=requests[0]["start_ms"], steps=steps)


def extract_segments(session, excluded_transitions):
    """Keep maximal compatible runs; never connect across a rejected transition."""
    if not isinstance(session, dict):
        raise ValueError("invalid_session")
    requests = session.get("requests")
    if not isinstance(requests, list) or len(requests) < 2:
        raise ValueError("too_few_requests")
    if not session.get("session_id") or not session.get("week"):
        raise ValueError("missing_session_identity")
    segments, run = [], []

    def finish():
        if len(run) < 2:
            return
        segment = convert_session(dict(session, requests=run), allow_tool_batches=True)
        segment["source_session_id"] = segment["session_id"]
        segment["session_id"] += f":steps-{run[0]['step']}-{run[-1]['step']}"
        segments.append(segment)

    for left, right in zip(requests, requests[1:]):
        try:
            convert_session(dict(session, requests=[left, right]), allow_tool_batches=True)
        except ValueError as exc:
            excluded_transitions[str(exc)] += 1
            finish()
            run = []
        else:
            if not run:
                run = [left]
            run.append(right)
    finish()
    return segments
