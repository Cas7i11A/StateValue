"""Block-level replay of the live vLLM 0.30 prefix cache, for screening policies offline.

It mirrors what the live runner does with one serial engine:

* Each arm starts from a cold cache with ``num_blocks - 1`` free blocks (vLLM
  reserves one null block).
* A request for context ``c`` with a ``P``-block prefix needs ``P`` prompt
  blocks on its first turn and ``P + 1`` (one 16-token suffix block) on later
  turns. With the CPU tier, a return that restores part of its prefix
  allocates the restored blocks first and the suffix block in a second call. The GPU hit is the longest run of ``c``'s prefix blocks still cached,
  starting at block 0. After the prompt, decoding 32 tokens allocates two more
  blocks, one at a time; the first fills and gets a hash, the second holds 15
  tokens and stays uncached.
* ``BlockPool.free_blocks`` receives the request's blocks tail first. Uncached
  blocks go to the front of the free queue and cached blocks to the back, in
  that order. Allocation pops from the front and evicts any hash it pops.
* A scored policy runs only when an allocation must evict a cached block. It
  stable-sorts the whole free queue (uncached first, then ascending score,
  with blocks of untracked owners at score 0) and the new order persists.

Placement in the live replay depends only on these rules and the scores, not
on timing, so a faithful replay reproduces every allocation's victims.
"""
from dataclasses import dataclass, field
import math

BLOCK_TOKENS = 16


@dataclass
class Block:
    block_id: int
    key: tuple = None      # hash identity; None for an uncached block
    owner: str = None      # context that owns a cached prefix block


@dataclass
class Context:
    key: str
    prefix_blocks: int
    tool_type: str
    idle_since: float = None
    cpu_copy: bool = False
    extra: dict = field(default_factory=dict)   # per-policy state (oracle labels, history)


class BlockReplay:
    """One arm of one cohort. ``scorer(now, contexts)`` returns {context: score}
    (lower is evicted first) or None to keep the native LRU order."""

    def __init__(self, num_blocks, contexts, scorer=None, *, cpu_tier=True):
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free = list(range(1, num_blocks))           # block 0 is vLLM's null block
        self.cached = {}                                 # key -> block id
        self.contexts = contexts
        self.scorer = scorer
        self.cpu_tier = cpu_tier
        self.records = []

    # vLLM BlockPool --------------------------------------------------------
    def allocate(self, count, now):
        uncached = sum(self.blocks[b].key is None for b in self.free)
        reordered = False
        if self.scorer is not None and count > uncached:
            scores = self.scorer(now, self.contexts)
            if scores is not None:
                def rank(b):
                    block = self.blocks[b]
                    return -math.inf if block.key is None else scores.get(block.owner, 0.0)
                order = sorted(self.free, key=rank)
                reordered = order != self.free
                self.free = order
        if count > len(self.free):
            raise RuntimeError("Out of KV blocks")
        taken, self.free = self.free[:count], self.free[count:]
        selected = []
        for b in taken:
            block = self.blocks[b]
            selected.append((block.owner if block.key is not None else None, block.key is not None))
            if block.key is not None:
                del self.cached[block.key]
                block.key = block.owner = None
        self.records.append(dict(count=count, reordered=reordered, selected=selected))
        return taken

    def release(self, ids):
        front, back = [], []
        for b in reversed(ids):
            (front if self.blocks[b].key is None else back).append(b)
        self.free = front + self.free + back

    def assign(self, b, key):
        self.blocks[b].key = key
        self.cached[key] = b

    # One request -----------------------------------------------------------
    def request(self, context_key, turn, label, now, tool_type_after=None):
        c = self.contexts[context_key]
        prompt_blocks = c.prefix_blocks + (1 if turn else 0)
        hit = 0
        if turn:
            while hit < c.prefix_blocks and ("p", context_key, hit) in self.cached:
                hit += 1
        held = [self.cached[("p", context_key, i)] for i in range(hit)]
        for b in held:                                   # BlockPool.touch
            self.free.remove(b)
        if turn and self.cpu_tier and hit < c.prefix_blocks:
            # LMCache loads the missing prefix first; vLLM allocates those
            # blocks, then the suffix block in the next scheduling step.
            new = self.allocate(c.prefix_blocks - hit, now)
            new += self.allocate(prompt_blocks - c.prefix_blocks, now)
        else:
            new = self.allocate(prompt_blocks - hit, now)
        for offset, b in enumerate(new):
            index = hit + offset
            self.assign(b, ("p", context_key, index) if index < c.prefix_blocks else ("x", label, "suffix"))
        held += new
        first = self.allocate(1, now)[0]
        held.append(first)
        self.assign(first, ("x", label, "decode"))       # fills during decode
        held.append(self.allocate(1, now)[0])            # 15 tokens, never hashed
        # LivePriority.finish: own the prefix blocks, then free tail first.
        for i in range(c.prefix_blocks):
            self.blocks[held[i]].owner = context_key
        if tool_type_after is not None:
            c.tool_type = tool_type_after
        c.idle_since = now
        if turn == 0 and self.cpu_tier:
            c.cpu_copy = True
        self.release(held)
        return dict(gpu_hit_tokens=hit * BLOCK_TOKENS, prefix_tokens=c.prefix_blocks * BLOCK_TOKENS)


def replay(workload, scorer=None, *, num_blocks=585, cpu_tier=True, before_request=None):
    """Replay one cohort; ``before_request(position, event, contexts)`` may set
    per-request policy state (for example oracle labels) like the live runner."""
    contexts = {k: Context(k, len(v["tokens"]) // BLOCK_TOKENS, v["tool_type"])
                for k, v in workload["contexts"].items()}
    sim = BlockReplay(num_blocks, contexts, scorer, cpu_tier=cpu_tier)
    results = []
    for position, event in enumerate(workload["events"]):
        if before_request is not None:
            before_request(position, event, contexts)
        result = sim.request(event["context"], event["turn"], position, event["order_time_s"],
                             event.get("tool_type_after"))
        results.append(dict(result, position=position, context=event["context"], turn=event["turn"]))
    return results, sim.records
