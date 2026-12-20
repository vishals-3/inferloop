"""LLM inference scheduler simulator.

Models the core scheduling problem of engines like vLLM without a GPU:
requests arrive with a prompt length and an output length; each engine
step has a token budget. Prefill processes prompt tokens, decode emits
one token per running sequence per step. KV cache is a pool of fixed
size blocks (paged), shared prefixes reuse blocks, and when blocks run
out the newest sequence is preempted (recompute) instead of OOMing.
Time is simulated in steps; metrics are therefore comparable across
policies, not wall-clock claims.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass, field

@dataclass
class Request:
    id: int
    prompt_tokens: int
    output_tokens: int
    arrival_step: int = 0
    priority: int = 0            # lower = sooner
    prefix_id: str = ""          # shared-prefix group (system prompt etc.)
    # runtime state
    prefilled: int = 0
    decoded: int = 0
    blocks: list[int] = field(default_factory=list)
    first_token_step: int | None = None
    finish_step: int | None = None
    preemptions: int = 0

    @property
    def done(self): return self.decoded >= self.output_tokens
    @property
    def total_tokens(self): return self.prompt_tokens + self.decoded

class BlockPool:
    """Paged KV cache: fixed-size blocks, prefix sharing by content hash."""
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.block_size = block_size
        self.free = list(range(num_blocks))
        self.refcount: dict[int, int] = {}
        self.prefix_index: dict[str, int] = {}   # prefix hash -> block
        self.peak_used = 0
        self.total = num_blocks

    @property
    def used(self): return self.total - len(self.free)

    def blocks_needed(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def allocate(self, req: Request, tokens: int | None = None) -> bool:
        """Ensure req has blocks for `tokens` tokens (default current total+1)."""
        need = self.blocks_needed(tokens if tokens is not None else req.total_tokens + 1)
        while len(req.blocks) < need:
            # first block may be a shared prefix block
            if not req.blocks and req.prefix_id:
                h = hashlib.sha256(req.prefix_id.encode()).hexdigest()
                shared = self.prefix_index.get(h)
                if shared is not None:
                    self.refcount[shared] += 1
                    req.blocks.append(shared)
                    continue
                if not self.free: return False
                b = self.free.pop()
                self.prefix_index[h] = b
                self.refcount[b] = 1
                req.blocks.append(b)
                continue
            if not self.free: return False
            b = self.free.pop()
            self.refcount[b] = 1
            req.blocks.append(b)
        self.peak_used = max(self.peak_used, self.used)
        return True

    def free_request(self, req: Request):
        for b in req.blocks:
            self.refcount[b] -= 1
            if self.refcount[b] == 0:
                del self.refcount[b]
                self.free.append(b)
                # drop prefix index entries pointing at freed blocks
                for h, blk in list(self.prefix_index.items()):
                    if blk == b: del self.prefix_index[h]
        req.blocks = []

@dataclass
class Metrics:
    requests: int; steps: int; output_tokens: int
    mean_ttft_steps: float; mean_latency_steps: float
    throughput_tok_per_step: float; preemptions: int; peak_kv_blocks: int

class Scheduler:
    """Continuous batching: every step, decodes first, then chunked
    prefill fills the remaining token budget; finished sequences leave
    immediately and waiting ones are admitted if blocks allow."""
    def __init__(self, token_budget=512, max_seqs=32, kv_blocks=256,
                 block_size=16, policy="fcfs"):
        self.token_budget = token_budget
        self.max_seqs = max_seqs
        self.pool = BlockPool(kv_blocks, block_size)
        self.policy = policy

    def run(self, requests: list[Request], max_steps=100000) -> Metrics:
        waiting = sorted(requests, key=lambda r: (r.arrival_step, r.id))
        running: list[Request] = []
        step = 0
        pending = list(waiting)
        while (pending or running) and step < max_steps:
            # admit arrivals
            arrived = [r for r in pending if r.arrival_step <= step]
            # scheduling order
            if self.policy == "priority":
                arrived.sort(key=lambda r: (r.priority, r.arrival_step, r.id))
            budget = self.token_budget
            # 1) decodes for running, fully-prefilled sequences
            for req in list(running):
                if budget <= 0: break
                if req.prefilled < req.prompt_tokens: continue
                if not self.pool.allocate(req):
                    self._preempt(req, running, pending)
                    continue
                req.decoded += 1; budget -= 1
                if req.first_token_step is None: req.first_token_step = step
            # 2) chunked prefill: running partial prefills, then admissions
            candidates = [r for r in running if r.prefilled < r.prompt_tokens] + \
                         [r for r in arrived if r not in running]
            for req in candidates:
                if budget <= 0: break
                if req not in running and len(running) >= self.max_seqs: break
                if req not in running:
                    # Reserve worst-case KV (prompt+output) before admission.
                    # Without this, admitted sequences thrash: each decode
                    # step preempts another and nobody finishes.
                    reserve = self.pool.blocks_needed(req.prompt_tokens + req.output_tokens)
                    if len(self.pool.free) < reserve and running:
                        continue
                chunk = min(budget, req.prompt_tokens - req.prefilled)
                if not self.pool.allocate(req, req.prefilled + chunk + req.decoded):
                    # Admission control: waiting requests do not evict
                    # running ones; they wait for blocks to free up.
                    # A running sequence that cannot grow preempts the
                    # newest other running sequence instead of OOMing.
                    if req in running:
                        others = [r for r in running if r is not req]
                        if others:
                            self._preempt(max(others, key=lambda r: r.id), running, pending)
                    continue
                req.prefilled += chunk; budget -= chunk
                if req not in running:
                    running.append(req)
                    if req in pending: pending.remove(req)
            # 3) retire finished
            for req in list(running):
                if req.done:
                    req.finish_step = step
                    self.pool.free_request(req)
                    running.remove(req)
            step += 1
        done = [r for r in requests if r.finish_step is not None]
        ttfts = [r.first_token_step - r.arrival_step for r in done]
        lats = [r.finish_step - r.arrival_step for r in done]
        out = sum(r.output_tokens for r in done)
        return Metrics(
            requests=len(done), steps=step, output_tokens=out,
            mean_ttft_steps=sum(ttfts)/len(ttfts) if ttfts else 0,
            mean_latency_steps=sum(lats)/len(lats) if lats else 0,
            throughput_tok_per_step=out/step if step else 0,
            preemptions=sum(r.preemptions for r in requests),
            peak_kv_blocks=self.pool.peak_used)

    def _preempt(self, req, running, pending):
        # recompute-style preemption: drop KV, re-prefill later
        self.pool.free_request(req)
        req.prefilled = 0; req.decoded = 0; req.first_token_step = None
        req.preemptions += 1
        if req in running: running.remove(req)
        req.arrival_step = 0
        pending.insert(0, req)

def static_batching_baseline(requests, token_budget=512, kv_blocks=256):
    """Naive baseline: run requests one batch at a time, each batch waits
    for its slowest member (padding waste), no admission mid-batch."""
    import copy
    reqs = [copy.deepcopy(r) for r in requests]
    step = 0; batch_size = 8
    for i in range(0, len(reqs), batch_size):
        batch = reqs[i:i+batch_size]
        prefill = sum(r.prompt_tokens for r in batch)
        step += -(-prefill // token_budget)
        decode_steps = max(r.output_tokens for r in batch)
        for r in batch:
            r.first_token_step = step
            r.finish_step = step + decode_steps
            r.decoded = r.output_tokens
        step += decode_steps
    ttfts = [r.first_token_step - r.arrival_step for r in reqs]
    lats = [r.finish_step - r.arrival_step for r in reqs]
    out = sum(r.output_tokens for r in reqs)
    return Metrics(len(reqs), step, out, sum(ttfts)/len(ttfts),
                   sum(lats)/len(lats), out/step if step else 0, 0, 0)
