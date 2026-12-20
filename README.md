# inferloop

[![CI](https://github.com/vishals3/inferloop/actions/workflows/ci.yml/badge.svg)](https://github.com/vishals3/inferloop/actions/workflows/ci.yml)

An LLM inference scheduler simulator in Python: continuous batching,
chunked prefill, a paged KV-cache block allocator with prefix sharing,
admission control, and recompute-style preemption — the scheduling core
of engines like vLLM, modeled without a GPU so policies can be tested
and compared deterministically.

## Why

Serving LLMs well is mostly a scheduling and memory problem: prompts
and outputs have wildly different lengths, KV cache fragments, and a
naive batch waits for its slowest member. This project implements the
mechanisms production engines use and measures them against a static
batching baseline on the same workload.

## Design

```mermaid
flowchart LR
  A[Requests arrive] --> B[Admission control<br/>reserve prompt+output KV]
  B --> C[Scheduler step<br/>token budget]
  C --> D[Decodes first<br/>1 tok/running seq]
  C --> E[Chunked prefill<br/>fills remaining budget]
  D --> F[Paged KV block pool<br/>prefix sharing, refcounts]
  E --> F
  F -->|out of blocks| G[Preempt newest<br/>recompute later]
```

- **Continuous batching:** finished sequences leave immediately;
  waiting ones are admitted mid-flight.
- **Chunked prefill:** long prompts split across steps so they cannot
  stall in-flight decodes.
- **Paged KV cache:** fixed 16-token blocks, per-request block lists,
  shared-prefix blocks refcounted across requests.
- **Admission control:** a request is admitted only if worst-case KV
  (prompt + output) fits. Without this I measured preemption thrash —
  thousands of preemptions, almost nothing finishing. With it: 29.
- **Preemption:** recompute-style; newest sequence drops its KV and
  re-prefills later instead of OOMing.
- **Policies:** FCFS and priority scheduling.

## Measured (simulated steps, same 64-request workload, seed 7)

```
continuous steps=1019 tok/step=8.28 mean TTFT=243 steps mean latency=373 steps preemptions=29 peak KV blocks=256
static     steps=1764 tok/step=4.78 mean TTFT=728 steps mean latency=944 steps
```

Continuous batching: **1.7x throughput, 3.0x lower mean TTFT, 2.5x
lower mean latency** vs static batching in simulation. These are
step counts from a model, not GPU wall-clock numbers — the point is
comparing policies on identical workloads.

## Run

```bash
python3 -m unittest discover -s tests -v
python3 bench.py
```

No dependencies beyond the standard library.

## Limitations / next steps

No real model execution, no tensor/pipeline parallelism, decode cost
is uniform per token, prefix sharing is first-block only. Next: radix
prefix tree, speculative decoding acceptance model, SLO-aware
scheduling (TTFT deadlines), trace-driven workloads.

MIT licensed.
