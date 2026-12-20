import random
from inferloop import Request, Scheduler, static_batching_baseline
def workload(n=64, seed=7):
    rng = random.Random(seed)
    return [Request(i, rng.randint(32,512), rng.randint(16,256),
                    arrival_step=rng.randint(0,20),
                    prefix_id="sys" if i%3==0 else "") for i in range(n)]
for name, m in [("continuous", Scheduler().run(workload())),
                ("static    ", static_batching_baseline(workload()))]:
    print(f"{name} steps={m.steps} tok/step={m.throughput_tok_per_step:.2f} "
          f"mean TTFT={m.mean_ttft_steps:.0f} steps mean latency={m.mean_latency_steps:.0f} steps "
          f"preemptions={m.preemptions} peak KV blocks={m.peak_kv_blocks}")
