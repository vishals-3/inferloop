import random, unittest
from inferloop import Request, Scheduler, BlockPool, static_batching_baseline

def workload(n=64, seed=7):
    rng = random.Random(seed)
    return [Request(i, rng.randint(32, 512), rng.randint(16, 256),
                    arrival_step=rng.randint(0, 20),
                    prefix_id="sys" if i % 3 == 0 else "")
            for i in range(n)]

class TestScheduler(unittest.TestCase):
    def test_all_requests_complete(self):
        m = Scheduler().run(workload())
        self.assertEqual(m.requests, 64)
        self.assertGreater(m.throughput_tok_per_step, 0)

    def test_continuous_beats_static_on_latency(self):
        cont = Scheduler(token_budget=512).run(workload())
        stat = static_batching_baseline(workload(), token_budget=512)
        self.assertLess(cont.mean_latency_steps, stat.mean_latency_steps)

    def test_preemption_under_tiny_kv(self):
        reqs = [Request(i, 256, 128) for i in range(8)]
        m = Scheduler(token_budget=512, kv_blocks=24).run(reqs)
        self.assertEqual(m.requests, 8)   # degrades, does not OOM/deadlock

    def test_prefix_sharing_saves_blocks(self):
        pool = BlockPool(64, 16)
        a, b = Request(0, 128, 8, prefix_id="sys"), Request(1, 128, 8, prefix_id="sys")
        self.assertTrue(pool.allocate(a)); used_a = pool.used
        self.assertTrue(pool.allocate(b))
        self.assertLess(pool.used, used_a * 2)  # shared first block

    def test_priority_policy_completes(self):
        reqs = workload(32)
        for i, r in enumerate(reqs): r.priority = i % 3
        m = Scheduler(policy="priority").run(reqs)
        self.assertEqual(m.requests, 32)

if __name__ == "__main__":
    unittest.main()
