import inspect
import sys
import unittest
from pathlib import Path

# try_vision.py sits at the repo root and is not part of the package. conftest.py
# handles this under pytest; repeat it here so `python test/test_dynamic_depth.py`
# also works.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multiplex.kernel.hub import Hub
from multiplex.kernel.scheduler import DynamicDepthController, Req, Scheduler
from multiplex.server import parse_args as parse_server_args, serve
from try_vision import parse_args as parse_vision_args


def feed(controller, accepted):
    decision = None
    for value in accepted:
        decision = controller.observe(value)
    return decision


class DynamicDepthTests(unittest.TestCase):
    def test_all_runtime_entry_points_default_to_dynamic_depth_three(self):
        scheduler_defaults = inspect.signature(Scheduler).parameters
        hub_defaults = inspect.signature(Hub).parameters
        serve_defaults = inspect.signature(serve).parameters

        self.assertEqual(scheduler_defaults["k"].default, 3)
        self.assertIs(scheduler_defaults["dynamic_depth"].default, True)
        self.assertEqual(hub_defaults["k"].default, 3)
        self.assertIs(hub_defaults["dynamic_depth"].default, True)
        self.assertEqual(serve_defaults["depth"].default, 3)
        self.assertIs(serve_defaults["dynamic_depth"].default, True)

        server_args = parse_server_args([])
        self.assertEqual(server_args.depth, 3)
        self.assertIs(server_args.dynamic_depth, True)

        vision_args = parse_vision_args(["--model", "/tmp/fake-model"])
        self.assertEqual(vision_args.depth, 3)
        self.assertIs(vision_args.dynamic_depth, True)

    def test_steps_down_one_level_at_a_time(self):
        controller = DynamicDepthController(
            3,
            window=4,
            min_samples=4,
            down_threshold=0.5,
            up_threshold=0.8,
            retry_cooldown=8,
        )

        decision = feed(controller, [0, 1, 0, 1])
        self.assertEqual(decision.reason, "low_acceptance")
        self.assertEqual((decision.previous, decision.current), (3, 2))

        decision = feed(controller, [0, 0, 1, 1])
        self.assertEqual(decision.reason, "low_acceptance")
        self.assertEqual((decision.previous, decision.current), (2, 1))

        decision = feed(controller, [0, 0, 0, 0])
        self.assertEqual(decision.current, 1)
        self.assertIsNone(decision.reason)

    def test_can_fall_back_to_ar_and_retry_mtp(self):
        controller = DynamicDepthController(
            3,
            min_depth=0,
            window=2,
            min_samples=2,
            down_threshold=0.5,
            up_threshold=0.8,
            retry_cooldown=2,
        )

        # Repeated MTP misses step down through D2/D1 to D0 (pure AR).
        feed(controller, [0, 0])
        feed(controller, [0, 0])
        decision = feed(controller, [0, 0])
        self.assertEqual((decision.previous, decision.current), (1, 0))
        self.assertEqual(decision.reason, "low_acceptance")

        # D0 has no draft to reject; after the cooldown it probes D1 again.
        decision = feed(controller, [0, 0])
        self.assertEqual((decision.previous, decision.current), (0, 1))
        self.assertEqual(decision.reason, "high_acceptance")

    def test_retries_higher_depth_after_cooldown(self):
        controller = DynamicDepthController(
            3,
            window=4,
            min_samples=2,
            down_threshold=0.5,
            up_threshold=0.8,
            retry_cooldown=4,
        )
        feed(controller, [0, 0])
        self.assertEqual(controller.current, 2)

        # Full D2 acceptance alone cannot immediately undo the downshift.
        decision = feed(controller, [2, 2])
        self.assertEqual(decision.current, 2)
        self.assertEqual(controller.cooldown, 2)

        decision = feed(controller, [2, 2])
        self.assertEqual(decision.reason, "high_acceptance")
        self.assertEqual((decision.previous, decision.current), (2, 3))

    def test_hysteresis_holds_middle_rate(self):
        controller = DynamicDepthController(
            3,
            window=8,
            min_samples=8,
            down_threshold=0.5,
            up_threshold=0.8,
        )

        decision = feed(controller, [3, 0, 3, 0, 3, 0, 3, 3])
        self.assertAlmostEqual(decision.full_acceptance, 0.625)
        self.assertEqual(decision.current, 3)
        self.assertIsNone(decision.reason)

    def test_reset_can_restart_at_initial_depth(self):
        controller = DynamicDepthController(
            3,
            window=2,
            min_samples=2,
            down_threshold=0.5,
            up_threshold=0.8,
        )
        feed(controller, [0, 0])
        self.assertEqual(controller.current, 2)

        controller.reset(restart_at_initial=False)
        self.assertEqual(controller.current, 2)
        self.assertEqual(controller.samples, 0)

        controller.reset(restart_at_initial=True)
        self.assertEqual(controller.current, 3)
        self.assertEqual(controller.samples, 0)
        self.assertEqual(controller.cooldown, 0)

    def test_starts_at_configured_depth_and_grows_without_ceiling(self):
        controller = DynamicDepthController(
            None, initial_depth=3, window=2, min_samples=2,
            down_threshold=0.5, up_threshold=0.8,
        )
        self.assertEqual(controller.current, 3)
        decision = feed(controller, [3, 3])
        self.assertEqual((decision.previous, decision.current), (3, 4))
        decision = feed(controller, [4, 4])
        self.assertEqual((decision.previous, decision.current), (4, 5))

    def test_acceptance_rates_use_per_depth_trial_counts(self):
        req = Req(0, [1], 10)
        req.accept_counts = [8, 4, 1]
        req.accept_trials_by_depth = [10, 5, 2]

        self.assertEqual(Scheduler._acceptance_rates(req), [0.8, 0.8, 0.5])

    def test_cap_is_a_ceiling_with_single_steps_below_it(self):
        controller = DynamicDepthController(
            None, min_depth=0, window=4, min_samples=4,
            down_threshold=0.3, up_threshold=0.8, retry_cooldown=4,
            initial_depth=8,
        )
        controller.limit_to(3)
        self.assertEqual(controller.current, 3)

        # Full hits at the cap do not climb past it.
        decision = feed(controller, [3, 3, 3, 3])
        self.assertEqual(decision.current, 3)
        self.assertIsNone(decision.reason)

        # Low acceptance steps down one depth at a time (D2/D1 stay usable).
        moves = [(d.previous, d.current) for d in map(controller.observe, [0] * 8)
                 if d.reason]
        self.assertEqual(moves, [(3, 2), (2, 1)])

        # Back up one step at a time, stopping at the cap.
        moves = [(d.previous, d.current) for d in map(controller.observe, [3] * 16)
                 if d.reason]
        self.assertEqual(moves, [(1, 2), (2, 3)])
        self.assertEqual(controller.current, 3)

        # Lifting the limit restores climbing past it.
        controller.limit_to(None)
        decision = controller.observe(3)
        self.assertEqual((decision.previous, decision.current), (3, 4))

    def test_cap_keeps_shallower_depths(self):
        controller = DynamicDepthController(None, min_depth=0, initial_depth=2)
        controller.limit_to(3)
        self.assertEqual(controller.current, 2)

    def test_long_context_depth_follows_gqa(self):
        class Args:
            def __init__(self, heads, kv, global_kv=None):
                self.num_attention_heads = heads
                self.num_key_value_heads = kv
                self.num_global_key_value_heads = global_kv

        def depth(args):
            sched = Scheduler.__new__(Scheduler)
            sched.eng = type("Eng", (), {"text_args": args})()
            return sched.long_context_depth

        self.assertEqual(depth(Args(24, 4)), 4)      # Qwen3.6-27B: GQA 6 -> width 5
        self.assertEqual(depth(Args(16, 2)), 3)      # Qwen4-35B-A3B: GQA 8 -> width 4
        self.assertEqual(depth(Args(32, 16)), 7)     # GQA 2: query length caps at 8
        self.assertEqual(depth(Args(16, 8, 2)), 3)   # the narrower KV group decides
        self.assertEqual(depth(Args(64, 1)), 0)      # GQA 64: no width fits

    def test_rejects_invalid_threshold_order(self):
        with self.assertRaisesRegex(ValueError, "down_threshold"):
            DynamicDepthController(3, down_threshold=0.9, up_threshold=0.8)


if __name__ == "__main__":
    unittest.main()
