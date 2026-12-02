import json
import math
import random
import subprocess
import sys
import unittest

from loop_spec.core import (
    Node,
    Cost,
    admit,
    path_probabilities,
    tree_mask,
    suffix_candidates,
    merge_paths,
    throughput,
)
from loop_spec.reference import sample, verify_tree, ExactResult
from loop_spec.metrics import binary_metrics, split_for_request


class AdmissionTests(unittest.TestCase):
    def test_joint_path_mass_does_not_treat_descendants_as_certain(self):
        nodes = [Node(0, -1, 10, 0.1), Node(1, 0, 11, 0.9), Node(2, -1, 12, 0.3)]
        self.assertAlmostEqual(path_probabilities(nodes)[1], 0.09)
        self.assertEqual(tree_mask(nodes, 2)[2], [True, True, False, False, True])
        with self.assertRaises(ValueError):
            path_probabilities([Node(0, -1, 1, 0.8), Node(1, -1, 2, 0.8)])

    def test_package_includes_expensive_parent_for_shared_cheap_children(self):
        cost = Cost(10, {"0": 5})
        nodes = [
            Node(0, -1, 4, 0.6, {"0": frozenset({1})}),
            Node(1, 0, 5, 1.0, {"0": frozenset({1})}),
        ]
        self.assertEqual(admit(nodes, {}, cost), {0, 1})
        self.assertEqual(admit(nodes, {}, cost, policy="exhaustive"), {0, 1})

    def test_braking_keeps_incurred_cost_and_never_admits_actual_routes(self):
        cost = Cost(10, {"0": 100}, proposal_us=3, screen_us=2)
        n = Node(0, -1, 4, 0.01, {"0": frozenset({1})}, {"0": frozenset()})
        self.assertEqual(admit([n], {}, cost), set())
        self.assertEqual(cost.time({}, [n], set()), 15)
        changed = Node(0, -1, 4, 0.01, n.estimated, {"0": frozenset(range(100))})
        self.assertEqual(admit([changed], {}, cost), set())

    def test_missing_calibration_is_error_and_loop_visits_are_separate(self):
        cost = Cost(1, {"r0": 2, "r1": 2})
        n = Node(0, -1, 2, 0.9, {"r0": frozenset({3}), "r1": frozenset({3})})
        self.assertEqual(cost.time({}, [n], {0}), 5)
        with self.assertRaises(ValueError):
            Cost(1, {}).time({}, [n], {0})

    def test_token_bucket_cost_changes_with_selection(self):
        cost = Cost(
            1,
            {"0": 1},
            buckets={
                "1": {"fixed_us": 5, "beta_us": {"0": 0}},
                "4": {"fixed_us": 7, "beta_us": {"0": 2}},
            },
        )
        node = Node(0, -1, 2, 0.9, {"0": frozenset({3})})
        self.assertEqual(cost.time({}, [node], set()), 5)
        self.assertEqual(cost.time({}, [node], {0}), 9)

    def test_sibling_hidden_visibility_and_merged_sources(self):
        tree = merge_paths([(3, 4), (3, 5), (3, 4)], cap=8)
        self.assertEqual(tree, [(0, -1, 3), (1, 0, 4), (2, 0, 5)])
        ns = [Node(i, p, t, 0.4) for i, p, t in tree]
        mask = tree_mask(ns, 0)
        self.assertFalse(mask[1][2])
        self.assertFalse(mask[2][1])
        self.assertTrue(mask[2][0])

    def test_exhaustive_upper_bounds_greedy_without_claiming_optimality(self):
        rng = random.Random(10)
        for _ in range(32):
            nodes = [
                Node(
                    i,
                    i - 1 if i else -1,
                    i,
                    0.2 + rng.random() * 0.7,
                    {"0": frozenset(rng.sample(range(8), 2))},
                )
                for i in range(5)
            ]
            cost = Cost(10, {"0": 2})
            greedy = admit(nodes, {}, cost)
            optimum = admit(nodes, {}, cost, policy="exhaustive")
            self.assertLessEqual(
                throughput(nodes, greedy, {}, cost),
                throughput(nodes, optimum, {}, cost) + 1e-12,
            )

    def test_suffix_lookup_has_no_future_and_requery_uses_history_only(self):
        history = [1, 2, 3, 4, 1, 2]
        self.assertIn((3, 4), suffix_candidates(history, max_depth=2))
        self.assertIn((4, 1), suffix_candidates(history, anchors=[3], max_depth=2))
        self.assertEqual(suffix_candidates([99]), [])


class CorrectnessTests(unittest.TestCase):
    def test_64_symbolic_sequences_stay_exact_under_branching_pruning_and_sampling(
        self,
    ):
        # Symbolic oracle, no neural model or model inference; not a GPU certificate.
        def oracle(prefix):
            key = (sum((i + 1) * x for i, x in enumerate(prefix)) + 3 * len(prefix)) % 7
            return ExactResult([math.cos(j + key) for j in range(7)], tuple(prefix))

        for request in range(64):
            for temperature in [0, 0.7]:
                prefix = [request % 7]
                ar = []
                for i in range(12):
                    ar.append(
                        sample(
                            oracle(prefix + ar).logits,
                            seed=4,
                            request_id=str(request),
                            position=len(prefix) + i,
                            temperature=temperature,
                        )
                    )
                output = []
                while len(output) < 12:
                    n = Node(0, -1, (request + len(output)) % 7, 0.3)
                    result = verify_tree(
                        prefix + output,
                        [n],
                        {0},
                        oracle,
                        seed=4,
                        request_id=str(request),
                        temperature=temperature,
                        max_tokens=12 - len(output),
                    )
                    self.assertEqual(
                        result["state"], tuple(prefix + output + result["tokens"][:-1])
                    )
                    output += result["tokens"]
                self.assertEqual(output, ar)

    def test_eos_and_uncorrected_suffix_are_not_committed(self):
        n = [Node(0, -1, 2, 0.5), Node(1, 0, 4, 0.5)]
        out = verify_tree(
            [0],
            n,
            {0, 1},
            lambda p: ExactResult([0, 0, 5, 0, 0], tuple(p)),
            eos_token=2,
        )
        self.assertEqual(out["tokens"], [2])
        self.assertEqual(out["accepted_drafts"], 1)

    def test_metric_ties_and_one_class_remain_defined_honestly(self):
        self.assertEqual(binary_metrics([0.5, 0.5], [0, 1])["auroc"], 0.5)
        self.assertIsNone(binary_metrics([0.4], [1])["auroc"])
        self.assertEqual(split_for_request("request1"), split_for_request("request1"))

    def test_config_validate_needs_no_ml_dependencies(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "loop_spec.cli", "--stage", "validate"], text=True
        )
        self.assertEqual(json.loads(output)["launches_started"], 0)


if __name__ == "__main__":
    unittest.main()
