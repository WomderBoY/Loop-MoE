import random
import unittest
import torch
from loop_spec.tensor_ops import (
    ancestor_matrix,
    attention_mask,
    select_tensor,
    screen_native_intersection,
)
from loop_spec.core import Node, Cost, admit, tree_mask
from loop_spec.benchmark import balanced_routes, fit_union_cost


class TensorTests(unittest.TestCase):
    def test_tensor_scheduler_matches_offline_reference_on_random_trees(self):
        rng = random.Random(4)
        for _ in range(40):
            n = 8
            parents = [-1] + [rng.randrange(-1, i) for i in range(1, n)]
            # Two children may share a parent; keep sibling mass valid.
            probs = [0.8 / max(1, parents.count(p)) for p in parents]
            nodes = [
                Node(
                    i,
                    parents[i],
                    i,
                    probs[i],
                    {"0": frozenset(rng.sample(range(12), 2))},
                )
                for i in range(n)
            ]
            incidence = torch.zeros(n, 1, 12, dtype=torch.bool)
            for i, node in enumerate(nodes):
                incidence[i, 0, list(node.estimated["0"])] = True
            valid = torch.ones(n, dtype=torch.bool)
            closure = ancestor_matrix(torch.tensor(parents), valid)
            expected = admit(nodes, {}, Cost(10, {"0": 2}), cap=6)
            picked = select_tensor(
                torch.tensor(probs),
                closure,
                incidence,
                torch.zeros(1, 12, dtype=torch.bool),
                torch.tensor([2.0]),
                valid,
                cap=6,
                fixed_us=10,
            )
            self.assertEqual(set(picked.nonzero().flatten().tolist()), expected)
            self.assertEqual(
                attention_mask(closure, valid, 3).tolist(), tree_mask(nodes, 3)
            )

    def test_padding_screen_rejection_does_not_leave_orphans(self):
        valid = torch.tensor([True, True, True, False])
        closure = ancestor_matrix(torch.tensor([-1, 0, 1, -1]), valid)
        self.assertFalse(bool(closure[-1].any()))
        selection = select_tensor(
            torch.tensor([0.5] * 4),
            closure,
            torch.ones(4, 1, 2, dtype=torch.bool),
            torch.zeros(1, 2, dtype=torch.bool),
            torch.ones(1),
            torch.tensor([True, False, True, False]),
            cap=4,
            fixed_us=10,
        )
        self.assertFalse(bool(selection[1:].any()))
        self.assertFalse(bool(attention_mask(closure, valid, 2)[-1].any()))

    def test_zero_overlap_residual_fallback_and_shared_elastic_quota(self):
        ids = torch.tensor([[2, 3], [4, 5]])
        weights = torch.tensor([[0.8, 0.2], [0.7, 0.3]])
        spine = torch.tensor([[0, 1]])
        keep, out, pool = screen_native_intersection(ids, weights, spine, 8, quota=0)
        self.assertEqual(float(out.sum()), 0)
        self.assertEqual(int(pool.sum()), 2)
        keep, out, pool = screen_native_intersection(ids, weights, spine, 8, quota=2)
        self.assertEqual(int(pool.sum()), 4)  # not 2 quota * 2 tokens
        self.assertTrue(torch.equal(out, weights * keep))
        _, renorm, _ = screen_native_intersection(
            ids, weights, spine, 8, quota=2, renormalize=True
        )
        self.assertTrue(torch.allclose(renorm.sum(-1), torch.ones(2)))

    def test_feasible_union_scans_never_silently_change_token_or_k_count(self):
        for experts, k in [(25, 2), (128, 8)]:
            for tokens in [1, 2, 8, 16]:
                for union in range(k, min(tokens * k, experts) + 1):
                    ids = balanced_routes(tokens, k, union, experts)
                    self.assertEqual(len(set(e for row in ids for e in row)), union)
                    self.assertTrue(all(len(set(row)) == k for row in ids))
        with self.assertRaises(ValueError):
            balanced_routes(8, 2, 25, 25)

    def test_h1_fit_keeps_negative_evidence_and_undefined_slopes(self):
        fit = fit_union_cost([dict(union=2, median=8), dict(union=8, median=5)])
        self.assertFalse(fit["usable_linear_cost"])
        self.assertLess(fit["beta_us"], 0)
        self.assertIsNone(fit_union_cost([dict(union=8, median=8)])["beta_us"])


if __name__ == "__main__":
    unittest.main()
