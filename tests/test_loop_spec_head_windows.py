"""CPU tensor checks only: no draft/backbone forward, training or GPU work."""
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
import torch

from loop_spec.heads import DraftHead, _windows


class HeadWindowTensorTests(unittest.TestCase):
    def test_gate_confidence_and_margin_condition_on_the_candidate(self):
        stub = SimpleNamespace(readout=SimpleNamespace(weight=torch.ones(4, 2)), gate=lambda features: features)
        logits = torch.tensor([[4., 2., 1., 0.], [4., 2., 1., 0.]])
        packed = DraftHead.acceptance_logits(stub, torch.zeros(2, 2), torch.tensor([0, 1]), logits)
        self.assertGreater(float(packed[0, -3]), float(packed[1, -3]))
        self.assertGreater(float(packed[0, -2]), 0)
        self.assertLess(float(packed[1, -2]), 0)

    def test_each_anchor_matches_online_context_and_future_labels(self):
        cfg = dict(shallow_depth=0, horizon=4, context_window=4, train_window=3)
        features = torch.arange(60).reshape(1, 20, 3).to(torch.float16)
        ids, teacher = torch.arange(20) + 1000, torch.arange(20) + 2000
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.pt"
            torch.save(dict(features=features, token_ids=ids, final_top1=teacher,
                            generated_start=3), path)
            positions = []
            for x, targets, expected_teacher, offset in _windows(path, cfg, "cpu"):
                self.assertEqual(offset, 0)
                for index in range(x.shape[0]):
                    at = int(expected_teacher[index]) - 2000
                    positions.append(at)
                    expected = features[0, max(0, at - 4):at + 1].float()
                    self.assertTrue(torch.equal(x[index], expected))
                    self.assertEqual(targets[index].tolist(), ids[at + 1:at + 5].tolist())
            self.assertEqual(positions, list(range(2, 16)))


if __name__ == "__main__":
    unittest.main()
