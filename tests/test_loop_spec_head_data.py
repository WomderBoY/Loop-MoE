import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from loop_spec.head_data import request_groups, window_batches


class HeadDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.train = Path(self.temp.name) / "train"
        self.evaluate = Path(self.temp.name) / "eval"
        self.train.mkdir()
        self.evaluate.mkdir()
        self.add_trace(self.train, "head", "train")
        for parity in (0, 1):
            name = next(f"cal-{index}" for index in range(100)
                        if int(hashlib.sha256(f"cal-{index}.pt".encode()).hexdigest()[:8], 16) % 2 == parity)
            self.add_trace(self.train, name, "calibration")
        self.add_trace(self.evaluate, "heldout", "eval")

    def add_trace(self, directory, name, split, *, group=None):
        path = directory / f"{name}.pt"
        path.touch()
        path.with_suffix(".json").write_text(json.dumps({"split": split, "group": group or name}))

    def test_all_fitting_groups_are_disjoint_from_external_eval(self):
        groups = request_groups(self.train, self.evaluate)
        self.assertEqual([len(paths) for paths in groups.values()], [1, 1, 1, 1])
        self.assertEqual(groups["eval"], [self.evaluate / "heldout.pt"])

    def test_duplicate_request_is_rejected_even_under_another_filename(self):
        self.add_trace(self.train, "leaked", "train", group="heldout")
        with self.assertRaisesRegex(ValueError, "Duplicate request group"):
            request_groups(self.train, self.evaluate)

    def test_external_directory_cannot_supply_training(self):
        self.add_trace(self.evaluate, "bad", "train")
        with self.assertRaisesRegex(ValueError, "eval requests only"):
            request_groups(self.train, self.evaluate)

    def test_empty_eval_is_not_replaced_with_training(self):
        for path in self.evaluate.iterdir():
            path.unlink()
        with self.assertRaisesRegex(ValueError, "nonempty disjoint"):
            request_groups(self.train, self.evaluate)

    def test_contexts_match_online_window_at_every_anchor(self):
        batches = list(window_batches(20, 58, 4, 32, 16))
        anchors = [position for batch in batches for position in batch]
        self.assertEqual(anchors, list(range(19, 54)))
        for batch in batches:
            sizes = {min(33, pos + 1) for pos in batch}
            self.assertEqual(len(sizes), 1)
            self.assertLessEqual(len(batch), 16)
            for pos in batch:
                self.assertLess(pos + 4, 58)

    def test_short_generation_cannot_provide_future_labels(self):
        self.assertEqual(list(window_batches(7, 9, 4, 32, 16)), [])

    def test_first_anchor_is_last_prefix_token(self):
        self.assertEqual(list(window_batches(5, 9, 4, 32, 16)), [[4]])


if __name__ == "__main__":
    unittest.main()
