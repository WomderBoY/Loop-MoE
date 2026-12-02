import copy
import json
from pathlib import Path
import tempfile
import unittest

from loop_spec.replay import run
from loop_spec.config import load


class ReplayTests(unittest.TestCase):
    def fixture(self):
        def node(i, parent, token, teacher, prob, estimated, actual):
            return dict(
                id=i,
                parent=parent,
                token=token,
                teacher_token=teacher,
                conditional_p=prob,
                estimated={"0": estimated},
                actual={"0": actual},
                generation_pass=True,
                screen={"noren_q0": True, "renorm_q0": True},
            )

        return dict(
            request_id="heldout1",
            domain="code",
            position=10,
            base_estimated={"0": [0]},
            base_actual={"0": [0]},
            fallback_token=3,
            screen_available=True,
            nodes=[
                node(0, -1, 3, 3, 0.7, [0], [0]),
                node(1, 0, 4, 4, 0.8, [0], [0]),
                node(2, -1, 5, 3, 0.2, [1], [1]),
            ],
        )

    def execute(self, event):
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.jsonl"
            costs = Path(directory) / "costs.json"
            events.write_text(json.dumps(event) + "\n")
            costs.write_text(
                json.dumps(
                    dict(
                        provenance="synthetic test only",
                        cost=dict(
                            fixed_us=10,
                            beta_us={"0": 5},
                            proposal_us=1,
                            screen_us=1,
                            recompute_us=1,
                        ),
                    )
                )
            )
            return run(events, costs, load("configs/loop_spec/inkling.json"))

    def test_actual_labels_never_leak_into_union_admission(self):
        event = self.fixture()
        one = self.execute(event)
        changed = copy.deepcopy(event)
        for n in changed["nodes"]:
            n["actual"]["0"] = list(range(20))
            n["teacher_token"] = 99
        two = self.execute(changed)
        self.assertEqual(
            one["policies"]["ours"]["events"][0]["selected"],
            two["policies"]["ours"]["events"][0]["selected"],
        )
        self.assertNotEqual(
            one["policies"]["ours"]["events"][0]["committed"],
            two["policies"]["ours"]["events"][0]["committed"],
        )
        self.assertEqual(one["kind"], "offline_counterfactual_cost_model")

    def test_only_contiguous_correct_path_earns_reward_and_screens_are_not_free(self):
        output = self.execute(self.fixture())
        ours = output["policies"]["ours"]["events"][0]
        self.assertEqual(ours["committed"], 3)
        self.assertEqual(ours["selected"], [0, 1])
        self.assertEqual(ours["modeled_us"], 18)
        self.assertIn("ours_minus_fixed", output["paired_request_CI"])

    def test_missing_screen_head_is_not_silently_a_screening_success(self):
        event = self.fixture()
        event["screen_available"] = False
        output = self.execute(event)
        self.assertEqual(
            output["policies"]["ours"]["status"], "not_evaluated_no_screen_head"
        )


if __name__ == "__main__":
    unittest.main()
