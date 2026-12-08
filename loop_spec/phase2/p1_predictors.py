"""Request-held-out route predictions for Inkling E3."""

from collections import defaultdict

import numpy as np


def _experts(scores, top_k):
    return np.argsort(-scores, axis=-1, kind="stable")[..., :top_k]


class RoutingPredictors:
    """Learn marginal hotness and cross-loop expert co-occurrences."""

    def __init__(self, calibration, visits, experts, top_k):
        self.top_k = top_k
        self.visit_ids = np.arange(len(visits))[:, None]
        self.loop1 = np.array([
            i for i, v in enumerate(visits) if v["stage"] == "core" and v["loop"] == 0
        ])
        self.shallow = np.arange(self.loop1[-1] + 1)
        first_visit = {visits[i]["layer"]: i for i in self.loop1}
        self.transitions = [
            (first_visit.get(v["layer"], self.loop1[-1]), i)
            for i, v in enumerate(visits) if i > self.loop1[-1]
        ]
        self.coda = np.array([i for i, v in enumerate(visits) if v["stage"] == "coda"])
        self.l17 = np.array([
            i for i, v in enumerate(visits)
            if v["stage"] == "core" and v["layer"] == 17 and v["loop"] > 0
        ])
        shape = (len(visits), experts)
        hot = np.zeros(shape)
        counts = defaultdict(lambda: np.zeros(shape, dtype=np.int32))
        pair_counts = np.zeros((len(self.transitions), experts, experts))
        for trace in calibration:
            if trace.split != "calib":
                raise ValueError(f"Cannot fit routing predictors on eval request {trace.request_id}")
            for token, routes in zip(trace.generated, trace.committed):
                np.add.at(hot, (self.visit_ids, routes), 1)
                np.add.at(counts[int(token)], (self.visit_ids, routes), 1)
            for i, (src, dst) in enumerate(self.transitions):
                left = trace.committed[:, src, :, None]
                right = trace.committed[:, dst, None, :]
                np.add.at(pair_counts[i], (left, right), 1)

        self.hot_prob = hot / np.maximum(hot.sum(axis=-1, keepdims=True), 1)
        self.hot = _experts(self.hot_prob, top_k)
        self.token_prob = {
            token: (table + top_k * self.hot_prob) / (table.sum(axis=-1, keepdims=True) + top_k)
            for token, table in counts.items()
        }
        # P(target expert | source expert) from co-occurrence across committed
        # tokens. Uniformly average the K source rows when making a prediction.
        self.matrices = []
        for (_, dst), counts_at_dst in zip(self.transitions, pair_counts):
            totals = counts_at_dst.sum(axis=-1, keepdims=True)
            self.matrices.append(np.divide(
                counts_at_dst, totals, out=np.broadcast_to(self.hot_prob[dst], counts_at_dst.shape).copy(),
                where=totals != 0,
            ))

    def predict_all(self, token_ids, previous, shallow_routes):
        """The first token/route is the fixed anchor, followed by the candidates."""
        priors = np.stack([self.token_prob.get(int(token), self.hot_prob) for token in token_ids])
        prior = _experts(priors, self.top_k)
        if previous is None:
            prev_routes = self.hot
            pre_entry_scores = priors
        else:
            prev_routes = previous
            temporal = np.zeros_like(self.hot_prob)
            temporal[self.visit_ids, previous] = 1.0 / self.top_k
            pre_entry_scores = (priors + temporal) / 2

        pre_entry = _experts(pre_entry_scores, self.top_k)
        direct = pre_entry.copy()
        direct[:, self.shallow] = shallow_routes
        transition = direct.copy()
        combined = direct.copy()
        for (src, dst), matrix in zip(self.transitions, self.matrices):
            estimated = matrix[shallow_routes[:, src]].mean(axis=1)
            if dst not in self.coda:
                direct[:, dst] = shallow_routes[:, src]
            transition[:, dst] = _experts(estimated, self.top_k)
            combined[:, dst] = _experts((estimated + pre_entry_scores[:, dst]) / 2, self.top_k)

        pre_entry_predictions = {
            "static_hot": np.broadcast_to(self.hot, prior.shape),
            "token_id_prior": prior,
            "prev_token_same_stage": np.broadcast_to(prev_routes, prior.shape),
            "two_stage_combined_pre_entry": pre_entry,
        }
        shallow_predictions = {
            "loop1_direct_copy": direct,
            "loop1_transition_matrix": transition,
            "two_stage_combined": combined,
        }
        # Hold the estimated in-flight anchor fixed within each decision
        # stage, so switching candidate predictors cannot change the anchor.
        return {
            name: np.concatenate([anchor[None], routes[1:]])
            for predictions, anchor in ((pre_entry_predictions, pre_entry[0]),
                                        (shallow_predictions, combined[0]))
            for name, routes in predictions.items()
        }
