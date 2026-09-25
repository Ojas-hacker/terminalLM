"""Typed output schema shared by training, export and on-device inference.

Torch-free on purpose: the Pi 4 runtime imports this with only numpy installed.

A schema declares what the model decides, Jev-style: categorical fields become
softmax heads (probabilities), numeric fields become bounded regression heads
(value + uncertainty). `applies` says which numeric fields belong to which
decision, so irrelevant fields are neither trained on nor emitted.
"""
import json
import math


class Schema:
    def __init__(self, spec: dict):
        self.spec = spec
        self.name = spec["name"]
        self.max_len = int(spec["max_len"])
        self.clarify_below = float(spec.get("clarify_below", 0.0))
        self.categories = {k: list(v) for k, v in spec["categories"].items()}
        self.cat_names = list(self.categories)
        self.decision_field = spec.get("decision_field", self.cat_names[0])
        self.numbers = dict(spec.get("numbers", {}))
        self.num_names = list(self.numbers)
        self.applies = {k: list(v) for k, v in spec.get("applies", {}).items()}

    @classmethod
    def load(cls, path: str) -> "Schema":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    # --- numeric normalisation: every number is learned in [0, 1] -------------
    def _bounds(self, name):
        s = self.numbers[name]
        lo, hi = float(s["min"]), float(s["max"])
        if s.get("log"):
            return math.log1p(lo), math.log1p(hi), True
        return lo, hi, False

    def normalize(self, name: str, value: float) -> float:
        lo, hi, is_log = self._bounds(name)
        v = math.log1p(max(float(value), 0.0)) if is_log else float(value)
        return min(max((v - lo) / (hi - lo), 0.0), 1.0)

    def denormalize(self, name: str, z: float) -> float:
        lo, hi, is_log = self._bounds(name)
        v = lo + float(z) * (hi - lo)
        return math.expm1(v) if is_log else v

    def number_bounds(self):
        """(lo, hi, is_log) per numeric field, in num_names order (used by export)."""
        return [self._bounds(n) for n in self.num_names]

    # --- training targets ---------------------------------------------------------
    def encode_targets(self, ex: dict):
        """Returns (cat_targets, num_targets, num_mask) for one labelled example.

        A numeric target is masked out when the field is absent from the label or
        does not apply to the labelled decision.
        """
        cats = []
        for name in self.cat_names:
            val = ex.get(name)
            cats.append(self.categories[name].index(val) if val is not None else -100)
        relevant = set(self.applies.get(ex.get(self.decision_field), self.num_names))
        nums, mask = [], []
        for name in self.num_names:
            ok = name in ex and name in relevant
            nums.append(self.normalize(name, ex[name]) if ok else 0.0)
            mask.append(1.0 if ok else 0.0)
        return cats, nums, mask

    # --- model output -> action JSON ------------------------------------------------
    def to_action(self, cat_probs: dict, numbers) -> dict:
        """cat_probs: {field: sequence of probs}; numbers: real-unit values in num_names order."""
        probs = cat_probs[self.decision_field]
        best = max(range(len(probs)), key=lambda i: probs[i])
        decision = self.categories[self.decision_field][best]
        out = {self.decision_field: decision}
        for name in self.cat_names:
            if name != self.decision_field:
                p = cat_probs[name]
                out[name] = self.categories[name][max(range(len(p)), key=lambda i: p[i])]
        for name, value in zip(self.num_names, numbers):
            if name not in self.applies.get(decision, self.num_names):
                continue  # schema rule: irrelevant fields are omitted, never null
            s = self.numbers[name]
            value = min(max(float(value), float(s["min"])), float(s["max"]))
            out[name] = int(round(value)) if s.get("integer") else round(value, s.get("round", 3))
        out["confidence"] = round(float(probs[best]), 3)
        return out
