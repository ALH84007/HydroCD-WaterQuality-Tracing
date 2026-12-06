"""Boundary regression tests against the preserved production event extractor."""
import math
from types import SimpleNamespace
import unittest

import pandas as pd
import torch

from demo import load_extractor

EXTRACTOR = load_extractor()


def si_s6(y, components):
    """Literal S6, in L/U/R order. The dominant label is absent for zero total."""
    direction = math.copysign(1.0, y) if y != 0 else 0.
    positive = [max(direction * component, 0.) for component in components]
    total = sum(positive)
    if total == 0.:
        return (0., 0., 0.)
    return tuple(component / total for component in positive)


def archived(y, local, upstream, *, available=True):
    scalar = lambda x: torch.tensor([[[[x]]]], dtype=torch.float64)
    dataset = SimpleNamespace(config=SimpleNamespace(t_in=1), norm_params={
        "target_mean": torch.zeros(1, dtype=torch.float64),
        "target_std": torch.ones(1, dtype=torch.float64),
    })
    row = pd.Series({"station_id_str": "s", "variable_str": "v", "sample_idx": 0,
                     "event_ts": pd.Timestamp("2001-01-01")})
    batch = {"masks_h": torch.tensor([[[available]]]), "targets_h": scalar(y)}
    pieces = {"x_causal_raw": scalar(upstream), "x_local_raw": scalar(local),
              "u_term": scalar(0.), "l_term": scalar(0.), "x_base": scalar(0.)}
    return EXTRACTOR.extract_event_ulr_from_precomputed(
        row, dataset, batch, {"delta_0": torch.tensor(.5)}, pieces,
        {"s": 0}, {"v": 0}, torch.device("cpu"),
    )


def shares(row, name):
    return tuple(row[f"{part}_share_{name}"] for part in "lur")


class TestS6(unittest.TestCase):
    def test_signed_directions_and_rectification(self):
        for y, l, u, r in [(4., -1., 2., 3.), (-4., 1., -2., -3.)]:
            out = archived(y, l, u)
            self.assertEqual(shares(out, "pos"), si_s6(y, (l, u, r)))
            self.assertEqual(shares(out, "signed"), (l / y, u / y, r / y))
            self.assertEqual(out["dominant_source"], "external_shock")

    def test_zero_total(self):
        out = archived(0., 0., 0.)
        self.assertEqual(shares(out, "pos"), (0., 0., 0.))
        self.assertEqual(out["dominant_source"], "uncertain")

    def test_zero_y_with_nonzero_components(self):
        out = archived(0., 2., -1.)
        self.assertEqual(si_s6(0., (2., -1., -1.)), (0., 0., 0.))
        self.assertEqual(shares(out, "pos"), (1., 0., 0.))
        self.assertEqual(out["dominant_source"], "local_persistence")

    def test_negative_y_near_zero_uses_positive_direction_and_guard(self):
        for y in (-1e-8, -5e-9):
            out = archived(y, 2., -1.)
            self.assertEqual(shares(out, "pos"), (1., 0., 0.))
            self.assertEqual(out["l_share_signed"], 2e8)
            self.assertGreater(si_s6(y, (2., -1., y - 1.))[1], .49)
        out = archived(-2e-8, 2., -1.)
        self.assertEqual(out["l_share_pos"], 0.)
        self.assertEqual(out["l_share_signed"], -1e8)

    def test_extractor_excludes_unavailable_receiving_observation(self):
        self.assertIsNone(archived(4., -1., 2., available=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
