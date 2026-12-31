"""Initial sleeve placement, without starting a Warp solve."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from pygarment.meshgen.garment import Cloth


class SleevePositionTest(unittest.TestCase):
    def setUp(self):
        # Vertical upper arm, forearm pointing forward at 45 degrees.
        self.body = SimpleNamespace(
            body_path=Path(__file__).with_suffix(".obj"),
            shift_y=0., b_scale=100., inner_layers=(),
            read_json=lambda _: {"left": [[.2, 1.4, 0], [.2, 1.15, 0], [.2, .95, .2]]})
        self.path = self.body.body_path.with_suffix(".arm_landmarks.json")
        angle = np.linspace(0, 2*np.pi, 16, endpoint=False)
        self.points = np.vstack([np.column_stack((20+4*np.cos(angle), np.full(16, y),
                                                   4*np.sin(angle))) for y in np.arange(140, 85, -5)])
        i = np.arange(len(self.points)-16)
        j = i//16*16 + (i+1)%16
        self.faces = np.vstack((np.c_[i, j, j+16], np.c_[i, j+16, i+16]))
        self.labels = {"left_sleeve_f": list(range(len(self.points)))}

    def run_fit(self):
        return Cloth._position_sleeves(self.body, self.points, self.faces, self.labels)

    def test_missing_landmarks(self):
        self.assertIs(self.run_fit(), self.points)

    def test_long_and_short_sleeves(self):
        from unittest.mock import patch
        with patch.object(Path, "is_file", return_value=True):
            before = self.points.copy()
            bent = self.run_fit()
            np.testing.assert_array_equal(self.points, before)
            np.testing.assert_allclose(bent[:16], before[:16])
            cuff = bent[-16:]
            normal = np.array([0., -1., 1.])/np.sqrt(2.)
            self.assertLess(np.ptp(cuff @ normal), 1e-6)
            self.assertGreater(cuff[:, 2].mean(), 10)
            self.assertTrue(np.isfinite(bent).all())
            self.labels = {"left_sleeve_f": list(range(48)), "torso": list(range(48, len(before)))}
            np.testing.assert_array_equal(self.run_fit(), before)


if __name__ == "__main__":
    unittest.main()
