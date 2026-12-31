"""Synthetic two-panel sleeves, with a real UV-mapped OBJ and no Warp solve."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from pygarment.meshgen.sleeve_articulation import apply_sleeve_articulation
from pygarment.meshgen.sim_config import SimConfig


class SleeveArticulationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.obj = Path(temp.name)/'sleeve.obj'
        self.joints = dict(left=[[.2, 1.4, 0], [.2, 1.15, 0], [.2, .95, .2]])
        self.make_sleeve()

    def make_sleeve(self, length=50, side='left'):
        self.panels = {}
        self.seg = {}
        lines = []
        # Longitudinal, transverse, outer-edge, and non-mesh attachment.
        springs = []
        for piece in ('f', 'b'):
            name = side + '_sleeve_' + piece
            self.panels[name] = dict(vertices=[[0, 0], [length, 0], [length, 20], [0, 20]])
            start = 0 if piece == 'f' else 12
            self.seg[name] = list(range(start, start+12))
            for i in (0, .4, .5, 1.):
                for j in (0, .5, 1.):
                    lines.append(f'v {i*length} {j*20} {start}')
                    lines.append(f'vt {i if side == "left" else 1-i} {j}')
            for k in (1, 2, 4, 5, 7, 8):
                a = start+k
                for face in ((a, a+3, a+1), (a+1, a+3, a+4)):
                    lines.append('f '+' '.join(f'{v}/{v}' for v in face))
            for first, second in ((4, 7), (6, 7), (3, 6), (4, 10)):
                springs.append((start+first, start+second))
        self.obj.write_text('\n'.join(lines)+'\n')
        self.builder = SimpleNamespace(spring_indices=np.asarray(springs).ravel().tolist(),
                                       spring_rest_length=[5.]*len(springs))

    def apply(self, **kwargs):
        return apply_sleeve_articulation(self.builder, self.obj, self.panels, self.seg,
                                         self.joints, **kwargs)

    def test_front_eases_and_back_extends(self):
        self.assertEqual(self.apply(), 2)
        rest = self.builder.spring_rest_length
        self.assertLess(rest[0], 5)
        self.assertGreater(rest[4], 5)
        self.assertAlmostEqual(rest[0] + rest[4], 10)
        self.assertEqual(rest[1:4] + rest[5:8], [5.]*6)

    def test_mirrored_sleeve(self):
        self.apply()
        left = self.builder.spring_rest_length.copy()
        self.make_sleeve(side='right')
        self.joints = {'right': np.asarray(self.joints['left']) * [-1, 1, 1]}
        self.apply()
        np.testing.assert_allclose(left, self.builder.spring_rest_length)

    def test_short_and_straight(self):
        self.make_sleeve(length=21)
        self.assertEqual(self.apply(), 0)
        self.make_sleeve()
        self.joints['left'][2] = [.23, .95, 0]
        self.assertEqual(self.apply(), 0)

    def test_disabled_and_missing_landmarks(self):
        self.assertEqual(self.apply(strength=0), 0)
        self.joints = {}
        self.assertEqual(self.apply(), 0)
        self.assertEqual(self.builder.spring_rest_length, [5.]*8)

    def test_sim_config_is_opt_in(self):
        def config(**options):
            return SimConfig(dict(options=options, material={}))
        self.assertEqual(config().sleeve_articulation, 0.)
        self.assertEqual(config(sleeve_articulation=.55).sleeve_articulation, .55)
        for strength in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                config(sleeve_articulation=strength)

    def test_reject_out_of_range(self):
        for strength in (-.05, 2., np.nan):
            with self.assertRaises(ValueError):
                self.apply(strength=strength)


if __name__ == '__main__':
    unittest.main()
