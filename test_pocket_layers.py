from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import warp as wp

from pygarment.meshgen.pocket_layers import PocketLayers


class PocketLayerTests(TestCase):
    def setUp(self):
        wp.init()
        self.points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                                [0, 0, 1], [0.5, 0.5, 1]], dtype=np.float32)
        self.data = dict(layers=[dict(panel='host', edges=[dict(panel='free')], layer=2)],
                         surface_pairs=[[0, 3], [1, 6]])
        self.layers = self.build()

    def build(self):
        return PocketLayers(self.data, self.points, [[0, 1, 2]],
                            {'host': [0, 1, 2], 'free': [3, 4]}, 'cpu', 0.1)

    def test_rotated_hinge_free_edge_and_unrelated_seam(self):
        self.assertEqual(self.layers.remaining_pairs, [(1, 6)])
        self.assertEqual(self.layers.sewn_pairs, [(0, 3)])
        points = self.points[:, [2, 0, 1]].copy()
        state = SimpleNamespace(particle_q=wp.array(points, dtype=wp.vec3, device='cpu'),
                                particle_qd=wp.zeros(5, dtype=wp.vec3, device='cpu'))
        self.layers.apply(state)
        out = state.particle_q.numpy()
        np.testing.assert_allclose(out[:3], points[:3])
        np.testing.assert_allclose(out[3], [0.5, 0, 0])
        self.assertGreater(out[4, 0], 0.5)
        self.assertLess(out[4, 0], 1)
        np.testing.assert_allclose(out[4, 1:], [0.5, 0.5])

    def test_motion_window(self):
        moving = self.points.copy()
        moving[4, 0] += 0.1
        for _ in range(100):
            self.layers.record_motion(moving, self.points, .03)
        self.assertFalse(self.layers.settled(1.5))
        for _ in range(100):
            self.layers.record_motion(self.points, self.points, .03)
        self.assertTrue(self.layers.settled(1.5))

    def test_conflicting_targets(self):
        self.data['surface_pairs'].append([1, 3])
        with self.assertRaises(ValueError):
            self.build()
