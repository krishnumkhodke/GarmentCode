"""Regression tests for selective self-contact filtering in the GarmentCode Warp fork."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import warp as wp

from pygarment.meshgen.contact_filter import LocalContactFilter, exclusion_table


class LocalContacts(TestCase):
    def test_no_features_and_invalid_pairs(self):
        def table(features):
            return exclusion_table(features, 8, [], buttonholes=True, surface_seams=True)

        self.assertIsNone(table({}))
        self.assertIsNone(table({'anchors': {'a': [{'triangle': [1, 2, 3]}]}}))
        for pair in ((1, 1), (2, 8), (-1, 3)):
            with self.assertRaises(ValueError):
                table({'surface_pairs': [pair]})

    def test_independent_options_and_neighborhood_boundary(self):
        features = {'anchors': {'a': [{'rim': [0, 1, 2, 3]}]}, 'surface_pairs': [[8, 9]]}
        faces = [[0, 4, 5], [4, 5, 6], [5, 6, 7]]

        def links(buttonholes, seams):
            offsets, ids = exclusion_table(features, 10, faces, buttonholes=buttonholes,
                                           surface_seams=seams)
            return {(i, j) for i in range(10) for j in ids[offsets[i]:offsets[i + 1]]}

        slit = links(True, False)
        self.assertIn((4, 2), slit)
        self.assertIn((6, 4), slit)
        self.assertNotIn((6, 7), slit)
        self.assertNotIn((8, 9), slit)
        seam = links(False, True)
        self.assertEqual(seam, {(8, 9), (9, 8)})
        self.assertEqual(links(True, True), slit | seam)

    def test_fastened_hole_excludes_only_local_shank_contacts(self):
        closure = dict(button=dict(panel='patch', feature=0),
                       buttonhole=dict(panel='flap', feature=0), fastened=True)
        data = dict(anchors={'patch': [{'triangle': [8, 9, 10]}],
                             'flap': [{'rim': [0, 1, 2, 3]}]},
                    fastenings=[closure])
        faces = [[0, 4, 5], [4, 6, 7], [8, 9, 10], [9, 11, 12]]

        def neighbors(i):
            offsets, ids = exclusion_table(data, 13, faces, buttonholes=True, surface_seams=False)
            return set(ids[offsets[i]:offsets[i + 1]])

        self.assertIn(6, neighbors(0))
        self.assertIn(9, neighbors(4))
        self.assertNotIn(11, neighbors(4))
        self.assertNotIn(6, neighbors(8))
        closure['fastened'] = False
        self.assertNotIn(6, neighbors(0))
        self.assertNotIn(9, neighbors(4))

    def test_contacts_are_local(self):
        wp.init()

        def array(data, dtype=int):
            return wp.array(np.asarray(data, dtype=np.int32), dtype=dtype, device='cpu')

        features = {'surface_pairs': [[8, 9]],
                    'anchors': {'cover': [{'rim': [0, 1, 2, 3]}, {'rim': [4, 5, 6, 7]}]}}
        local = LocalContactFilter(features, 14, [], 'cpu', buttonholes=True, surface_seams=True)
        # Faces containing corners from separate holes and one surface attachment.
        mesh = wp.Mesh(points=wp.array(np.eye(14, 3, dtype=np.float32), dtype=wp.vec3, device='cpu'),
                       indices=array([1, 10, 11, 4, 11, 12, 9, 12, 13]))
        model = SimpleNamespace(
            enable_edge_edge_collisions=True, enable_triangle_particle_collisions=True,
            particle_shape=mesh, point_tri_contact_count=array([5]), edge_contact_count=array([5]),
            point_tri_contact_pairs=array([[0, 0], [0, 1], [8, 2], [8, 0], [10, 2], [0, 0]], wp.vec2i),
            edge_contact_pairs=array([[0, 1, 2, 3], [0, 1, 4, 5], [12, 9, 8, 11],
                                      [8, 10, 11, 12], [10, 11, 12, 13], [8, 10, 9, 11]], wp.vec4i))
        for prefix in ('point_tri', 'edge'):
            # Already-filtered entries and unused capacity must remain untouched.
            setattr(model, prefix + '_contact_filter', wp.array(
                np.array([0, 0, 0, 0, 1, 0], dtype=bool), dtype=wp.bool, device='cpu'))
        local.apply(model)
        for flags in (model.point_tri_contact_filter, model.edge_contact_filter):
            np.testing.assert_array_equal(flags.numpy(), [True, False, True, False, True, False])


if __name__ == "__main__":
    import unittest
    unittest.main()
