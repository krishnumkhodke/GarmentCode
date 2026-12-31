"""Regression tests for the connection between collar drafting and bending."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import trimesh
import yaml

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.collar_folds import apply_collar_folds, CollarDressing, turnover_faces, fall_anchors


class CollarTests(TestCase):
    def folded_panels(self, style, standing=False):
        design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        design['meta']['upper']['v'] = 'Shirt'
        component = design['collar']['component']
        component['style']['v'] = style
        component['lapel_standing']['v'] = standing
        body = BodyParameters('assets/bodies/mean_all.yaml')
        pattern = MetaGarment('test', body, design).assembly().pattern
        stitches = pattern['stitches']
        # Give each stitch one hinge, with endpoints shared at corners.
        labels = [f'stitch_{i - 1},stitch_{i}\n' for i in range(len(stitches) + 1)]
        builder = SimpleNamespace(
            edge_indices=[(0, 1, i, i + 1) for i in range(len(stitches))],
            edge_rest_angle=[0.] * len(stitches),
            edge_bending_properties=[(100., 10.)] * len(stitches),
        )
        _, flat = apply_collar_folds(builder, stitches, labels, pattern['panels'])
        self.assertEqual(flat, style in ('PeterPan', 'ShirtCollar') or (style == 'SimpleLapel' and not standing))
        result = []
        for seam, angle, props in zip(stitches, builder.edge_rest_angle, builder.edge_bending_properties):
            if angle:
                self.assertGreater(props[0], 100.)
                result.extend(e['panel'] for e in seam[:2] if '_collar_' in e['panel'])
            elif not standing:
                self.assertEqual(props, (100., 10.))
        return sorted(result)

    def test_roll_uses_cloth_distance_and_excludes_stand(self):
        specs = {'leaf': {'collar_role': 'fall'}, 'base': {'collar_role': 'stand'}}
        seams = [[{'panel': 'leaf'}, {'panel': 'base'}]]
        rows = ['stitch_0,stitch_2', 'stitch_0', 'leaf', 'leaf', 'base']
        builder = SimpleNamespace(spring_indices=[0, 2, 1, 2, 2, 3, 1, 4, 4, 3],
                                  spring_rest_length=[1., 3., 2., .1, .1])
        self.assertEqual(fall_anchors(builder, seams, rows, specs, [2, 3]), [(2, 0), (3, 0)])
        specs['leaf']['collar_role'] = 'lapel'
        self.assertEqual(fall_anchors(builder, seams, rows, specs, [2, 3]), [])

    def test_roll_direction_and_release(self):
        import warp as wp
        import numpy as np
        wp.init()
        dressing = CollarDressing([1, 3], 'cpu', True, [(1, 0), (3, 2)])
        state = SimpleNamespace(
            particle_q=wp.array([[0., 100., -8.], [0., 104., -8.],
                                 [0., 95., 8.], [0., 99., 8.]], dtype=wp.vec3, device='cpu'),
            particle_qd=wp.zeros(4, dtype=wp.vec3, device='cpu'))
        dressing.update(120, 1 / 600)
        dressing.apply(state)
        velocities = state.particle_qd.numpy().copy()
        np.testing.assert_array_equal(velocities[[0, 2]], 0.)
        self.assertLess(velocities[1, 2], 0.)
        self.assertGreater(velocities[3, 2], 0.)
        self.assertTrue((velocities[[1, 3], 1] < 0).all())
        dressing.update(dressing.release, 1 / 600)
        dressing.apply(state)
        np.testing.assert_array_equal(state.particle_qd.numpy(), velocities)

    def test_dressing_release(self):
        self.assertEqual([CollarDressing.strength(i) for i in (0, 40, 80, 120, 240, 290, 340, 500)],
                         [0., 0., .5, 1., 1., .5, 0., 0.])

    def test_only_shared_stitches_bend(self):
        builder = SimpleNamespace(edge_indices=[(3, 4, 0, 1), (3, 4, 1, 2)],
                                  edge_rest_angle=[0., 0.],
                                  edge_bending_properties=[(100., 10.)] * 2)
        seams = [[{'panel': 'left_collar_front'}, {'panel': 'left_ftorso'}, 'right_wrong'],
                 [{'panel': 'right_ftorso'}, {'panel': 'right_collar_front'}, 'right_wrong']]
        ids, flat = apply_collar_folds(builder, seams, ['stitch_0,stitch_2', 'stitch_0', 'stitch_1',
                                                   'left_collar_front', 'left_ftorso'])
        self.assertFalse(flat)
        self.assertEqual(ids, [3])
        self.assertGreater(builder.edge_rest_angle[0], 0.)
        self.assertEqual(builder.edge_rest_angle[1], 0.)

    def test_flat_lapel(self):
        self.assertEqual(self.folded_panels('SimpleLapel'),
                         ['left_collar_back', 'left_collar_front',
                          'right_collar_back', 'right_collar_front'])

    def test_standing_lapel(self):
        self.assertEqual(self.folded_panels('SimpleLapel', True),
                         ['left_collar_front', 'right_collar_front'])

    def test_rounded_collar(self):
        self.assertEqual(self.folded_panels('PeterPan', True), self.folded_panels('SimpleLapel'))

    def test_shirt_collar_folds_on_the_stand(self):
        self.assertEqual(self.folded_panels('ShirtCollar'), sorted(
            side + '_collar_' + part for side in ('left', 'right')
            for part in ('front', 'back', 'fall_front', 'fall_back')))

    def test_roles_and_shoulder_transition_ignore_names(self):
        specs = {'a': {'collar_role': 'lapel'}, 'b': {'collar_role': 'stand'}, 'c': {}}
        seams = [[{'panel': 'a'}, {'panel': 'b'}], [{'panel': 'c'}, {'panel': 'a'}]]
        rows = ['stitch_0,stitch_1', 'stitch_1', 'stitch_1', 'stitch_0', 'a', 'b', 'c']
        hinges = [(4, 6, 0, 1), (4, 6, 1, 2), (4, 5, 0, 3)]
        builder = SimpleNamespace(edge_indices=hinges, edge_rest_angle=[0.] * 3,
                                  edge_bending_properties=[(100., 10.)] * 3)
        ids, flat = apply_collar_folds(builder, seams, rows, specs)
        self.assertEqual(ids, [4])
        self.assertFalse(flat)
        first, second, shoulder = builder.edge_rest_angle
        self.assertTrue(0 < first < second)
        self.assertEqual(shoulder, 0.)
        faces = [(0, 3, 4), (0, 3, 5), (0, 1, 6)]
        self.assertEqual(turnover_faces(seams, specs, rows, faces), {0})

    def test_consistent_shading_across_standing_shoulder(self):
        design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        design['meta']['upper']['v'] = 'Shirt'
        design['sleeve']['sleeveless']['v'] = True
        component = design['collar']['component']
        component['style']['v'] = 'SimpleLapel'
        component['lapel_standing']['v'] = True
        body = BodyParameters('assets/bodies/mean_all.yaml')
        pattern = MetaGarment('standing', body, design).assembly()
        with TemporaryDirectory() as tmp:
            pattern.serialize(Path(tmp), to_subfolder=False, with_3d=False, with_text=False)
            mesh = BoxMesh(Path(tmp) / 'standing_specification.json', 1.)
            mesh.load()
        rows = [row if isinstance(row, str) else ','.join(row)
                for row in mesh.stitch_segmentation]
        self.assertEqual(mesh.pattern['panels']['left_collar_front']['collar_role'], 'lapel')
        flip = turnover_faces(mesh.pattern['stitches'], mesh.pattern['panels'], rows, mesh.faces)
        self.assertTrue(flip)
        corrected = [face[::-1] if i in flip else face for i, face in enumerate(mesh.faces)]
        self.assertTrue(trimesh.Trimesh(mesh.vertices, corrected, process=False).is_winding_consistent)

    def test_other_styles(self):
        for style in (None, 'Turtle', 'Mandarin', 'Hood2Panels'):
            with self.subTest(style=style):
                self.assertEqual(self.folded_panels(style), [])


if __name__ == '__main__':
    import unittest
    unittest.main()
