"""Run from the repository root with python -m unittest test_buttons."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import yaml

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.fasteners import add_closure_springs
from pygarment.meshgen.feature_mapping import closed_pairs
from assets.garment_programs.plackets import ButtonPlacket
import pygarment as pyg


class TestButtons(TestCase):
    def setUp(self):
        self.body = BodyParameters('assets/bodies/mean_all.yaml')
        self.design = yaml.safe_load(Path('assets/design_params/t-shirt.yaml').read_text())['design']

    def pattern(self, **options):
        self.design['buttons'] = {key: {'v': value} for key, value in options.items()}
        return MetaGarment('shirt', self.body, self.design).assembly()

    def test_legacy_and_disabled(self):
        old = MetaGarment('shirt', self.body, self.design).assembly().pattern
        disabled = self.pattern(enabled=False).pattern
        self.assertEqual(old['panels'], disabled['panels'])
        self.assertNotIn('fastenings', disabled)

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            self.pattern(enabled=True, width=1, orientation='horizontal')
        with self.assertRaises(ValueError):
            self.pattern(enabled=True, count=100)

    def test_single_button_reversed(self):
        pattern = self.pattern(enabled=True, count=1, button_side='left',
                               shape='square', fastened=False)
        pair, = pattern.pattern['fastenings']
        self.assertEqual(pair['button']['panel'], 'left_placket')
        self.assertFalse(pair['fastened'])
        self.assertIn('rect', pattern.get_svg('preview.svg', False, False).tostring())

    def test_placket_assembled_before_host(self):
        # Reproduce the order that previously attached the left strip to the hem.
        self.design['buttons'] = {'enabled': {'v': True}}
        shirt = MetaGarment('shirt', self.body, self.design).subs[0]
        stitches = shirt.placket.assembly().pattern['stitches']
        for half in (shirt.left, shirt.right):
            opening = half.interfaces['front_in']
            host = opening.panel[0]
            index = host.edges.index(opening.edges[0])
            self.assertIn({'panel': host.name, 'edge': index}, [s[0] for s in stitches])
        shirt.assembly()
        self.assertEqual(stitches, shirt.placket.assembly().pattern['stitches'])

    def test_button_head_uses_rim_when_neighbor_folds(self):
        from pygarment.meshgen.render.features import _head_frame
        points = np.array([[0., 0., -.2], [-1., -.1, 0.], [1., -.1, 0.],
                           [1., .1, 0.], [-1., .1, 0.], [-1., -.1, 1.]])
        hole = dict(rim=[1, 2, 3, 4], orientation='horizontal',
                    triangle=[1, 2, 5], basis=[[2., 0.], [0., 1.]])
        # Equal opposing folds cancel, leaving the broad flat face.
        points = np.vstack([points, [-1., -.1, -1.], [0., -1., 0.]])
        faces = np.array([[1, 2, 5], [1, 2, 6], [2, 1, 7]])
        _, axes = _head_frame({'triangle': [0]}, hole, points, faces)
        np.testing.assert_allclose(axes, np.eye(3))

    def test_horizontal_closure_mesh(self):
        pattern = self.pattern(enabled=True, count=4, open_top=1, orientation='horizontal')
        self.assertEqual(len(pattern.pattern['fastenings']), 4)
        self.assertEqual(len(pattern.pattern['panels']['left_placket']['features']), 4)
        self.assertNotIn({'left_ftorso', 'right_ftorso'}, [
            {pair[0]['panel'], pair[1]['panel']} for pair in pattern.pattern['stitches']])
        with TemporaryDirectory() as folder:
            pattern.serialize(Path(folder), to_subfolder=False, with_3d=False, with_text=False, view_ids=False)
            mesh = BoxMesh(Path(folder) / 'shirt_specification.json')
            mesh.load()
        data = dict(anchors=mesh.feature_anchors, fastenings=mesh.pattern['fastenings'])
        pairs = list(closed_pairs(data))
        self.assertEqual(len(pairs), 3)
        positions = np.asarray(mesh.vertices)
        for button, hole in pairs:
            corners = positions[hole['rim']]
            np.testing.assert_allclose(corners.mean(axis=0)[:2], positions[button['triangle'][0]][:2], atol=1e-6)
            self.assertAlmostEqual(np.ptp(corners[:, 0]), hole['length'])
            self.assertAlmostEqual(np.ptp(corners[:, 1]), hole['width'])
            # Each side of a true opening borders only one face.
            for a, b in zip(hole['rim'], np.roll(hole['rim'], 1)):
                self.assertEqual(sum(a in face and b in face for face in mesh.faces), 1)

    def test_both_pockets_and_front(self):
        self.design['pocket'] = {'enabled': {'v': True}, 'side': {'v': 'both'},
                                 'fastened': {'v': False}}
        pattern = self.pattern(enabled=True, count=2)
        self.assertEqual(len(pattern.pattern['surface_seams']), 4)
        for seam in pattern.pattern['surface_seams']:
            panel = seam['edges'][0]['panel']
            self.assertEqual(seam['layer'], 2 if panel.endswith('_flap') else 1)
        self.assertEqual(len(pattern.pattern['fastenings']), 4)
        with TemporaryDirectory() as folder:
            pattern.serialize(Path(folder), to_subfolder=False, with_3d=False, with_text=False, view_ids=False)
            mesh = BoxMesh(Path(folder) / 'shirt_specification.json')
            mesh.load()
        self.assertGreater(len(mesh.surface_pairs), 4)
        for i, j in mesh.surface_pairs:
            np.testing.assert_allclose(mesh.vertices[i][:2], mesh.vertices[j][:2], atol=1e-5)
        for seam in pattern.pattern['surface_seams']:
            if len(seam['edges']) == 3:
                self.assertEqual([edge['edge'] for edge in seam['edges']], [3, 0, 1])
        self.assertEqual(len(list(closed_pairs(dict(anchors=mesh.feature_anchors,
                                                     fastenings=mesh.pattern['fastenings'])))), 2)

    def test_named_plackets_on_horizontal_openings(self):
        root = pyg.Component('example')
        for name in ('cuff_a', 'cuff_b'):
            openings = []
            for side, edge in enumerate((0, 2)):
                panel = pyg.Panel(f'{name}_{side}')
                panel.edges = pyg.EdgeSeqFactory.from_verts([0, 0], [12, 0], [12, 5], [0, 5], loop=True)
                root.subs.append(panel)
                openings.append(pyg.Interface(panel, panel.edges[edge]))
            root.subs.append(ButtonPlacket(*openings, {'count': {'v': 1}}, name=name))
        result = root.assembly().pattern
        self.assertEqual(len(result['panels']), 8)
        self.assertEqual(len(result['fastenings']), 2)

    def test_slot_projection(self):
        from types import SimpleNamespace
        import warp as wp
        from pygarment.meshgen.fasteners import SlidingClosures

        wp.init()
        for vertical, fastened in [(False, True), (True, True), (False, False)]:
            data = {
                'anchors': {'patch': [{'triangle': [0, 5, 6]}],
                            'flap': [{'rim': [1, 2, 3, 4], 'length': 2., 'width': .2}]},
                'fastenings': [{'button': {'panel': 'patch', 'feature': 0},
                                'buttonhole': {'panel': 'flap', 'feature': 0},
                                'fastened': fastened}]}
            # Deliberately stretch the rim and pull the stud beyond its end.
            points = np.array([[2, 1, 0], [-2, -.1, 0], [2, -.1, 0],
                               [2, .1, 0], [-2, .1, 0]], dtype=np.float32)
            if vertical:
                points[:, :2] = points[:, :2] @ [[0, 1], [-1, 0]]
            state = SimpleNamespace(particle_q=wp.array(points.copy(), dtype=wp.vec3, device='cpu'),
                                    particle_qd=wp.zeros(5, dtype=wp.vec3, device='cpu'))
            SlidingClosures(data, 'cpu').apply(state, .1)
            result = state.particle_q.numpy()
            rim = result[1:]
            self.assertAlmostEqual(np.linalg.norm(rim[0] - rim[1]), 2., places=5)
            if fastened:
                expected = [0, .9, -.1] if vertical else [.9, 0, -.1]
                np.testing.assert_allclose(result[0] - rim.mean(0), expected, atol=1e-6)
            else:
                np.testing.assert_allclose(result[0], points[0])

    def test_legacy_point_closure(self):
        from unittest.mock import Mock
        from types import SimpleNamespace

        data = {'anchors': {'a': [{'triangle': [1, 2, 3]}], 'b': [{'triangle': [4, 5, 6]}]},
                'fastenings': [{'fastened': True, 'button': {'panel': 'a', 'feature': 0},
                                'buttonhole': {'panel': 'b', 'feature': 0}}]}
        builder = Mock()
        config = SimpleNamespace(garment_radius=0.1, spring_ke=50000, spring_kd=10)
        add_closure_springs(builder, data, config)
        builder.add_sewing_spring.assert_called_once_with(1, 4, 0.2, 50000, 10, control=0.0)
