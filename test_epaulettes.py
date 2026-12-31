"""Regression tests for a tab supported by both halves of a shoulder."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import yaml

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from assets.garment_programs.plackets import PlacketError
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.contact_filter import exclusion_table
from pygarment.meshgen.feature_mapping import split_layer_bindings


class TestEpaulettes(TestCase):
    def setUp(self):
        self.body = BodyParameters('assets/bodies/mean_all.yaml')
        self.design = yaml.safe_load((Path(__file__).parent / 'assets/design_params/default.yaml').read_text())['design']
        self.design['meta']['upper']['v'] = 'Shirt'
        self.tabs = self.design['epaulettes']
        self.tabs['enabled']['v'] = True

    def build(self):
        return MetaGarment('test', self.body, self.design).assembly()

    def test_old_presets_and_disabled(self):
        self.tabs['enabled']['v'] = False
        disabled = self.build().pattern
        del self.design['epaulettes']
        self.assertEqual(disabled['panels'], self.build().pattern['panels'])
        self.assertNotIn('surface_seams', disabled)

    def test_rectangular_sleeveless(self):
        self.tabs['tip']['v'] = 'rectangular'
        self.design['sleeve']['sleeveless']['v'] = True
        self.design['collar']['width']['v'] = 0
        with TemporaryDirectory() as root:
            self.build().serialize(Path(root), to_subfolder=False, with_3d=False,
                                   with_text=False, view_ids=False)
            mesh = BoxMesh(Path(root) / 'test_specification.json', 1.)
            mesh.load()
            layers = mesh.pattern['surface_seams']
            bindings = split_layer_bindings(mesh, layers)
            self.assertEqual(len(layers), 4)
            self.assertEqual(len(bindings), 2)
            pairs = {b: a for a, b in mesh.surface_pairs}
            self.assertEqual(len(pairs), len(mesh.surface_pairs))
            for side in ('left', 'right'):
                name = side + '_epaulette_strip'
                front, back = side + '_ftorso', side + '_btorso'
                stud = mesh.feature_anchors[front][0]['triangle'][0]
                # The stud belongs to a welded shoulder particle, not a
                # duplicate interior button vertex or a neckline corner.
                stitch, = mesh.stitch_segmentation[stud]
                self.assertTrue(stitch.startswith('stitch_'))
                refs = mesh.pattern['stitches'][int(stitch.split('_')[1])]
                self.assertEqual({ref['panel'] for ref in refs[:2]}, {front, back})
                self.assertEqual(len(bindings[name]), len(mesh.panels[name].panel_vertices))
                attached = set()
                for child, triangle, weights in bindings[name]:
                    self.assertAlmostEqual(sum(weights), 1.)
                    self.assertGreaterEqual(min(weights), -1e-5)
                    if child in pairs:
                        self.assertEqual(triangle[np.argmax(weights)], pairs[child])
                        attached.add(mesh.stitch_segmentation[pairs[child]])
                self.assertEqual(attached, {front, back})

    def test_side_tip_and_orientation(self):
        self.tabs['side']['v'] = 'right'
        self.tabs['orientation']['v'] = 'horizontal'
        self.design['meta']['upper']['v'] = 'FittedShirt'
        pattern = self.build().pattern
        self.assertEqual(len(pattern['surface_seams']), 2)
        tab = pattern['panels']['right_epaulette_strip']
        self.assertEqual(tab['features'][0]['orientation'], 'horizontal')
        self.assertEqual(len(tab['vertices']), 7)
        self.assertNotIn('left_epaulette_strip', pattern['panels'])

    def test_invalid_fit(self):
        self.tabs['neck_clearance']['v'] = 10
        with self.assertRaises(PlacketError):
            self.build()

    def test_only_filter_split_slots_by_default(self):
        features = dict(layer_bindings={'strip': []}, anchors={
            'strip': [{'rim': [0, 1, 2, 3]}], 'other': [{'rim': [4, 5, 6, 7]}]})
        offsets, ids = exclusion_table(features, 8, [], buttonholes=False, surface_seams=False)
        self.assertEqual(set(ids), {0, 1, 2, 3})
        self.assertEqual(offsets[4], offsets[-1])
