from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import trimesh
import yaml

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.render.textile import textile_parts
from pygarment.meshgen.sim_config import PathCofig


class WaistCuffTests(TestCase):
    def setUp(self):
        self.body = BodyParameters('assets/bodies/mean_all.yaml')
        self.design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        self.design['meta']['bottom']['v'] = 'Pants'
        self.design['meta']['wb']['v'] = 'WaistCuff'
        self.design['pants']['rise']['v'] = .8
        self.design['fabric']['enabled']['v'] = True
        self.design['fabric']['construction']['v'] = 'jersey'

    def garment(self):
        return MetaGarment('test', self.body, deepcopy(self.design))

    def test_negative_ease_and_gathers(self):
        for percent in (110, 135, 150):
            self.design['waistband']['pants_gather_percent']['v'] = percent
            cuff, pants = self.garment().subs
            length = cuff.interfaces['bottom'].edges.length()
            self.assertAlmostEqual(length, self.body['waist'] * .95)
            self.assertAlmostEqual(pants.interfaces['top'].edges.length(), length * percent / 100)
            self.assertEqual(len(pants.right.back.interfaces['top'].edges), 1)

    def test_existing_waistbands(self):
        for name in ('StraightWB', 'FittedWB', None):
            self.design['meta']['wb']['v'] = name
            before = self.garment().assembly().pattern
            self.assertNotIn('ribbed_panels', before)
            self.design['waistband']['pants_gather_percent']['v'] = 110
            self.design['waistband']['cuff_reduction_percent']['v'] = 12
            self.assertEqual(before['panels'], self.garment().assembly().pattern['panels'])

    def test_ribbed_band_only(self):
        with TemporaryDirectory() as temp:
            src = Path(temp)
            garment = self.garment()
            garment.assembly().serialize(src, to_subfolder=False, with_text=False,
                                         with_3d=False, view_ids=False)
            paths = PathCofig(src, src, 'test', body_name='mean_all')
            box = BoxMesh(paths.in_g_spec, 1.6)
            box.load()
            box.serialize(paths, store_panels=False, uv_config={'dpi': 30})
            paths.g_sim = paths.g_box_mesh
            mesh = trimesh.load_mesh(paths.g_sim)
            original = mesh.vertices.copy()
            pants, band = textile_parts(mesh, garment.fabric, paths)
            self.assertEqual(band.visual.material.name, 'rib knit')
            self.assertEqual(pants.visual.material.name, 'jersey')
            self.assertAlmostEqual(band.bounds[0, 1], pants.bounds[1, 1], places=4)
            np.testing.assert_array_equal(original, mesh.vertices)
