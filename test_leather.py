"""Regression tests for leather panel recipes and GLB material maps."""
from io import BytesIO
from pathlib import Path
from unittest import TestCase

import numpy as np
import trimesh
import yaml

from pygarment.fabric import Fabric
from pygarment.meshgen.render.leather import REPEAT_CM
from pygarment.meshgen.render.textile import textile_mesh


class LeatherTests(TestCase):
    def setUp(self):
        self.mesh = trimesh.Trimesh([[0, 0, 0], [45, 0, 0], [0, 45, 0]], [[0, 1, 2]], process=False)
        self.mesh.visual = trimesh.visual.TextureVisuals(uv=self.mesh.vertices[:, :2] / 48)

    def test_gui_and_solver(self):
        design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        for group in [design['fabric'], *design['panel_fabrics'].values()]:
            for key in ('fiber', 'blend_fiber'):
                self.assertIn('leather', group[key]['range'])
        design['fabric']['fiber']['v'] = 'leather'
        design['fabric']['enabled']['v'] = True
        recipe = Fabric.from_design(design)
        self.assertTrue(recipe.leather_surface)
        self.assertGreater(recipe.properties().garment_edge_ke, Fabric().properties().garment_edge_ke)
        self.assertFalse(Fabric(fiber='leather', construction='rib knit').leather_surface)
        self.assertFalse(Fabric(fiber='leather', blend_percent=70).leather_surface)
        self.assertTrue(Fabric(blend_fiber='leather', blend_percent=70).leather_surface)

    def test_periodic_material_glb(self):
        result = textile_mesh(self.mesh, Fabric(fiber='leather'))
        np.testing.assert_allclose(result.visual.uv, self.mesh.vertices[:, :2] / REPEAT_CM)
        export = BytesIO(result.export(file_type='glb'))
        material = trimesh.load_mesh(export, file_type='glb').visual.material
        self.assertEqual(material.metallicFactor, 0.)
        for tex in (material.baseColorTexture, material.normalTexture, material.metallicRoughnessTexture):
            self.assertEqual(tex.size, (1024, 1024))
            data = np.asarray(tex, float)
            self.assertGreater(data.std(axis=(0, 1)).max(), 2)
            for axis in (0, 1):
                # A repeat boundary should have the same contrast as neighboring pixels.
                diff = np.abs(data - np.roll(data, 1, axis))
                self.assertLess(diff.take(0, axis=axis).mean(), 1.35 * diff.mean())

    def test_print_and_dye_preserve_grain(self):
        maps = []
        for style in ('solid', 'gingham', 'fair isle'):
            recipe = Fabric(fiber='leather', base_color='#8f0d17', print_style=style)
            material = textile_mesh(self.mesh, recipe).visual.material
            maps.append(material.baseColorTexture.tobytes())
            self.assertEqual(material.normalTexture.size, material.baseColorTexture.size)
        self.assertEqual(len(set(maps)), 3)
