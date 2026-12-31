"""Fabric presets, drafting, serialization and solver isolation."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import yaml

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.fabric import Fabric, FIBERS
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.sim_config import SimConfig


class TestFabric(TestCase):
    def setUp(self):
        self.design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        self.design['meta']['upper']['v'] = 'Shirt'
        self.body = BodyParameters('assets/bodies/mean_all.yaml')

    def garment(self, **settings):
        design = deepcopy(self.design)
        for key, value in settings.items():
            design['fabric'][key]['v'] = value
        return MetaGarment('test', self.body, design)

    def test_legacy(self):
        disabled = self.garment(construction='rib knit').assembly().pattern
        del self.design['fabric']
        self.assertNotIn('fabric', disabled)
        self.assertEqual(disabled['panels'], self.garment().assembly().pattern['panels'])

    def test_blend(self):
        self.assertEqual(Fabric(blend_percent=0).properties(), FIBERS['cotton'])
        self.assertEqual(Fabric(blend_percent=100).properties(), FIBERS['polyester'])
        recipe = Fabric(blend_fiber='silk', blend_percent=25)
        self.assertAlmostEqual(recipe.material()['garment_edge_ke'], 82.5)
        self.assertLess(recipe.properties().roughness, FIBERS['cotton'].roughness)
        for invalid in (dict(blend_percent=-1), dict(blend_percent=101),
                        dict(fiber='unknown'), dict(construction='unknown')):
            with self.assertRaises(ValueError):
                Fabric(**invalid)

    def test_draft_and_reassembly(self):
        base = self.garment().subs[0]
        for knit, factor in [('jersey', .94), ('rib knit', .90)]:
            garment = self.garment(enabled=True, construction=knit)
            for part in ('ftorso', 'btorso'):
                original = getattr(base.right, part).width
                self.assertAlmostEqual(getattr(garment.subs[0].right, part).width, original * factor)
            self.assertEqual(garment.design['shirt']['width'], self.design['shirt']['width'])
            self.assertEqual(garment.assembly().pattern['panels'], garment.assembly().pattern['panels'])

    def test_preserve_cut(self):
        for shirt in ('Shirt', 'FittedShirt'):
            self.design['meta']['upper']['v'] = shirt
            reference = self.garment().assembly().pattern['panels']
            garment = self.garment(enabled=True, construction='jersey', adjust_cut=shirt == 'FittedShirt')
            self.assertEqual(reference, garment.assembly().pattern['panels'])

    def test_asymmetric(self):
        self.design['left']['enable_asym']['v'] = True
        self.design['left']['shirt']['width']['v'] = 1.12
        original = self.garment().subs[0]
        shirt = self.garment(enabled=True, construction='jersey').subs[0]
        for side in ('left', 'right'):
            self.assertAlmostEqual(getattr(shirt, side).ftorso.width,
                                   getattr(original, side).ftorso.width * .94)

    def test_spec_round_trip(self):
        garment = self.garment(enabled=True, construction='jersey', blend_percent=35)
        with TemporaryDirectory() as tmp:
            garment.assembly().serialize(Path(tmp), to_subfolder=False, with_text=False,
                                         with_3d=False, view_ids=False)
            mesh = BoxMesh(Path(tmp) / 'test_specification.json', 1.6)
            mesh.load()
            self.assertEqual(mesh.pattern['fabric'], asdict(garment.fabric))

    def test_independent_solver_settings(self):
        config = yaml.safe_load(Path('assets/Sim_props/gui_sim_props.yaml').read_text())['sim']['config']
        before = deepcopy(config)
        base = SimConfig(config)
        knit = base.with_fabric(Fabric(construction='jersey'))
        silk = base.with_fabric(Fabric(fiber='silk'))
        self.assertLess(knit.spring_ke, base.spring_ke)
        self.assertLess(silk.garment_edge_ke, knit.garment_edge_ke)
        self.assertLess(silk.garment_density, base.garment_density)
        self.assertGreater(knit.garment_radius, base.garment_radius)
        self.assertEqual(silk.spring_kd, base.spring_kd)
        self.assertEqual(config, before)
