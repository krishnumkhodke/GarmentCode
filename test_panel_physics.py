"""Exercise panel materials on real sewn meshes and finalized Warp arrays."""
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import warp as wp
import yaml

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.garment import Cloth
from pygarment.meshgen.sim_config import PathCofig, SimConfig


class PanelPhysicsTests(TestCase):
    def setUp(self):
        self.body = BodyParameters('assets/bodies/mean_all.yaml')
        design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        design['meta']['bottom']['v'] = 'Pants'
        design['meta']['wb']['v'] = 'WaistCuff'
        design['pants']['rise']['v'] = .8
        design['pants']['cuff']['type']['v'] = 'CuffBand'
        design['fabric']['enabled']['v'] = True
        design['fabric']['construction']['v'] = 'jersey'
        self.design = design

    def build_cloth(self, garment):
        wp.init()
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        paths = PathCofig(root, root, garment.name, body_name='mean_all')
        paths.in_design_params.write_text(yaml.safe_dump({'design': self.design}))
        garment.assembly().serialize(root, to_subfolder=False, with_text=False,
                                     with_3d=False, view_ids=False)
        props = yaml.safe_load(Path('assets/Sim_props/gui_sim_props.yaml').read_text())['sim']['config']
        props['resolution_scale'] = 1.6
        box = BoxMesh(paths.in_g_spec, props['resolution_scale'])
        box.load()
        box.serialize(paths, store_panels=False, uv_config={'dpi': 30})
        return Cloth(garment.name, SimConfig(props), paths)

    def test_waist_ankles_and_shared_seams(self):
        for key, fiber in [('waist', 'wool'), ('ankles', 'polyester')]:
            group = self.design['panel_fabrics'][key]
            group['enabled']['v'] = True
            group['fiber']['v'] = fiber
            group['construction']['v'] = 'rib knit'
        garment = MetaGarment('pants', self.body, self.design)
        waist = replace(garment.fabric, fiber='wool', construction='rib knit')
        ankles = replace(waist, fiber='polyester')
        recipes = {'wb_front': waist, 'wb_back': waist}
        recipes.update({f'pant_{side}_cuff_{piece}': ankles for side in 'lr' for piece in 'fb'})

        cloth = self.build_cloth(garment)
        self.assertEqual(cloth.pattern['panel_fabrics'], {k: asdict(v) for k, v in recipes.items()})
        owners = json.loads(cloth.paths.g_face_panels.read_text())
        self.assertEqual(len(owners), len(cloth.f_cloth))
        self.assertEqual(set(owners), set(cloth.pattern['panels']))
        labels = cloth.paths.g_mesh_segmentation.read_text().splitlines()
        model = cloth.model
        radii = np.zeros(model.particle_count)
        edges = defaultdict(list)
        materials = {}
        for face, owner in zip(cloth.f_cloth, owners):
            for vertex in face:
                if not labels[vertex].startswith('stitch'):
                    self.assertEqual(labels[vertex], owner)
            material = recipes.get(owner, garment.fabric).properties()
            materials[tuple(face)] = material
            radii[face] = np.maximum(radii[face], material.fabric_thickness)
            for edge in combinations(sorted(face), 2):
                edges[edge].append(material)

        np.testing.assert_allclose(model.particle_radius.numpy(), radii)
        self.assertAlmostEqual(model.particle_max_radius, radii.max())
        # Warp groups sewing triangles separately. Look up by vertices, not row.
        # Inverse rest matrices encode twice the rest area in their determinant.
        triangles = model.tri_indices.numpy()
        areas = .5 / np.linalg.det(model.tri_poses.numpy())
        mass = np.zeros(model.particle_count)
        for face, area in zip(triangles, areas):
            mass[face] += materials[tuple(face)].fabric_density * area / 3
        np.testing.assert_allclose(model.particle_mass.numpy(), mass, rtol=1e-5)
        np.testing.assert_allclose(model.particle_inv_mass.numpy(), 1 / mass, rtol=1e-5)

        # The test must actually cover a shared edge at both kinds of cuff.
        for cuff in (waist, ankles):
            pair = {garment.fabric.properties(), cuff.properties()}
            self.assertTrue(any(set(neighbors) == pair for neighbors in edges.values()))
        for indices, values, field in (
                (model.spring_indices.numpy().reshape(-1, 2), model.spring_stiffness.numpy(), 'spring_ke'),
                (model.edge_indices.numpy()[:, 2:], model.edge_bending_properties.numpy()[:, 0],
                 'garment_edge_ke')):
            expected = [np.mean([getattr(m, field) for m in edges[tuple(sorted(edge))]])
                        for edge in indices]
            np.testing.assert_allclose(values, expected, rtol=1e-6)

        # The renderer should use the same face ownership as the solver.
        import trimesh
        from pygarment.meshgen.render.textile import textile_parts
        mesh = trimesh.load_mesh(cloth.paths.g_box_mesh)
        parts = textile_parts(mesh, garment.fabric, cloth.paths)
        self.assertEqual(len(parts), 3)
        expected = [recipe.properties().roughness for recipe in (garment.fabric, waist, ankles)]
        actual = [part.visual.material.roughnessFactor for part in parts]
        np.testing.assert_allclose(sorted(actual), sorted(expected))
        self.assertEqual(len(parts[0].faces), sum(name not in recipes for name in owners))

        cloth.frame = 0
        cloth.run_frame()
        self.assertTrue(np.isfinite(cloth.current_verts).all())

        # A stale face map must fail closed instead of shifting overrides.
        cloth.paths.g_face_panels.write_text(json.dumps(owners[:-1]))
        with self.assertRaisesRegex(ValueError, 'face|Face'):
            Cloth(garment.name, cloth.config, cloth.paths)

    def test_global_fabric_uses_real_thickness_and_rest_area(self):
        del self.design['panel_fabrics']
        self.design['meta']['wb']['v'] = 'StraightWB'
        garment = MetaGarment('jersey', self.body, self.design)
        cloth = self.build_cloth(garment)
        self.assertFalse(cloth.paths.g_face_panels.exists())
        props = garment.fabric.properties()
        model = cloth.model
        np.testing.assert_allclose(model.particle_radius.numpy(), props.fabric_thickness)
        rest_area = (.5 / np.linalg.det(model.tri_poses.numpy())).sum()
        np.testing.assert_allclose(model.particle_mass.numpy().sum(),
                                   props.fabric_density * rest_area, rtol=1e-5)

    def test_legacy_no_fabric_or_panel_map(self):
        del self.design['panel_fabrics'], self.design['fabric']
        self.design['meta']['wb']['v'] = 'StraightWB'
        cloth = self.build_cloth(MetaGarment('legacy', self.body, self.design))
        self.assertFalse(cloth.paths.g_face_panels.exists())
        self.assertNotIn('panel_fabrics', cloth.pattern)
        np.testing.assert_allclose(cloth.model.spring_stiffness.numpy(), cloth.config.spring_ke)
        np.testing.assert_allclose(cloth.model.edge_bending_properties.numpy()[:, 0],
                                   cloth.config.garment_edge_ke)

    def test_named_panel_override_inherits_appearance(self):
        self.design['fabric']['base_color']['v'] = '#606975'
        garment = MetaGarment('pants', self.body, self.design, panel_fabrics={'pant_f_l': {'fiber': 'silk'}})
        self.assertEqual(garment.assembly().pattern['panel_fabrics'],
                         {'pant_f_l': asdict(replace(garment.fabric, fiber='silk'))})
        with self.assertRaises(ValueError):
            MetaGarment('pants', self.body, self.design, panel_fabrics={'typo': {}}).assembly()
