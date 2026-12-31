from io import BytesIO
from unittest import TestCase

import numpy as np
import trimesh

from pygarment.fabric import Fabric
from pygarment.meshgen.render.textile import textile_mesh


class TextileTests(TestCase):
    def setUp(self):
        self.mesh = trimesh.Trimesh([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]],
                                    [[0, 1, 2], [2, 3, 0]], process=False)
        self.mesh.visual = trimesh.visual.TextureVisuals(uv=self.mesh.vertices[:, :2] / 10 + .3)

    def test_ribs_leave_source_and_edges_unchanged(self):
        original = self.mesh.vertices.copy()
        result = textile_mesh(self.mesh, Fabric(construction='rib knit'))
        self.assertGreater(len(result.faces), len(self.mesh.faces))
        np.testing.assert_array_equal(self.mesh.vertices, original)
        self.assertGreater(result.vertices[:, 2].max(), .1)
        boundary = result.edges_unique[np.bincount(result.edges_unique_inverse) == 1]
        np.testing.assert_allclose(result.vertices[boundary, 2], 0.)

    def test_scale_only_changes_mapping(self):
        a = textile_mesh(self.mesh, Fabric(construction='jersey'))
        b = textile_mesh(self.mesh, Fabric(construction='jersey', stitch_scale=200))
        np.testing.assert_allclose(a.visual.uv, b.visual.uv * 2)
        np.testing.assert_allclose(a.vertices, b.vertices)
        with self.assertRaises(ValueError):
            Fabric(stitch_scale=0)

    def test_maps_round_trip(self):
        maps = []
        for kind in ('woven', 'jersey', 'rib knit'):
            detailed = textile_mesh(self.mesh, Fabric(construction=kind))
            data = BytesIO(detailed.export(file_type='glb'))
            material = trimesh.load_mesh(data, file_type='glb').visual.material
            self.assertIsNotNone(material.baseColorTexture)
            self.assertIsNotNone(material.normalTexture)
            maps.append(material.normalTexture.tobytes())
        self.assertEqual(len(set(maps)), 3)

    def test_prints_keep_normals_and_physics(self):
        from pygarment.fabric import PRINTS
        colors = set()
        for style in PRINTS:
            recipe = Fabric(base_color='#112233', accent_color='#ffccee',
                            print_style=style, repeat_cm=2)
            result = textile_mesh(self.mesh, recipe)
            self.assertEqual(recipe.material(), Fabric().material())
            self.assertIsNotNone(result.visual.material.normalTexture)
            colors.add(result.visual.material.baseColorTexture.tobytes())
        self.assertEqual(len(colors), len(PRINTS))
        for kwargs in [dict(print_style='missing'), dict(repeat_cm=0),
                       dict(base_color='invalid'), dict(accent_color='')]:
            with self.assertRaises(ValueError):
                Fabric(**kwargs)

    def test_fair_isle_orientation_preserves_stitch_scale(self):
        fabric = Fabric(print_style='fair isle', construction='jersey', repeat_cm=14)
        chest = textile_mesh(self.mesh, fabric, face_names=np.array(['left_ftorso']*2))
        arm = textile_mesh(self.mesh, fabric, face_names=np.array(['left_sleeve_f']*2))
        np.testing.assert_allclose(np.ptp(chest.visual.uv, axis=0), np.ptp(arm.visual.uv, axis=0))
        self.assertGreater(arm.visual.uv[0, 1], arm.visual.uv[1, 1])

    def test_matching_seam(self):
        mesh = trimesh.Trimesh([[x,y,0] for start in (0,1) for x in (start,start+1)
                                for y in (0,1,2)],
                               [[a+i for i in face] for a in (0,6) for face in
                                [(0,3,1),(1,3,4),(1,4,2),(2,4,5)]], process=False)
        uv = mesh.vertices[:, :2].copy()
        uv[6:, 0] += 3
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv / 8)
        printed = textile_mesh(mesh, Fabric(print_style='flowers'))
        np.testing.assert_allclose(printed.visual.uv[3:6], printed.visual.uv[6:9])
        np.testing.assert_allclose(mesh.visual.uv, uv / 8)
