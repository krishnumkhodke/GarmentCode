import json
import unittest
import numpy as np
import trimesh
from pygarment.fabric import Fabric
from pygarment.meshgen.render.textile import textile_mesh, textile_parts
from pygarment.meshgen.render.thickness import panel_shell
from assets.garment_programs.meta_garment import MetaGarment
import test_panel_physics as fixtures


class ThicknessTests(unittest.TestCase):
    def test_geometry(self):
        m = trimesh.Trimesh([[0,0,0],[2,0,0],[2,2,0],[0,2,0]], [[0,1,2],[0,2,3]], process=False)
        m.visual = trimesh.visual.TextureVisuals(uv=m.vertices[:, :2]/4)
        for fiber in ('cotton','leather'):
            shell = textile_mesh(m,Fabric(fiber=fiber,thickness_mm=1.6))
            self.assertTrue(shell.is_volume)
            self.assertAlmostEqual(shell.volume,.64)
            self.assertAlmostEqual(shell.extents[2],.16)
            np.testing.assert_equal(shell.visual.uv[:4],shell.visual.uv[4:])
        plain = textile_mesh(m, Fabric(surface_detail=False, thickness_mm=2))
        self.assertTrue(plain.is_volume)
        self.assertAlmostEqual(plain.extents[2], .2)
        np.testing.assert_equal(panel_shell(m,2,outer_fraction=0).vertices[:4],m.vertices)
        self.assertEqual(len(textile_mesh(m,Fabric()).faces),2)

    def test_validation(self):
        for value in (True,0,-1,float('nan'),float('inf'),'2'):
            with self.assertRaises(ValueError):
                Fabric(thickness_mm=value)
        self.assertEqual(Fabric(construction='rib knit',thickness_mm=3).properties().fabric_thickness,.15)


class DrapeTests(unittest.TestCase):
    setUp = fixtures.PanelPhysicsTests.setUp
    build_cloth = fixtures.PanelPhysicsTests.build_cloth

    def test_panel_override(self):
        self.design['fabric']['thickness_mm']={'v':1.2}
        garment=MetaGarment('thick',self.body,self.design,panel_fabrics={'wb_front':{'thickness_mm':3.2}})
        cloth=self.build_cloth(garment)
        owners=json.loads(cloth.paths.g_face_panels.read_text())
        radii=np.full(cloth.model.particle_count,.06)
        for face,owner in zip(cloth.f_cloth,owners):
            if owner=='wb_front':
                radii[face]=.16
        self.assertTrue(np.any(radii==.16))
        np.testing.assert_allclose(cloth.model.particle_radius.numpy(),radii)
        parts=textile_parts(trimesh.load_mesh(cloth.paths.g_box_mesh),garment.fabric,cloth.paths)
        self.assertEqual({m.metadata['thickness_mm'] for m in parts},{1.2,3.2})
        self.assertTrue(all(m.is_watertight for m in parts))
        cloth.frame=0
        cloth.run_frame()
        self.assertTrue(np.isfinite(cloth.current_verts).all())
