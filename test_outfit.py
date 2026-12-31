from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import trimesh
import yaml

from drape_outfit import read_layers
from gui.gui_pattern import GUIPattern
from pygarment.meshgen.outfit import drape_outfit


class OutfitTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / 'outfit'
        self.design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
        self.design['meta']['upper']['v'] = 'Shirt'

    def test_snapshots(self):
        state = GUIPattern.__new__(GUIPattern)
        state.paths_3d = state.outfit_folder = None
        state.inner_designs = []
        state.design_params = self.design
        self.design['shirt']['width']['v'] = 1.02
        state.add_inner_layer()
        self.design['shirt']['width']['v'] = 1.19
        self.assertEqual(state.inner_designs[0]['shirt']['width']['v'], 1.02)
        state.remove_inner_layer()
        self.assertFalse(state.inner_designs)
        self.assertFalse(state.is_in_3D)

    def test_output_safety(self):
        with self.assertRaises(ValueError):
            drape_outfit([self.design], self.output)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            drape_outfit([self.design] * 2, self.output)

    @patch('pygarment.meshgen.outfit.BoxMesh')
    @patch('pygarment.meshgen.outfit.run_sim')
    def test_order_and_export(self, simulate, box):
        previous = []
        box.return_value.name = 'test'

        def simulate_layer(name, props, paths, **kwargs):
            self.assertEqual(list(kwargs['inner_layers']), previous)
            trimesh.creation.box().export(paths.g_sim)
            if previous:
                props['sim']['stats']['layer_intersections'] = {name: [1] * len(previous)}
            previous.append(paths.g_sim)

        simulate.side_effect = simulate_layer
        issues = drape_outfit([self.design] * 3, self.output)
        self.assertEqual(len(issues), 3)
        body, designs = read_layers([self.output / 'outfit.yaml'])
        self.assertEqual(body, 'mean_all')
        self.assertEqual(designs, [self.design] * 3)
        self.assertEqual(len(set(previous)), 3)
        scene = trimesh.load(self.output / 'outfit.glb', force='scene')
        self.assertEqual(len(scene.geometry), 3)
        for path in previous:
            self.assertTrue((path.parent / 'sim_props.yaml').exists())

    @patch('pygarment.meshgen.outfit.BoxMesh')
    @patch('pygarment.meshgen.outfit.run_sim')
    def test_failed_layer_stops_stack(self, simulate, box):
        box.return_value.name = 'layer_01'

        def timeout(name, props, paths, **kwargs):
            props.add_fail('sim', 'simulation_timeout', name)
            paths.g_sim.touch()

        simulate.side_effect = timeout
        with self.assertRaisesRegex(RuntimeError, 'simulation_timeout'):
            drape_outfit([self.design] * 2, self.output)
        simulate.assert_called_once()
        self.assertFalse((self.output / 'outfit.glb').exists())


if __name__ == '__main__':
    import unittest
    unittest.main()
