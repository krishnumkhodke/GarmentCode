"""Patch pocket with an independently hinged and buttoned flap."""
import numpy as np
from matplotlib.path import Path

import pygarment as pyg
from assets.garment_programs.plackets import PlacketError, add_pair, button_pair, rectangle


class PatchPocket(pyg.Component):
    def __init__(self, name, host, top_left, settings):
        super().__init__(name)
        values = {key: param['v'] for key, param in settings.items()}
        width = values.get('width', 8.0)
        height = values.get('height', 9.0)
        flap = values.get('flap_depth', 4.0)
        gap = 0.5
        x, y = top_left
        bottom = y - height
        hinge = y + gap
        style = button_pair(values) if values.get('button', True) else None
        extent = max(style[0].diameter, style[1].length) if style else 0
        if min(width, flap - gap) <= extent or height < flap:
            raise PlacketError('Increase pocket width, height or flap depth to fit the closure')
        # Check the whole rectangle, including possible intersections with darts.
        outline = np.array([v for edge in host.edges for v in edge.linearize(24).verts()])
        border = Path(np.vstack([outline, outline[0]]))
        footprint = Path([[x, bottom], [x + width, bottom], [x + width, hinge],
                          [x, hinge], [x, bottom]])
        if not border.contains_path(footprint) or border.intersects_path(footprint, filled=False):
            raise PlacketError('Pocket crosses a panel edge or dart. Adjust size or placement.')

        self.patch = rectangle(f'{name}_patch', width, height,
                               host.point_to_3D([x, bottom, 0.45]), host.rotation)
        self.flap = rectangle(f'{name}_flap', width, flap,
                              host.point_to_3D([x, hinge - flap, 0.95]), host.rotation)
        # Trace left side down, bottom across, right side up. Leave the mouth free.
        sides = pyg.Interface(self.patch, [self.patch.edges[i] for i in (3, 0, 1)])
        top = pyg.Interface(self.flap, self.flap.edges[2])
        outline = host.add_internal_interface([(x, y), (x, bottom), (x + width, bottom), (x + width, y)])
        fold = host.add_internal_interface([(x + width, hinge), (x, hinge)])
        self.surface_seams = [outline.bind(sides, layer=1), fold.bind(top, layer=2)]
        if style:
            inset = (flap - gap) / 2
            add_pair(self, self.patch, self.flap, style, (width / 2, height - inset),
                     (width / 2, inset), values.get('fastened', True))
