"""A continuous shoulder tab with a split base seam and a central button."""
import numpy as np
from scipy.spatial.transform import Rotation

import pygarment as pyg
from assets.garment_programs.plackets import PlacketError, add_pair, button_pair, rectangle


class Epaulette(pyg.Component):
    def __init__(self, side, half, settings):
        super().__init__(side + '_epaulette')
        values = {k: p['v'] for k, p in settings.items()}
        width = values.get('width', 3.2)
        inset = values.get('arm_inset', 0.8)
        clearance = values.get('neck_clearance', 1.8)
        tip_style = values.get('tip', 'pointed')
        if tip_style not in ('pointed', 'rectangular'):
            raise PlacketError('Choose a pointed or rectangular epaulette')
        pointed = tip_style == 'pointed'
        hosts = (half.ftorso, half.btorso)
        shoulders = []
        for host in hosts:
            edge, = host.interfaces['shoulder'].edges
            outer, inner = sorted(np.array([edge.start, edge.end]), key=lambda p: -abs(p[0]))
            along = (inner - outer) / np.linalg.norm(inner - outer)
            shoulders.append((outer + inset * along, along, edge.length()))
        length = min(s[2] for s in shoulders) - inset - clearance
        style = button_pair(values)
        button, hole = style
        extent = max(button.diameter, hole.length)
        center = length - extent / 2 - (0.95 if pointed else 0.55)
        if width < extent + 0.6 or center < extent / 2 + 0.6 or min(inset, clearance) <= 0:
            raise PlacketError('Insufficient shoulder space. Narrow the neckline or reduce tab margins or button size.')

        # Lay the strip across the box shoulder, local Y pointing toward the neck.
        base, along, _ = shoulders[0]
        across = np.array([0., 0., np.sign(along[0])])
        axis = np.r_[along, 0.]
        normal = np.cross(across, axis)
        origin = np.mean([host.point_to_3D(s[0]) for host, s in zip(hosts, shoulders)], axis=0)
        rotation = Rotation.from_matrix(np.column_stack((across, axis, normal)))
        strip = rectangle(self.name + '_strip', width, length,
                          origin - width / 2 * across + 0.45 * normal, rotation)
        self.strip = strip
        # Leave a short bridge over the joined edge. Each half has its own
        # interior stitch path, with no multiply constrained center particle.
        mid = width / 2
        cuts = [0., mid - 0.45, mid + 0.45, width]
        tip = ([[width, length - .8], [mid, length], [0., length - .8]]
               if pointed else [[width, length], [0., length]])
        strip.edges = pyg.EdgeSeqFactory.from_verts(*[[x, 0.] for x in cuts], *tip, loop=True)
        # The front lies on the positive Z side of the shoulder.
        segments = (0, 2) if across[2] < 0 else (2, 0)
        for index, host, (start, direction, _) in zip(segments, hosts, shoulders):
            down = np.array([direction[1], -direction[0]]) * np.sign(direction[0])
            points = [start + abs(x - mid) * down for x in cuts[index:index+2]]
            path = host.add_internal_interface(points)
            self.surface_seams.append(path.bind(pyg.Interface(strip, strip.edges[index]), layer=1))
        add_pair(self, half.ftorso, strip, style, tuple(base + center * along),
                 (mid, center), True)
