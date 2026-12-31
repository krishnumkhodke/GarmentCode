"""Re-usable closures for two fabric panels. All dimensions are centimetres."""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

import pygarment as pyg


class PlacketError(ValueError):
    pass


def button_pair(values):
    """Shared styles and fit checks for plackets, flaps and individual closures."""
    try:
        button = pyg.Button((0, 0), values.get('diameter', 1.2),
                            values.get('thickness', 0.25), values.get('shape', 'round'),
                            values.get('color', 'ivory'))
        hole = pyg.Buttonhole((0, 0), values.get('hole_length', 1.6),
                              values.get('hole_width', 0.15), values.get('orientation', 'vertical'))
    except ValueError as error:
        raise PlacketError(str(error)) from error
    if hole.length < button.diameter:
        raise PlacketError('Buttonhole length must accommodate the button diameter')
    return button, hole


def add_pair(component, carrier, cover, style, button_position, hole_position, fastened):
    button, hole = style
    stud = carrier.add_feature(replace(button, position=button_position))
    slit = cover.add_feature(replace(hole, position=hole_position))
    component.fastening_rules.append(pyg.ButtonClosure(stud, slit, fastened))


def rectangle(name, width, length, origin, rotation):
    strip = pyg.Panel(name)
    strip.edges = pyg.EdgeSeqFactory.from_verts(
        [0, 0], [width, 0], [width, length], [0, length], loop=True)
    strip.separate_preview = True
    strip.rotation = rotation
    strip.translation = np.asarray(origin, dtype=float)
    return strip


class ButtonPlacket(pyg.Component):
    """Edge-attached strips. Supply opposing edges, first running bottom to top."""

    def __init__(self, right, left, settings, *, name='front_placket'):
        super().__init__(name)
        values = {key: param['v'] for key, param in settings.items()}
        width = values.get('width', 3.0)
        count = values.get('count', 6)
        top = values.get('top_margin', 3.0)
        bottom = values.get('bottom_margin', 3.0)
        button_side = values.get('button_side', 'right')
        button, hole = button_pair(values)
        # Older callers supplied the two garment halves directly.
        openings = [part if isinstance(part, pyg.Interface) else part.interfaces['front_in']
                    for part in (right, left)]
        if any(len(edge.edges) != 1 for edge in openings):
            raise PlacketError('Each placket needs a single straight opening edge')
        height = min(opening.edges.length() for opening in openings)
        span = height - top - bottom
        horizontal = hole.orientation == 'horizontal'
        required_width = max(button.diameter, hole.length if horizontal else hole.width)
        required_height = max(button.diameter, hole.width if horizontal else hole.length)
        if not isinstance(count, int) or count < 1 or button_side not in ('left', 'right'):
            raise PlacketError('Choose a positive count and a left or right button side')
        if width <= required_width:
            raise PlacketError('Widen the placket to fit the button and buttonhole')
        if min(top, bottom) <= required_height / 2 or span < 0 or (count > 1 and span <= (count - 1) * required_height):
            raise PlacketError('Buttons do not fit this opening. Reduce count or adjust margins.')

        for side, opening in zip(('right', 'left'), openings):
            host = opening.panel[0]
            edge = opening.edges[0]
            start, end = (edge.start, edge.end) if side == 'right' else (edge.end, edge.start)
            along = np.subtract(end, start)
            if not np.isclose(np.linalg.norm(along), edge.length()):
                raise PlacketError('The placket attachment must be straight')
            angle = np.arctan2(-along[0], along[1])
            rotation = host.rotation * Rotation.from_euler('z', angle)
            depth = 0 if side == button_side else 0.5
            origin = host.point_to_3D(start) + rotation.apply([-width / 2, 0, depth])
            sign = -1 if side == 'right' else 1
            host.translate_by(rotation.apply([sign * width / 2, 0, depth]))
            # Preserve the original front panel IDs in previously saved designs.
            panel_name = f'{side}_placket' if name == 'front_placket' else f'{name}_{side}'
            strip = rectangle(panel_name, width, edge.length(), origin, rotation)
            attachment = strip.edges[3 if side == 'right' else 1]
            strip.interfaces['attachment'] = pyg.Interface(strip, attachment)
            self.subs.append(strip)
            self.stitching_rules.append((opening, strip.interfaces['attachment']))

        carrier, cover = self.subs if button_side == 'right' else reversed(self.subs)
        for index, y in enumerate(np.linspace(height - top, bottom, count)):
            center = (width / 2, float(y))
            closed = values.get('fastened', True) and index >= values.get('open_top', 0)
            add_pair(self, carrier, cover, (button, hole), center, center, closed)
