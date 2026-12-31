"""Point features in panel-local centimetres and their optional connections."""
from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np


@dataclass
class Button:
    position: tuple[float, float]
    diameter: float = 1.2
    thickness: float = 0.25
    shape: str = 'round'
    color: str = 'ivory'

    def __post_init__(self):
        if self.shape not in ('round', 'square') or self.color not in ('ivory', 'black', 'brown'):
            raise ValueError('Unknown button shape or color')
        if not all(isfinite(v) and v > 0 for v in (self.diameter, self.thickness)):
            raise ValueError('Button dimensions must be positive')


@dataclass
class Buttonhole:
    position: tuple[float, float]
    length: float = 1.6
    width: float = 0.15
    orientation: str = 'vertical'

    def __post_init__(self):
        if self.orientation not in ('vertical', 'horizontal'):
            raise ValueError('Unknown buttonhole orientation')
        if not 0 < self.width < self.length or not isfinite(self.length):
            raise ValueError('Buttonhole width must be positive and less than length')


def feature_record(feature):
    return dict(asdict(feature), type=type(feature).__name__.lower())


@dataclass
class ButtonClosure:
    button: Button
    buttonhole: Buttonhole
    fastened: bool = True

    def assembly(self):
        return {
            'button': self.button.reference,
            'buttonhole': self.buttonhole.reference,
            'fastened': self.fastened,
        }


class InternalInterface:
    """A polyline of attachment points on the uncut surface of one panel."""

    def __init__(self, panel, index, points):
        self.panel = panel
        self.index = index
        self.points = np.array(points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 2 or len(self.points) < 2:
            raise ValueError('An internal interface needs at least two 2D points')
        if not np.isfinite(self.points).all() or (np.diff(self.points, axis=0) == 0).all(axis=1).any():
            raise ValueError('Invalid internal interface points')

    def bind(self, boundary, *, layer=None):
        """Match consecutive path segments to an ordered list of boundary edges."""
        if len(boundary.edges) != len(self.points) - 1:
            raise ValueError('Supply one boundary edge per internal segment')
        return SurfaceSeam(self, boundary, layer)


@dataclass
class SurfaceSeam:
    target: InternalInterface
    boundary: object
    layer: int = None

    def assembly(self):
        return {
            'panel': self.target.panel,
            'path': self.target.index,
            **({'layer': self.layer} if self.layer is not None else {}),
            'edges': [
                {'panel': panel.name, 'edge': panel.edges.index(edge), 'reverse': bool(flip)}
                for panel, edge, flip in zip(self.boundary.panel, self.boundary.edges,
                                             self.boundary.edges_flipping)
            ],
        }
