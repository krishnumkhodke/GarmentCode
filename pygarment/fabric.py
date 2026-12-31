"""Garment and panel fabric recipes. Values are illustrative Warp tuning parameters."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from math import isfinite
import re

PRINTS = ('solid', 'horizontal stripes', 'vertical stripes', 'diagonal stripes',
          'gingham', 'plaid', 'polka dots', 'chevron', 'flowers', 'fair isle')


def validate_thickness(value):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError('Thickness must be a positive finite number in millimetres')


def valid_color(value):
    return isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value) is not None



@dataclass(frozen=True)
class FabricProperties:
    fabric_density: float
    fabric_thickness: float
    fabric_friction: float
    spring_ke: float
    garment_edge_ke: float
    roughness: float


# Woven reference swatches. Thickness is the collision radius in scene units.
FIBERS = {
    # Hide uses the neutral woven multipliers for an unknitted panel.
    'leather': FabricProperties(1.65, .15, .58, 65000., 245., .55),
    'cotton': FabricProperties(1., .10, .50, 50000., 100., .85),
    'silk': FabricProperties(.70, .10, .32, 41000., 30., .32),
    'linen': FabricProperties(1.12, .11, .55, 62000., 175., .89),
    'wool': FabricProperties(1.35, .14, .62, 42000., 135., .95),
    'polyester': FabricProperties(.85, .09, .38, 55000., 65., .58),
}


@dataclass(frozen=True)
class Construction:
    stretch_stiffness: float
    bending_stiffness: float
    thickness: float
    width_reduction: float


CONSTRUCTIONS = {
    'woven': Construction(1., 1., 1., 0.),
    'jersey': Construction(.52, .45, 1.15, .06),
    'rib knit': Construction(.36, .62, 1.35, .10),
}


@dataclass(frozen=True)
class Fabric:
    fiber: str = 'cotton'
    blend_fiber: str = 'polyester'
    blend_percent: float = 0
    construction: str = 'woven'
    adjust_cut: bool = True
    surface_detail: bool = True
    stitch_scale: int = 100
    base_color: str = ''
    accent_color: str = '#fff3d6'
    print_style: str = 'solid'
    repeat_cm: int = 6
    thickness_mm: float | None = None

    def __post_init__(self):
        if self.thickness_mm is not None:
            validate_thickness(self.thickness_mm)
        if self.base_color != '' and not valid_color(self.base_color):
            raise ValueError('Base color must be blank or #RRGGBB')
        if not valid_color(self.accent_color):
            raise ValueError('Accent color must be #RRGGBB')
        if self.print_style not in PRINTS:
            raise ValueError('Unknown print style')
        if type(self.repeat_cm) is not int or not 2 <= self.repeat_cm <= 16:
            raise ValueError('Print repeat must be an integer from 2 to 16 cm')
        if self.fiber not in FIBERS or self.blend_fiber not in FIBERS:
            raise ValueError('Unknown fabric fiber')
        if self.construction not in CONSTRUCTIONS:
            raise ValueError('Unknown fabric construction')
        if (type(self.blend_percent) not in (int, float) or not isfinite(self.blend_percent)
                or not 0 <= self.blend_percent <= 100):
            raise ValueError('Blend percent must be between 0 and 100')
        if not isinstance(self.adjust_cut, bool):
            raise ValueError('Adjust cut must be a boolean')
        if not isinstance(self.surface_detail, bool):
            raise ValueError('Surface detail must be a boolean')
        if type(self.stitch_scale) not in (int, float) or not 50 <= self.stitch_scale <= 200:
            raise ValueError('Stitch scale must be between 50 and 200 percent')

    @classmethod
    def from_design(cls, design):
        section = design.get('fabric', {})
        if not section.get('enabled', {}).get('v', False):
            return None
        return cls(**{key: value['v'] for key, value in section.items() if key != 'enabled'})

    def for_panels(self, panels, groups, overrides):
        """Resolve GUI groups and then exact-name overrides against assembled panels.

        A partial recipe inherits its remaining values, including print and
        color. A full Fabric replaces the recipe. The cut is already drafted.
        """
        recipes = {}
        for group, prefixes in (('waist', ('wb_',)), ('ankles', ('pant_l_cuff_', 'pant_r_cuff_'))):
            section = groups.get(group, {})
            if not section.get('enabled', {}).get('v', False):
                continue
            recipe = replace(self, **{key: section[key]['v'] for key in
                             ('fiber', 'blend_fiber', 'blend_percent', 'construction', 'thickness_mm')
                             if key in section})
            # Keep inactive GUI settings when a user switches away from pants.
            recipes.update((name, recipe) for name in panels if name.startswith(prefixes))

        for name, values in overrides.items():
            if name not in panels:
                raise ValueError(f'Unknown fabric panel {name!r}')
            if isinstance(values, Fabric):
                recipes[name] = values
            elif isinstance(values, Mapping):
                recipes[name] = replace(recipes.get(name, self), **values)
            else:
                raise TypeError(f'Expected a Fabric or fabric settings for panel {name!r}')
        return recipes

    @property
    def width_scale(self):
        return 1 - CONSTRUCTIONS[self.construction].width_reduction if self.adjust_cut else 1.

    @property
    def leather_surface(self):
        """Show hide grain on unknitted panels with a majority leather recipe."""
        percent = ((100 - self.blend_percent if self.fiber == 'leather' else 0)
                   + (self.blend_percent if self.blend_fiber == 'leather' else 0))
        return self.construction == 'woven' and percent >= 50

    def properties(self):
        a, b = asdict(FIBERS[self.fiber]), asdict(FIBERS[self.blend_fiber])
        t = self.blend_percent / 100
        values = {key: (1 - t) * a[key] + t * b[key] for key in a}
        knit = CONSTRUCTIONS[self.construction]
        values['spring_ke'] *= knit.stretch_stiffness
        values['garment_edge_ke'] *= knit.bending_stiffness
        values['fabric_thickness'] *= knit.thickness
        if self.thickness_mm is not None:
            # Warp particles use a radius in centimetres, not a full width.
            values['fabric_thickness'] = self.thickness_mm / 20
        return FabricProperties(**values)

    def material(self):
        values = asdict(self.properties())
        del values['roughness']
        return values
