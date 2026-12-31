# Fabric presets

Restart the local GUI, select a garment in Meta, and turn on **Fabric → Enabled**.
Choose a primary fiber and construction. Blend percent is the percentage
of the second fiber. For 65% cotton and 35% polyester, select cotton, select
polyester under Blend fiber and set Blend percent to 35. Zero uses just the
primary fiber. A disabled or missing Fabric section preserves the existing
simulation YAML and sewing pattern.

## Drafting

Adjust cut changes the width multiplier of the Shirt before the front
and back panels are constructed. Woven keeps 100%, jersey uses 94% and
rib knit uses 90%. Shoulder, armhole and neckline calculations then run
on those panels. For example, an initial 1.05 width becomes 0.987 with
jersey. This can produce negative ease, where relaxed cloth is narrower
than the body. The cut adjustment leaves the editable design untouched.
Disable it to compare identical patterns. FittedShirt and lower garments
keep their original drafting rules. Recheck narrow shoulders, attached
pockets and epaulettes after reducing width.

## Code

Start with a full design so that the GUI metadata is also retained.

```python
from pathlib import Path
import yaml
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment

design = yaml.safe_load(Path('assets/design_params/default.yaml').read_text())['design']
design['meta']['upper']['v'] = 'Shirt'
fabric = design['fabric']
fabric['enabled']['v'] = True
fabric['fiber']['v'] = 'cotton'
fabric['blend_fiber']['v'] = 'polyester'
fabric['blend_percent']['v'] = 35
fabric['construction']['v'] = 'rib knit'
fabric['adjust_cut']['v'] = True
shirt = MetaGarment('rib', BodyParameters('assets/bodies/mean_all.yaml'), design)
pattern = shirt.assembly()
print(pattern.pattern['fabric'])
print(shirt.fabric.material())
```

Regenerate the specification when changing fabric. The JSON carries the
recipe, so a standalone simulation can resolve it without the design YAML.
Editing the JSON recipe alone cannot redraft the panel vertices.
The effective material is recorded in sim.stats.fabric under the garment
name in sim_props.yaml. Each outfit layer can have its own recipe.

## Limits and tuning

The swatches in pygarment/fabric.py are illustrative, uncalibrated values
for this Warp solver. They linearly interpolate density, collision radius,
body contact friction, stretch spring stiffness, bending stiffness and
surface roughness. Construction then scales stiffness and collision radius.
Other simulation settings such as damping and mesh resolution stay under
the simulation YAML. The GUI and outfit GLBs use the surface roughness.

The solver approximates each fabric as a continuous surface with equal
stretch stiffness in all directions. It does not simulate individual yarn loops.
Validate against measured swatches before using this for production sizing.

The statistics YAML rounds some floats for display. Use the recipe in the specification JSON to reconstruct full precision.

## Surface detail

With Fabric enabled, Surface detail gives the draped GUI model, outfit GLB
and still renders a woven or knitted finish. Switch it off to inspect the
original colored panels. Stitch scale changes the visible repeat size from
50% to 200%. It does not redraft the garment or change the simulation.

The color and normal maps repeat in panel coordinates. Rib knit also adds
raised columns to a subdivided display copy in centimeters, fading out at
seams and openings. Subdivision stops at four levels or before a level
would exceed 450,000 faces. Very dense inputs use the maps alone.
The simulated OBJ and its vertex IDs are unchanged. Inspect close layers
for visual clipping because the added relief is outside the collision solve.

## Colors and prints

In Fabric, turn on Enabled and Surface detail. Choose a base and accent with
the pickers, or enter six-digit hex colors. A blank base inherits the outfit
layer color or the single garment's default teal. Select the print and drape
the garment. Each outfit layer can have its own recipe.

For example, these settings update an existing design dictionary.

```python
for key, value in dict(enabled=True, surface_detail=True, base_color='#172850',
                       accent_color='#fff3cf', print_style='horizontal stripes',
                       repeat_cm=6).items():
    design['fabric'][key]['v'] = value
```

Prints are baked into the GLB color texture. The repeat (2–16 cm) rounds to
whole stitch tiles independently along each axis. Matching seam vertices
with a constant UV offset align automatically, prioritizing longer seams.
Curved joins, gathers and closed loops can still interrupt the print.
These settings leave the sewing pattern and simulation mesh unchanged.

## Waist cuff

Choose **Meta → WB → WaistCuff**. With **Pants**, the top opening is
drafted without darts and gathered into the band. The ankle cuffs are
independent. The Waistband controls are as follows.

- **Width** is the band height as a fraction of the waist-to-hip distance.
- **Cuff reduction percent** subtracts up to 12% from the body circumference
  at the band's upper edge. This replaces the regular Waist multiplier.
- **Pants gather percent** sets the pants opening relative to the cut cuff.
  For example, 135 gathers 108 cm into an 80 cm band. Other bottom styles
  retain their own waist shaping.

With surface detail enabled the waist cuff displays rib knit by default.
Without a waist override it uses the base fabric physics. The shorter sewn
band supplies tension. There is no separate elastic cord.

## Panel fabrics

Enable **Fabric**, then open **Panel fabrics**. Enable **Waist** for an
existing waistband or **Ankles** for both pants cuffs, and choose the
primary fiber, blend and construction in each group. These controls do
not add panels. To draft the joggers, select Pants, WaistCuff and the
CuffBand ankle style. Switching a group off restores base physics. Older
presets open with both switches off.

For example, after loading a full preset with these controls, use the
following code to assign rib knit at the waist and ankles. The garment
keeps its original cut and colors.

```python
body = BodyParameters('assets/bodies/mean_all.yaml')
for key, blend in [('waist', 0), ('ankles', 50)]:
    group = design['panel_fabrics'][key]
    for field, value in dict(enabled=True, fiber='cotton', blend_fiber='polyester',
                             blend_percent=blend, construction='rib knit').items():
        group[field]['v'] = value
pants = MetaGarment('joggers', body, design)
spec = pants.assembly().pattern
print(spec['panel_fabrics'])
```

Use the exact keys from `spec['panels']` to override individual panels in
Python. These settings take precedence over the groups. A partial recipe
inherits remaining values. A full Fabric object replaces the recipe.
The specification stores the resolved recipes. Keep the Python call for
redrafting exact-name overrides, since the GUI edits groups only.

```python
pants = MetaGarment('joggers', body, design, panel_fabrics={
    'pant_f_l': {'fiber': 'linen', 'blend_percent': 0},
})
```

Regenerate the BoxMesh with the specification. The accompanying
`*_face_panels.json` lists one owner for each OBJ triangle in order.
Keep the file with that mesh. The simulation records local coefficients
in `sim.stats.panel_materials` in `sim_props.yaml`. Renderers use the same
ownership map for surface detail. Rendering can be turned off independently
of the simulation using Surface detail.

- Each vertex receives a third of each incident triangle's rest area
  times that triangle's fabric density.
- A shared vertex uses the largest adjacent collision radius. Stretch
  springs and bending hinges use the mean stiffness of adjacent triangles.
- Warp contact friction, damping and attachment settings remain global.
  Rib knit permits more stretch than jersey in these illustrative presets.
  It does not automatically increase waistband tension.

For fabric-enabled designs this also corrects a mass offset in the pinned
Warp sewing builder, which passed collision radius as initial particle mass.
The new code sets mass and radius separately, so older fabric-enabled
designs may drape differently. Designs with Fabric disabled keep the
original simulation path.

## Weathered leather

In Fabric, enable the recipe, choose **Leather** under Fiber and keep
**Woven** as the neutral construction setting. Set Blend percent to zero
for the full hide preset. Use **Surface detail** for color variation,
fine grain and varying roughness. Blank Base color gives chocolate brown
(`#613F2D`). Stitch scale at 100 gives a 45 cm tile for unprinted leather.
Printed panels fit an integer number of print repeats into a grain tile.
The renderer uses hide grain for woven panels containing at least 50%
leather. Knit panels retain their knit detail. For separately simulated
ribbed cuffs, override both the fiber and construction, for example
`Fabric(fiber='wool', construction='rib knit', base_color='#543425')`.

The leather preset approximates a heavier, stiffer sheet in Warp. Its
coefficients are illustrative. The grain and dye wear are procedural
surface maps and do not change the simulated mesh or respond to motion.
