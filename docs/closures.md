# Buttons and patch pockets

Choose Shirt or FittedShirt in the local configurator. Enable Pocket and select
left, right or both from the wearer's perspective. Inset measures from the
front center edge to the near edge of the patch. Drop measures down from the
front neckline at that edge to the pocket mouth. All distances are in cm.
Reduce the width or move the pocket if it intersects an armhole or dart.

The Buttons section controls the shirt front. Pocket has independent controls
for the flap button, including whether it exists and whether it is fastened.
A horizontal hole follows the panel's local X axis and a vertical one follows Y.
Older designs omit both sections and start with both disabled.

## Attach two existing panels

Use local coordinates on each panel. The parent component must include both
panels somewhere in its assembly tree. No placket is needed for this example.

```python
from assets.garment_programs.plackets import add_pair, button_pair

style = button_pair(dict(diameter=1.2, orientation='horizontal', hole_length=1.6))
add_pair(parent, patch, flap, style, button_position=(4, 7.25),
         hole_position=(4, 1.75), fastened=True)
```

For a full pocket, add a uniquely named component to a parent that already
contains the host panel. Supply an upper left point in the host's local
coordinates and settings in the design YAML format.

```python
from assets.garment_programs.pockets import PatchPocket

parent.subs.append(PatchPocket('cargo', host, (5, 15), design['pocket']))
```

For strips on opposing straight edges, use
`ButtonPlacket(first_interface, second_interface, design['buttons'], name='cuff')`.
Use one edge per interface, running in opposite directions. This shifts each
host panel sideways by half the strip width and offsets the cover layer.

## How to inspect a simulation

- The specification stores panel features, internal paths, surface seams and
  fastening rules. The SVG shows dashed placement lines. Each segment of an
  internal path binds to one ordered boundary edge. A U-shaped seam leaves the
  pocket mouth free. A second seam holds just the top of the flap.
- BoxMesh cuts rectangular slots and writes particle indices to the features
  JSON. Ordinary surface seams use sewing springs in Warp.
- Each simulation substep treats the four corners as a reinforced rim. A
  fastened button can slide along it up to half the difference between hole
  length and width. An open button moves freely. This approximates the shank
  and does not simulate pushing a solid button through the hole.
- The OBJ stores cloth. The GUI's GLB adds the button heads and rim trim.
  Run `python -m unittest test_buttons` to check the implementation.

## Pocket layers

New PatchPocket patterns mark the U-shaped seam with layer 1 and the flap
hinge with layer 2. Regenerate older patterns and box meshes to include these
tags. Untagged seams keep the spring model. For buttoned pockets enable
`filter_buttonhole_contacts` in the simulation YAML to match the validation run.

Each sewn vertex follows its matched shirt vertex with clearance along a
neighboring triangle normal. The offset is 2.5 fabric radii for the pocket
and 5 for the flap. Only these paired contacts are excluded automatically.
The panels keep separate meshes so no edge needs three adjacent faces.

For free vertices, the initial closest shirt triangle and barycentric coordinates
define a moving reference. At each substep the solver corrects inward crossings
of the reference plane, removes 1.5% of excess lift and damps relative velocity
by 8%. The mouth and flap lower edge can lift and slide. This approximates a
pressed pocket on a flat panel. It biases the flap toward the shirt even when
unbuttoned, and cannot model a pocket held wide open by contents. The attachment
is one-way, so seam tension does not feed back into the shirt via this constraint.
Normal cloth contact and the button solver remain active.

The whole garment must pass its usual stopping check. Each patch and flap
must also average below the configured moving percentage over the last 100
frame transitions. Frame and time limits still apply.

## Experimental local self-contact filters

Set either option under `sim.config.options` in the simulation YAML. Both
default to false. Keep the normal triangle-particle and edge-edge collision
switches enabled.

```yaml
filter_buttonhole_contacts: true
filter_surface_seam_contacts: false
```

After each Warp collision pass, GarmentCode marks specific entries in
`point_tri_contact_filter` and `edge_contact_filter` before XPBD. A point
against a face is skipped if the point is paired with any face vertex.
Two edges are skipped if a pair connects their endpoints. Warp's prior
exclusions stay in place. Body contact, particle-particle contact, sewing
springs and button projection are unchanged.

- Buttonholes use the four rim vertices and vertices of triangles touching
  them. Within each hole, all vertices of this region are paired. Edges
  leading directly out of it also pair their two endpoints. The two sides
  of a narrow opening can otherwise generate contacts at rest.
  A fastened hole includes one more ring within the perforated panel.
  Across layers, the filter only pairs the first ring around the shank
  with the first ring around its own slit. The slot constraint handles this
  contact. Opening the button removes these extra exclusions.
- Surface seams pair only the matched particles in `surface_pairs`. This
  option extends the exclusion to ordinary internal seams too.

These switches use the GarmentCode Warp fork's internal contact buffers.
Only the CPU path has been tested. They can allow local penetration. Tests
used separate unfastened placket and pocket cases with projection off.
To run the regression tests use `python -m unittest test_contact_filter test_buttons`.
