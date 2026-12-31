# Centered epaulettes

Choose Shirt or FittedShirt under Meta, then enable Epaulettes. The side names
refer to the wearer. Strapless bodices have no supporting seam. Older presets
and the default design leave epaulettes disabled.

* Width spans the shoulder seam equally toward front and back.
* Arm inset places the sewn base inward from the armhole.
* Neck clearance reserves space from the neckline end of the seam to the tab
  tip in the flat pattern. The button sits farther toward the arm. The solver
  uses the nearest shared shoulder particle for the stud, so mesh resolution
  and draping affect the final clearance.
* Vertical places the buttonhole along the tab. Horizontal runs across it.
  Keep the hole at least as long as the button diameter. If the shoulder is
  too short, reduce the neckline width or adjust margins and closure size.

All dimensions are in centimeters. To change an existing full design in Python
before constructing MetaGarment, use the following settings.

```python
design['meta']['upper']['v'] = 'Shirt'
tabs = design['epaulettes']
tabs['enabled']['v'] = True
tabs['tip']['v'] = 'rectangular'
tabs['neck_clearance']['v'] = 1.8
```

## Construction and simulation

Each tab is one panel. Its base is attached to two internal lines with a
9 mm unstitched bridge over the shoulder seam. Its tip is buttoned through a
meshed slot. Rebuild the specification and box mesh when changing the design.

The split layer assumes two matching straight segments on the local X axis
of the strip, with positive Y toward the neck. Mesh generation maps each
side to its own host triangles using the 2D pattern coordinates. During
simulation the sewn points follow their hosts at the layer clearance.
Free vertices have a soft position and velocity bias toward the mapped
surface to approximate a reinforced strip. The sliding button constraint
still runs. Only the split layer's slots automatically receive local contact
filtering. This model does not simulate an unbuttoned or freely dangling tab.
