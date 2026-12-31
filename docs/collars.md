# Collar construction and draping

Select **Collar → Component → Style** in the GUI, or edit
`design.collar.component.style.v` in a full preset. The neckline controls
describe the opening in the bodice. The component adds fabric around it.
A strapless top has no neckline for a collar.

| Style | Construction | Controls in centimeters |
| --- | --- | --- |
| null | Neckline cut only | No extra panels |
| SimpleLapel | Front leaves turn over. The back can lie flat or stand up. | `depth`, plus the `lapel_standing` switch |
| PeterPan | Rounded front leaves and a curved flat back | `depth` |
| Mandarin | Upright band with separate sloped front ends | `stand_height` |
| ShirtCollar | Pointed outer pieces fold over a separate upright band | `stand_height` for the band and `depth` for the folded fabric |
| Turtle | Continuous upright band on a closed shirt | `depth` |
| Hood2Panels | Two hood panels hang from the neckline | Use the existing relative hood depth and length controls |

For a pointed shirt collar, load the full default YAML, select a shirt
and change the following values before constructing the MetaGarment.

```python
design['meta']['upper']['v'] = 'Shirt'
collar = design['collar']['component']
collar['style']['v'] = 'ShirtCollar'
collar['stand_height']['v'] = 3.0
collar['depth']['v'] = 7
```

## Adding a style

Assign each collar panel a `collar_role` while drafting. The pattern saves
that field separately from the body segmentation label. The solver derives
the fold from the two panels sharing a stitch.

* A `lapel` turns over at its seam with an unmarked bodice. Draft that
  seam with the same right-to-wrong fabric orientation as SimpleLapel.
* A `lapel` meeting a `stand` transitions gradually near the shoulder.
* A `fall` folds along its seam with a `stand`. The stand stays free
  of the temporary dressing force.
* A standalone `band` or `hood` uses the normal cloth solver.
* A seam joining two turned pieces carries them together. A seam with
  a fixed-side piece is excluded from the dressing force.

For a stand and fall, the simulation follows the nearest roll seam vertex
along springs weighted by their rest lengths. Each substep steers the
free cloth outward and down relative to that moving seam. This resolves
the direction ambiguity of the unsigned bend angle. The guide leaves the
stand and tangential motion alone. Lapels retain their radial dressing
force. Both approaches assume an upright body centered on the Y axis.
The dressing force
reaches zero at frame 340. The crease rest angles and bending stiffness
remain active, and the solver checks for settling after release.
Allow at least 346 frames and extra settling time. Changing only the release
frame can interrupt the turn. Set `sim.config.options.enable_collar_folds` to false to compare with
ordinary bending. Rerun pattern generation after changing construction.
Older SimpleLapel specs use their stitch orientation and panel names.

The simulated OBJ reverses the lapel triangle winding for consistent
shading while retaining the original vertex IDs and UV associations.
Check the front, shoulder and back of the drape as well as the collision
counts. Extreme depths, very narrow neck openings or coarse meshes can
still produce poor fits.
