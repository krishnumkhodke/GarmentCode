# Bent elbows in Warp

Use this option on long, two-piece sleeves that bunch up inside a forward-bent elbow. It changes the rest lengths of the cloth springs during model construction. The default strength is zero. Existing simulations keep their previous behaviour until the setting is enabled.

Merge the following setting into the existing simulation configuration.

```yaml
sim:
  config:
    options:
      sleeve_articulation: 0.65
```

For a Python caller, set the option before constructing the cloth.

```python
cfg = props['sim']['config']
cfg['options']['sleeve_articulation'] = 0.65
cloth = Cloth(name, SimConfig(cfg), paths)
print(cloth.articulated_springs)
```

Choose a strength between 0 and 1 inclusive. Try 0.65 first. Reduce it if the front of the sleeve pulls taut. Check the opening width, armhole, placement and collision margins separately if the whole arm still looks baggy.

## Input

For `body.obj`, put `body.arm_landmarks.json` alongside the OBJ. Each side has three points in order from shoulder to elbow to wrist. Use the body's coordinate system and units, normally metres, with Y up and Z forward. Use the landmarks of the body actually being simulated. See [the MPFB example](../assets/bodies/mpfb_male.arm_landmarks.json).

The implementation uses each standard `left_sleeve_f`, `left_sleeve_b`, `right_sleeve_f` and `right_sleeve_b` panel's UV island to recover longitudinal and transverse directions. A missing side, an above-elbow sleeve or a straight arm receives no correction. A count of zero is expected with the option disabled or the sidecar missing. For an unexpectedly low count, check the panel names, UVs, arm lengths and units.

## Effect and limits

The front panel gets less longitudinal length inside the bend. The back gets more length around its outer radius. The effect tapers toward the shoulder, cuff and seams, with a local longitudinal change limited to 25% in either direction. The 2D pattern, stiffness, mass, transverse lengths and closure constraints stay unchanged. Each new builder receives the correction once, before fasteners are attached.

This is a rest-pose treatment. It never edits the body or generates extra mesh thickness. It does not automatically redraft cuffs, adjust initial placement, resolve interlayer penetration or update landmarks during animation. If another script modifies the same spring lengths, disable one of the two adjustments.

Run the focused checks from the GarmentCode checkout.

```sh
.venv/bin/python -m unittest test_sleeve_articulation
```
