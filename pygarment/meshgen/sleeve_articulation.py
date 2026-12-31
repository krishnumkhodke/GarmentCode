"""Opt-in elbow shaping for GarmentCode's two-panel sleeves in Warp XPBD.

Changes longitudinal spring rest lengths, like easing the inside of a bent
sleeve and allowing more cloth over the outer elbow. The flat paper pattern,
mass, stiffness and all transverse rest lengths are unchanged.
"""
from pathlib import Path

import igl
import numpy as np


def _sleeve_pieces(box_obj, panels, segmentation):
    """Recover each panel's own flat coordinates, including sewn vertices."""
    vertices, uv, _, faces, tex_faces, _ = igl.readOBJ(str(box_obj))
    if not uv.size or tex_faces.shape != faces.shape or tex_faces.min() < 0:
        return
    labels = np.full(len(vertices), '', dtype=object)
    for name, indices in segmentation.items():
        if name != 'stitch':
            labels[indices] = name
    # Each panel has its own UV island. Seam vertices have different texture
    # indices on either side, even though they share a single particle.
    _, islands = igl.facet_components(tex_faces)
    mapping = np.zeros(len(uv), dtype=int)
    mapping[tex_faces] = faces
    for island in np.unique(islands):
        tex_ids = np.unique(tex_faces[islands == island])
        particles = mapping[tex_ids]
        owners = set(labels[particles]) - {''}
        if len(owners) != 1:
            continue
        name = owners.pop()
        if name not in panels or not name.endswith(('_sleeve_f', '_sleeve_b')):
            continue
        outline = np.asarray(panels[name]['vertices'], dtype=float)
        extent = np.ptp(outline, axis=0)
        coords = uv[tex_ids]
        span = np.ptp(coords, axis=0)
        if np.any(extent < 1.e-6) or np.any(span < 1.e-6):
            continue
        flat = (coords - coords.min(axis=0)) * (extent / span)
        # Standard SleevePanel is authored from the cuff (x = 0) inward,
        # with mirrored axes on the opposite side. Measure x from the cap.
        if name.startswith('right_'):
            flat[:, 0] = extent[0] - flat[:, 0]
        yield name, particles, flat, igl.edges(faces[islands == island])


def _elbow_strain(flat, joints, front):
    """Relative length change along the sleeve axis at each material point."""
    x, y = flat.T
    upper, lower = np.diff(joints, axis=0)
    lengths = np.linalg.norm([upper, lower], axis=1)
    if lengths.min() < 1.e-6:
        return None
    upper /= lengths[0]
    lower /= lengths[1]
    # Only a bend towards the front compresses the front sleeve. A straight
    # arm lifted sideways should not acquire a crease.
    forward = np.array([0., 0., 1.]) - upper * upper[2]
    if np.linalg.norm(forward) < 1.e-6:
        return None
    forward /= np.linalg.norm(forward)
    flex = np.arctan2(lower @ forward, lower @ upper)
    cap = x[y < 1.e-5].min()
    cuff = np.ptp(y[x >= x.max() - 1.e-5])
    # Some length at the head of the sleeve wraps over the shoulder.
    elbow = lengths[0] + min(.21 * cap, .13 * lengths[0])
    if abs(flex) < .04 or x.max() <= elbow or x.max() - cap < 1.e-5 or cuff < 1.e-5:
        return None
    width = y.max() + (cuff - y.max()) * np.clip((x - cap)/(x.max() - cap), 0., 1.)
    fraction = (y.max() - y) / width
    across = np.sin(np.pi * np.clip(fraction, 0., 1.))
    length = .90 * lengths.min()
    blend = np.clip((.64 - np.abs(x - elbow)/length) / .28, 0., 1.)
    blend = blend * blend * (3. - 2. * blend)
    # At distance r from a bend's centreline, the arc changes by r * angle.
    # The two-panel half-circumference gives the radius as width / pi.
    strain = flex * width / (length * np.pi) * across * blend
    strain[x <= cap] = 0.
    return -strain if front else strain


def apply_sleeve_articulation(builder, box_obj, panels, segmentation, landmarks,
                              *, strength=.65, scale=100.):
    """Set up elbow ease once on a new Warp ModelBuilder, before finalize().

    Pass a mapping of side to shoulder, elbow and wrist positions in metres.
    Returns the count of affected springs. A zero strength, missing landmarks
    or an above-elbow sleeve leaves every constraint untouched.
    """
    if not (0. <= strength <= 1.):
        raise ValueError('Sleeve articulation strength must be between zero and one')
    if not strength or not landmarks or not Path(box_obj).is_file():
        return 0
    if not any(name.endswith(('_sleeve_f', '_sleeve_b')) for name in panels):
        return 0
    edges = np.asarray(builder.spring_indices, dtype=int).reshape(-1, 2)
    original = np.asarray(builder.spring_rest_length, dtype=float).copy()
    lengths = original.copy()
    edge_ids = {tuple(sorted(pair)): index for index, pair in enumerate(edges)}
    for name, particles, flat, tris in _sleeve_pieces(box_obj, panels, segmentation):
        side = name.split('_', 1)[0]
        if side not in landmarks or name not in (side + '_sleeve_f', side + '_sleeve_b'):
            continue
        joints = np.asarray(landmarks[side], dtype=float) * scale
        if joints.shape != (3, 3) or not np.isfinite(joints).all():
            continue
        strain = _elbow_strain(flat, joints, name.endswith('_f'))
        if strain is None:
            continue
        # Selecting edges by triangle membership keeps unrelated attachments
        # and fasteners out of the rest metric.
        lookup = np.full(max(int(edges.max(initial=-1)), int(particles.max())) + 1, -1, int)
        lookup[particles] = np.arange(len(flat))
        included = np.asarray([idx for edge in tris
                               if (idx := edge_ids.get(tuple(sorted(edge)))) is not None], int)
        i, j = lookup[edges[included]].T
        dx, dy = (flat[i] - flat[j]).T
        factor = 1. + np.clip(.5 * strength * (strain[i] + strain[j]), -.25, .25)
        projected = np.hypot(dx * factor, dy)
        rest = np.hypot(dx, dy)
        lengths[included] = original[included] * np.divide(
            projected, rest, out=np.ones_like(rest), where=rest > 1.e-8)
    changed = np.abs(lengths - original) > 1.e-7
    if changed.any():
        values = np.where(changed, lengths, original)
        builder.spring_rest_length[:] = values.tolist()
    return int(changed.sum())
