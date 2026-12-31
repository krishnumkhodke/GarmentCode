"""Decorative thread for draped paths in cm. All design dimensions are mm."""
import numpy as np
import trimesh
from PIL import ImageColor

# Each stroke is (start along repeat, start across, end along repeat, end across).
PATTERNS = {
    'running': [[0, 0, 1, 0]],
    'zigzag': [[0, -.5, .5, .5], [.5, .5, 1, -.5]],
    'cross': [[0, -.5, 1, .5], [0, .5, 1, -.5]],
}


def _unit(v):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(size < 1e-10):
        raise ValueError('Degenerate stitch direction or guide')
    return v / size


def strokes(path, guide=None, *, pattern='running', pitch_mm=3.5,
            gap_mm=.55, width_mm=2., rows_mm=(0,)):
    """Return Nx2x3 thread endpoints. Guide is an adjacent path on the cloth."""
    p = np.asarray(path, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Expected a finite Nx3 path with at least two points')
    motif = np.asarray(PATTERNS[pattern] if isinstance(pattern, str) else pattern, float)
    rows = np.asarray(rows_mm, float)
    if (motif.ndim != 2 or motif.shape[1] != 4 or not len(motif)
            or not np.isfinite(motif).all() or np.any(motif[:, ::2] < 0)
            or np.any(motif[:, ::2] > 1)):
        raise ValueError('Each pattern stroke needs two (along, across) pairs with along in [0,1]')
    if (rows.ndim != 1 or not len(rows) or not np.isfinite(rows).all()
            or not np.isfinite([pitch_mm, gap_mm, width_mm]).all()
            or not 0 <= gap_mm < pitch_mm or width_mm < 0):
        raise ValueError('Invalid row offsets, width, pitch or gap')
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-8]
    p = p[keep]
    if len(p) < 2:
        raise ValueError('Empty seam')
    dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    # Fit whole repeats, including at the join on closed seams.
    count = max(1, round(dist[-1] * 10 / pitch_mm))
    if count * len(rows) * len(motif) > 100000:
        raise ValueError('Too many stitches on one path')
    along, across = motif.reshape(-1, 2, 2).transpose(2, 0, 1)
    s = (np.arange(count)[:, None, None] + along) * dist[-1] / count
    offset = (rows[:, None, None, None] + width_mm * across) / 10
    def interpolate(values):
        return np.stack([np.interp(s, dist, col) for col in values.T], axis=-1)
    ends = interpolate(p)[None]
    if np.any(offset):
        g = np.asarray(guide, float)
        if g.shape != (len(keep), 3) or not np.isfinite(g).all():
            raise ValueError('Offset stitches need a matching adjacent guide path')
        ends = ends + offset[..., None] * _unit(interpolate(_unit(g[keep] - p)))
    ends = ends.reshape(-1, 2, 3)
    delta = ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    inset = _unit(delta) * np.minimum(gap_mm / 20, .45 * length)
    return ends + np.stack([inset, -inset], axis=1)


def topstitch(path, guide=None, *, name='Thread', color='#ac8050',
              diameter_mm=.5, **design):
    """Build one indexed mesh for all tapered stitches along a seam."""
    if not np.isfinite(diameter_mm) or diameter_mm <= 0:
        raise ValueError('Expected positive thread diameter')
    a, b = strokes(path, guide, **design).transpose(1, 0, 2)
    axis = _unit(b-a)
    ref = np.eye(3)[np.argmin(abs(axis), axis=1)]
    u = _unit(np.cross(axis, ref))
    v = np.cross(axis, u)
    angle = np.arange(6)[:, None] * np.pi / 3
    ring = (u[:, None]*np.cos(angle) + v[:, None]*np.sin(angle)) * diameter_mm/20
    tip = .12*(b-a)
    points = np.concatenate([a[:, None], (a+tip)[:, None]+ring,
                             (b-tip)[:, None]+ring, b[:, None]], axis=1)
    i = np.arange(6)+1
    j = np.roll(i, -1)
    faces = np.vstack([np.c_[i*0, j, i], np.c_[i, j, i+6],
                       np.c_[j, j+6, i+6], np.c_[i+6, j+6, i*0+13]])
    faces = faces[None] + np.arange(len(a))[:, None, None]*14
    mesh = trimesh.Trimesh(points.reshape(-1, 3), faces.reshape(-1, 3), process=False)
    mat = trimesh.visual.material.PBRMaterial(name=name, baseColorFactor=[
        *ImageColor.getrgb(color), 255], metallicFactor=0., roughnessFactor=.78)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh
