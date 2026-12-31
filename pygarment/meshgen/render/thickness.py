"""Build render shells on panel meshes in GarmentCode centimetres."""
import numpy as np
import trimesh

from pygarment.fabric import validate_thickness


def panel_shell(mesh, thickness_mm, *, outer_fraction=.5):
    """Offset both sides of a drape, closing open edges including holes.

    Set outer_fraction=0 to preserve an already decorated outer face.
    None retains the legacy single surface. The input stays unchanged.
    """
    if thickness_mm is None:
        return mesh
    validate_thickness(thickness_mm)
    if not 0 <= outer_fraction <= 1:
        raise ValueError('outer_fraction must be between zero and one')
    if not mesh.is_winding_consistent:
        raise ValueError('Panel faces must have consistent winding')
    normals = mesh.vertex_normals
    if not np.isfinite(normals).all() or np.any(np.linalg.norm(normals, axis=1) < .99):
        raise ValueError('Panel has undefined vertex normals')
    delta = normals * (thickness_mm / 10)
    outside = mesh.vertices + outer_fraction * delta
    inside = outside - delta
    n = len(outside)
    counts = np.bincount(mesh.edges_unique_inverse)
    if np.any(counts > 2):
        raise ValueError('Panel has a non-manifold edge')
    a, b = mesh.edges[counts[mesh.edges_unique_inverse] == 1].T
    faces = np.vstack((mesh.faces, mesh.faces[:, ::-1]+n,
                       np.c_[b, a, a+n], np.c_[b, a+n, b+n]))
    result = trimesh.Trimesh(np.vstack((outside, inside)), faces, process=False)
    if mesh.visual.kind == 'texture':
        uv = mesh.visual.uv
        result.visual = trimesh.visual.TextureVisuals(
            uv=None if uv is None else np.vstack((uv, uv)), material=mesh.visual.material)
    elif mesh.visual.kind == 'vertex':
        result.visual.vertex_colors = np.tile(mesh.visual.vertex_colors, (2, 1))
    result.metadata.update(mesh.metadata)
    result.metadata['thickness_mm'] = thickness_mm
    return result
