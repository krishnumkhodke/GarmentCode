"""Translate panel recipes into the particle and constraint arrays used by XPBD."""
from collections import defaultdict

import numpy as np

from pygarment.fabric import Fabric


def resolve_panel_materials(pattern):
    """Report only local parameters. Warp's contact friction is garment-wide."""
    materials = {}
    for name, recipe in pattern.get('panel_fabrics', {}).items():
        if name not in pattern['panels']:
            raise ValueError(f'Unknown fabric panel {name!r}')
        material = Fabric(**recipe).material()
        del material['fabric_friction']
        materials[name] = material
    return materials


def apply_panel_physics(builder, faces, face_panels, panel_materials, config):
    """Apply before collar reinforcement, fasteners and model finalization.

    Warp groups ordinary triangles before sewing triangles, skipping degenerate
    faces. Its tri_poses are the inverse 2D rest bases. Use them for lumped
    mass so stretched initial seam positions never inflate the cloth weight.
    """
    base = dict(fabric_density=config.garment_density, fabric_thickness=config.garment_radius,
                spring_ke=config.spring_ke, garment_edge_ke=config.garment_edge_ke)
    if panel_materials:
        if not isinstance(face_panels, list) or len(face_panels) != len(faces):
            raise ValueError('Face panel map must contain one panel name per BoxMesh face')
        missing = panel_materials.keys() - set(face_panels)
        if missing:
            raise ValueError(f'Missing material panels in BoxMesh: {sorted(missing)}')
        # Preserve winding. Warp changes triangle order but keeps each vertex triple.
        owners = {tuple(face): panel for face, panel in zip(faces, face_panels)}

    # The sewing builder passes radius as add_particle's initial mass. Replace
    # both arrays from physical values, keeping the legacy path unchanged for
    # designs without any fabric recipes.
    areas = .5 / np.abs(np.linalg.det(np.asarray(builder.tri_poses)))
    if not np.isfinite(areas).all() or (areas <= 0).any():
        raise ValueError('Invalid rest triangle area for cloth mass')
    masses = np.zeros(len(builder.particle_mass))
    radii = np.zeros(len(masses))
    edges = defaultdict(list)
    for tri, area in zip(builder.tri_indices, areas):
        mat = panel_materials.get(owners[tuple(tri)], base) if panel_materials else base
        mass = mat['fabric_density'] * area / 3.
        for vertex in tri:
            masses[vertex] += mass
            radii[vertex] = max(radii[vertex], mat['fabric_thickness'])
        if panel_materials:
            a, b, c = sorted(tri)
            for edge in ((a, b), (b, c), (a, c)):
                edges[edge].append(mat)
    builder.particle_mass[:] = masses.tolist()
    builder.particle_radius[:] = radii.tolist()
    if not panel_materials:
        return

    # A sewn edge has one spring and one hinge. Use the arithmetic mean of
    # adjacent faces, independent of which panel happened to be built first.
    def stiffness(i, j, key):
        adjacent = edges[min(i, j), max(i, j)]
        return sum(mat[key] for mat in adjacent) / len(adjacent)

    springs = np.asarray(builder.spring_indices).reshape(-1, 2)
    for index, (i, j) in enumerate(springs):
        builder.spring_stiffness[index] = stiffness(i, j, 'spring_ke')
    for index, (_, _, i, j) in enumerate(builder.edge_indices):
        _, damping = builder.edge_bending_properties[index]
        builder.edge_bending_properties[index] = stiffness(i, j, 'garment_edge_ke'), damping
