"""Local exclusions for the two self-contact buffers in GarmentCode's Warp fork."""
from itertools import combinations

import numpy as np
import warp as wp


def exclusion_table(features, count, faces, *, buttonholes, surface_seams):
    """Return symmetric excluded vertex pairs as compressed adjacency lists.

    Edges and triangles are excluded only if a pair spans the two primitives.
    Use connectivity rather than 3D proximity to avoid excluding a nearby fold.
    """
    pairs = list(features.get('surface_pairs', ())) if surface_seams else []
    # Reinforced strips already follow their hosts on both sides of a seam.
    # Suppress only their constrained slot contacts unless explicitly enabled
    # for all buttonholes. Leave unrelated pockets and plackets unchanged.
    split = features.get('layer_bindings', {})
    rims = [a['rim'] for name, group in features.get('anchors', {}).items()
            if buttonholes or name in split for a in group if 'rim' in a]
    if rims:
        # Include vertices of triangles touching the slit. A narrow triangle
        # can place its opposite vertex inside the self-contact distance.
        adjacent = [set() for _ in range(count)]
        for face in faces:
            for vertex in face:
                adjacent[vertex].update(face)
        from pygarment.meshgen.feature_mapping import closed_pairs
        studs = {}
        if features.get('fastenings'):
            for button, hole in closed_pairs(features):
                if 'rim' in hole:
                    studs[tuple(hole['rim'])] = button['triangle'][0]
        for rim in rims:
            if len(set(rim)) != 4 or len(rim) != 4 or min(rim) < 0 or max(rim) >= count:
                raise ValueError(f'Invalid buttonhole rim {rim}')
            # Exclude pairs inside this slit neighborhood, plus immediate
            # mesh edges extending out of it. Never merge separate regions.
            region = set(rim).union(*(adjacent[i] for i in rim))
            if tuple(rim) in studs:
                stud = studs[tuple(rim)]
                if not 0 <= stud < count or stud in region:
                    raise ValueError(f'Invalid button anchor {stud}')
                # The shank and rim are already constrained by the slot
                # projection. Exclude their incident faces across layers.
                for a in adjacent[stud]:
                    pairs.extend((a, b) for b in region)
                # Within this panel, include the next row of fine triangles
                # that form the reinforced edge of the fastened slit.
                region = region.union(*(adjacent[i] for i in region))
            for i in region:
                pairs.extend((i, j) for j in adjacent[i] if i != j)
            pairs.extend(combinations(region, 2))
    if not pairs:
        return None
    neighbors = [set() for _ in range(count)]
    for a, b in pairs:
        if not (0 <= a < count and 0 <= b < count and a != b):
            raise ValueError(f'Invalid self-contact exclusion {(a, b)}')
        neighbors[a].add(b)
        neighbors[b].add(a)
    offsets = np.cumsum([0] + [len(row) for row in neighbors], dtype=np.int32)
    ids = np.array([j for row in neighbors for j in sorted(row)], dtype=np.int32)
    return offsets, ids


@wp.func
def _linked(a: int, b: int, offsets: wp.array(dtype=int), ids: wp.array(dtype=int)):
    for j in range(offsets[a], offsets[a + 1]):
        if ids[j] == b:
            return True
    return False


@wp.kernel
def _points(count: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec2i),
            skip: wp.array(dtype=bool), shape: wp.uint64,
            offsets: wp.array(dtype=int), ids: wp.array(dtype=int)):
    i = wp.tid()
    if i >= count[0] or skip[i]:
        return
    pair = pairs[i]
    p = pair[0]
    if offsets[p] == offsets[p + 1]:
        return
    mesh = wp.mesh_get(shape)
    for k in range(3):
        if _linked(p, mesh.indices[3 * pair[1] + k], offsets, ids):
            skip[i] = True


@wp.kernel
def _edges(count: wp.array(dtype=int), pairs: wp.array(dtype=wp.vec4i),
           skip: wp.array(dtype=bool), offsets: wp.array(dtype=int), ids: wp.array(dtype=int)):
    i = wp.tid()
    if i >= count[0] or skip[i]:
        return
    pair = pairs[i]
    for k in range(2):
        a = pair[k]
        if _linked(a, pair[2], offsets, ids) or _linked(a, pair[3], offsets, ids):
            skip[i] = True


class LocalContactFilter:
    def __init__(self, features, count, faces, device, *, buttonholes, surface_seams):
        table = exclusion_table(features, count, faces, buttonholes=buttonholes,
                                surface_seams=surface_seams)
        self.buffers = None if table is None else [
            wp.array(a, dtype=int, device=device) for a in table]

    def apply(self, model):
        if not self.buffers:
            return
        # Counts are device arrays. Use the allocated capacity during graph capture.
        for enabled, kernel, prefix, extra in (
                (model.enable_triangle_particle_collisions, _points, 'point_tri', [model.particle_shape.id]),
                (model.enable_edge_edge_collisions, _edges, 'edge', [])):
            if not enabled:
                continue
            count, pairs, skip = [getattr(model, f'{prefix}_contact_{key}')
                                  for key in ('count', 'pairs', 'filter')]
            size = len(skip)
            if skip.device.is_cpu:
                size = min(size, int(count.numpy()[0]))
            if size:
                wp.launch(kernel, dim=size, device=skip.device,
                          inputs=[count, pairs, skip, *extra, *self.buffers])
