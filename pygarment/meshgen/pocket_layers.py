"""Layered attachments on one or two deforming cloth panels."""
from collections import deque

import numpy as np
import trimesh
import warp as wp


@wp.kernel
def _attach(ids: wp.array2d(dtype=int), weights: wp.array(dtype=wp.vec3),
            gaps: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = ids[i, 0]
    a = ids[i, 1]
    b = ids[i, 2]
    c = ids[i, 3]
    normal = wp.normalize(wp.cross(x[b] - x[a], x[c] - x[a]))
    if wp.length(normal) < 0.5:
        return
    w = weights[i]
    target = w[0] * x[a] + w[1] * x[b] + w[2] * x[c] + gaps[i] * normal
    speed = w[0] * v[a] + w[1] * v[b] + w[2] * v[c]
    if ids[i, 4] == 2:
        # Bias the reinforced strip toward its two moving host surfaces.
        x[p] = x[p] + 0.35 * (target - x[p])
        v[p] = v[p] + 0.35 * (speed - v[p])
    elif ids[i, 4] == 1:
        x[p] = target
        v[p] = speed
    else:
        # Approximate the pressed fold with a soft normal bias. Preserve
        # tangential sliding and allow the unsewn edge to lift off.
        error = wp.dot(target - x[p], normal)
        if error * gaps[i] > 0.0:
            x[p] = x[p] + error * normal
        else:
            x[p] = x[p] + 0.015 * error * normal
        v[p] = v[p] + 0.08 * (speed - v[p])


def _anchors(vertices, faces, children, sewn):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    for child in children:
        point = vertices[child]
        if child in sewn:
            parent = sewn[child]
            neighbors = np.flatnonzero((faces == parent).any(axis=1))
            if not len(neighbors):
                raise ValueError("Pocket attachment must be inside its host panel")
            k = neighbors[np.argmax(np.abs(normals[neighbors] @ (point - vertices[parent])))]
            w = (faces[k] == parent).astype(float)
        else:
            closest = trimesh.triangles.closest_point(triangles, np.broadcast_to(point, (len(triangles), 3)))
            k = np.argmin(np.linalg.norm(closest - point, axis=1))
            w = trimesh.triangles.points_to_barycentric(triangles[k:k+1], closest[k:k+1])[0]
        sign = np.sign(normals[k] @ (point - triangles[k, 0]))
        if not sign or not np.isfinite(w).all():
            raise ValueError("Expected a separate pocket layer above a valid host triangle")
        yield [child, *faces[k], int(child in sewn)], w, sign


class PocketLayers:
    """Follow a flat host panel in material coordinates without welding its topology.

    Bind only stitched vertices rigidly. Free vertices on a single host
    can slide. A reinforced split layer also resists tangential drift.
    """
    def __init__(self, features, vertices, faces, segmentation, device, radius):
        vertices = np.asarray(vertices)
        faces = np.asarray(faces).reshape(-1, 3)
        rows, weights, gaps = [], [], []
        self.regions = []
        self.history = deque(maxlen=100)
        self.sewn_pairs, self.remaining_pairs = [], []
        panels = {}
        hosts = set()
        for seam in features['layers']:
            names = {edge['panel'] for edge in seam['edges']}
            if len(names) != 1 or seam['layer'] not in (1, 2):
                raise ValueError('Expected one attached panel per layer seam')
            name = names.pop()
            if name in panels and name not in features.get('layer_bindings', {}):
                raise ValueError('Missing split layer mapping')
            panels[name] = seam
            hosts.add(seam['panel'])
        # Each thread writes one child. Host vertices must be read-only.
        if hosts.intersection(panels):
            raise ValueError('Nested pocket layers are unsupported')
        children = {p for name in panels for p in segmentation[name]}
        sewn = {}
        for a, b in features['surface_pairs']:
            if b in children:
                if b in sewn:
                    raise ValueError('Multiple stitch targets on a pocket vertex')
                sewn[b] = a
                self.sewn_pairs.append((a, b))
            else:
                self.remaining_pairs.append((a, b))

        for name, seam in panels.items():
            region = segmentation[name]
            if not sewn.keys() & set(region):
                raise ValueError('Missing pocket attachment')
            self.regions.append(region)
            bindings = features.get('layer_bindings', {}).get(name)
            if bindings:
                if {entry[0] for entry in bindings} != set(region):
                    raise ValueError('Incomplete split layer mapping')
                for child, triangle, bary in bindings:
                    rows.append([child, *triangle, 2 if child not in sewn else 1])
                    weights.append(bary)
                    gaps.append(radius * 2.5 * seam['layer'])
                continue
            host = faces[np.isin(faces, segmentation[seam['panel']]).all(axis=1)]
            if not len(host):
                raise ValueError('No triangles inside the host panel')
            for row, w, sign in _anchors(vertices, host, region, sewn):
                rows.append(row)
                weights.append(w)
                # Two collision radii per layer plus clearance for curvature.
                gaps.append(sign * radius * 2.5 * seam['layer'])
        self.ids = wp.array(np.array(rows, np.int32), dtype=int, device=device)
        self.weights = wp.array(np.array(weights, np.float32), dtype=wp.vec3, device=device)
        self.gaps = wp.array(np.array(gaps, np.float32), dtype=float, device=device)

    def apply(self, state):
        wp.launch(_attach, dim=len(self.ids), device=self.ids.device,
                  inputs=[self.ids, self.weights, self.gaps, state.particle_q, state.particle_qd])

    def record_motion(self, current, previous, threshold):
        self.history.append([
            np.mean(np.abs(current[r] - previous[r]).sum(axis=1) > threshold)
            for r in self.regions])

    def settled(self, percent):
        if len(self.history) < self.history.maxlen:
            return False
        worst = np.mean(self.history, axis=0).max()
        return worst == 0 or worst < percent / 100
