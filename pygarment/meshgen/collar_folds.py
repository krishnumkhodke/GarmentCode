"""Turn collars according to panel roles, preserving ordinary cloth elsewhere."""
from collections import defaultdict, deque
import heapq
import math

import warp as wp


FOLD_DEGREES = 145.


def _legacy_roles(stitches):
    """Infer the original SimpleLapel layout for specs without panel roles."""
    roles = {}
    for seam in stitches:
        if len(seam) != 3 or seam[2] != 'right_wrong':
            continue
        names = {edge['panel'] for edge in seam[:2]}
        for name in names:
            for suffix, torso in (('_collar_front', '_ftorso'), ('_collar_back', '_btorso')):
                if name.endswith(suffix) and name[:-len(suffix)] + torso in names:
                    roles[name] = 'lapel'
    for seam in stitches:
        names = {edge['panel'] for edge in seam[:2]}
        if names.intersection(roles):
            for name in names:
                if name.endswith('_collar_back'):
                    roles.setdefault(name, 'stand')
    return roles


def _layout(stitches, specs):
    roles = {name: panel['collar_role'] for name, panel in specs.items() if panel.get('collar_role')}
    if not roles:
        roles = _legacy_roles(stitches)
    turned = {name for name, role in roles.items() if role in ('fall', 'lapel')}
    folds, shoulders, joins = set(), set(), set()
    for index, seam in enumerate(stitches):
        names = {edge['panel'] for edge in seam[:2]}
        pair = {roles.get(name) for name in names}
        label = f'stitch_{index}'
        if pair == {'fall', 'stand'} or pair == {'lapel', None}:
            folds.add(label)
        elif pair == {'lapel', 'stand'}:
            shoulders.add(label)
        elif names <= turned:
            joins.add(label)
    return roles, turned, folds, shoulders, joins


def _transition(builder, labels, shoulder_ids):
    """Trace each front neckline from its junction with the standing back."""
    neighbors = defaultdict(list)
    for _, _, a, b in builder.edge_indices:
        if labels[a] & labels[b]:
            neighbors[a].append(b)
            neighbors[b].append(a)
    distance = {v: 0 for v in shoulder_ids}
    queue = deque(distance)
    while queue:
        v = queue.popleft()
        for n in neighbors[v]:
            if n not in distance:
                distance[n] = distance[v] + 1
                queue.append(n)
    return distance


def apply_collar_folds(builder, stitches, segmentation, specs=None, spacing=1.):
    """Set rest angles at the neckline or stand, leaving the stand itself upright."""
    roles, turned, folds, shoulders, joins = _layout(stitches, specs or {})
    if not folds:
        return [], False

    rows = [row.strip() for row in segmentation]
    # A corner can belong to several stitches. Only bend along shared seams.
    labels = [folds.intersection(row.split(',')) for row in rows]
    shoulder_ids = {i for i, row in enumerate(rows) if shoulders.intersection(row.split(','))}
    support = set(turned)
    support.update(name for name, role in roles.items() if role == 'stand')
    distance = _transition(builder, labels, shoulder_ids) if shoulder_ids else {}

    transition_steps = max(1., 10. / spacing)
    for i, (_, _, start, end) in enumerate(builder.edge_indices):
        crease = labels[start] & labels[end]
        if crease:
            # Blend over approximately 10 cm at any mesh resolution.
            steps = (distance.get(start, transition_steps) + distance.get(end, transition_steps)) / 2
            blend = min(1., steps / transition_steps)
            builder.edge_rest_angle[i] = math.radians(FOLD_DEGREES) * blend
        if (crease or rows[start] in support or rows[end] in support
                or (start in shoulder_ids and end in shoulder_ids)):
            ke, kd = builder.edge_bending_properties[i]
            builder.edge_bending_properties[i] = (ke * (4 if shoulders else 2), kd)

    ids = [i for i, row in enumerate(rows) if row in turned or set(row.split(',')) <= joins]
    # Legacy front-only patterns have no serialized standing back.
    flat = not shoulders if specs and any(p.get('collar_role') for p in specs.values()) else any(
        name.endswith('_collar_back') for name in turned)
    return ids, flat


def turnover_faces(stitches, specs, segmentation, faces):
    """Return faces whose fabric side reverses across a lapel seam.

    The solver uses the original sewing order. For rendering, the lapel's
    reverse side must face out, or its normals cancel the stand's normals.
    A shared vertex can belong to several panels, so intersect membership
    across all three corners before reversing a triangle.
    """
    roles, _, _, _, _ = _layout(stitches, specs)
    lapels = {name for name, role in roles.items() if role == 'lapel'}
    if not lapels:
        return set()
    membership = {name: {name} for name in lapels}
    for i, seam in enumerate(stitches):
        membership[f'stitch_{i}'] = lapels.intersection(e['panel'] for e in seam[:2])
    panels = [set().union(*(membership.get(key, ()) for key in row.strip().split(',')))
              for row in segmentation]
    return {i for i, (a, b, c) in enumerate(faces) if panels[a] & panels[b] & panels[c]}


def fall_anchors(builder, stitches, segmentation, specs, ids):
    """Find the nearest roll seam along the flat cloth, even on a distorted BoxMesh."""
    seams = {f'stitch_{i}' for i, seam in enumerate(stitches)
             if {specs.get(e['panel'], {}).get('collar_role') for e in seam[:2]} == {'fall', 'stand'}}
    if not seams:
        return []
    roots = {i for i, row in enumerate(segmentation) if seams.intersection(row.strip().split(','))}
    allowed = roots.union(ids)
    graph = defaultdict(list)
    edges = iter(builder.spring_indices)
    for a, b, length in zip(edges, edges, builder.spring_rest_length):
        if a in allowed and b in allowed:
            graph[a].append((b, length))
            graph[b].append((a, length))
    queue = [(0., root, root) for root in roots]
    heapq.heapify(queue)
    nearest = {}
    while queue:
        distance, root, vertex = heapq.heappop(queue)
        if vertex in nearest:
            continue
        nearest[vertex] = root
        for neighbor, length in graph[vertex]:
            if neighbor not in nearest:
                heapq.heappush(queue, (distance + length, root, neighbor))
    return [(i, nearest[i]) for i in ids if i in nearest]


@wp.kernel
def _roll(pairs: wp.array2d(dtype=int), x: wp.array(dtype=wp.vec3),
          v: wp.array(dtype=wp.vec3), impulse: wp.array(dtype=float)):
    # Unsigned XPBD bend angles also admit an inverted fold. Steer the
    # free cloth relative to its moving seam, leaving contact to XPBD.
    i = wp.tid()
    p = pairs[i, 0]
    root = pairs[i, 1]
    r = x[p] - x[root]
    outward = wp.normalize(wp.vec3(x[root][0], 0.0, x[root][2]))
    up = wp.vec3(0.0, 1.0, 0.0)
    reach = wp.dot(r, outward)
    height = r[1]
    radius = wp.sqrt(reach * reach + height * height)
    # Retain tangential freedom along the neckline.
    dv = (radius * impulse[2] - reach) * outward + (radius * impulse[3] - height) * up
    v[p] = v[p] + impulse[4] * dv


@wp.kernel
def _dress(ids: wp.array(dtype=int), x: wp.array(dtype=wp.vec3),
           v: wp.array(dtype=wp.vec3), impulse: wp.array(dtype=float)):
    # GarmentCode bodies are centered on the vertical Y axis, in cm.
    p = ids[wp.tid()]
    radial = wp.normalize(wp.vec3(x[p][0], 0.0, x[p][2]))
    v[p] = v[p] + impulse[0] * radial + wp.vec3(0.0, -impulse[1], 0.0)


class CollarDressing:
    """Briefly turn the collar outwards, then let gravity and contact take over."""
    release = 340

    def __init__(self, ids, device, flat, anchors=()):
        self.pairs = wp.array(anchors, dtype=int, device=device) if anchors else None
        self.flat = flat
        self.device = device
        guided = {vertex for vertex, _ in anchors}
        self.ids = wp.array([i for i in ids if i not in guided], dtype=int, device=device)
        # The CUDA graph reads this buffer on replay, including after release.
        self.impulse = wp.zeros(5, dtype=float, device=device)

    @classmethod
    def strength(cls, frame):
        # Wait for the box mesh to relax. Ramp up, hold and fade to zero.
        return max(0., min(1., (frame - 40) / 80., (cls.release - frame) / 100.))

    def update(self, frame, dt):
        turn = max(0., min(1., (frame - 120) / 90.))
        scale = self.strength(frame) * dt
        # Accelerations in cm/s². Spread the full collar wider to clear
        # the shoulders. Standing lapels only turn over at the front.
        outward, down = (240. - 145. * turn, 95.) if self.flat else (105. - 70. * turn, 60.)
        # Start opening while the stand is settling. Then roll down and
        # taper the guide to zero before any static test.
        angle = math.radians(60 + (FOLD_DEGREES - 60) * min(1., max(0., (frame - 45) / 145.)))
        guide = min(1., max(0., (frame - 25) / 35.), max(0., (self.release - frame) / 120.))
        self.impulse.assign([scale * outward, scale * down * turn,
                             math.sin(angle), math.cos(angle), 180. * dt * guide])

    def apply(self, state):
        if self.pairs is not None:
            wp.launch(_roll, dim=self.pairs.shape[0],
                      inputs=[self.pairs, state.particle_q, state.particle_qd, self.impulse],
                      device=self.device)
        if len(self.ids):
            wp.launch(_dress, dim=len(self.ids),
                      inputs=[self.ids, state.particle_q, state.particle_qd, self.impulse],
                      device=self.device)
