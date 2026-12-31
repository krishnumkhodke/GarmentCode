"""Surface stitching and button constraints for Warp cloth."""
import numpy as np
import warp as wp

from pygarment.meshgen.feature_mapping import closed_pairs


def add_closure_springs(builder, data, config):
    """Attach surface seams and support legacy, point-only buttonholes."""
    pairs = list(data.get('surface_pairs', []))
    for button, hole in closed_pairs(data):
        if 'rim' not in hole:
            pairs.append((button['triangle'][0], hole['triangle'][0]))
    for i, j in pairs:
        builder.add_sewing_spring(i, j, 2 * config.garment_radius,
                                  config.spring_ke, config.spring_kd, control=0.0)


@wp.kernel
def _project_slots(indices: wp.array2d(dtype=int), dimensions: wp.array2d(dtype=float),
                   positions: wp.array(dtype=wp.vec3), velocities: wp.array(dtype=wp.vec3),
                   gap: float):
    """Approximate reinforced stitching with a rigid rectangular rim."""
    i = wp.tid()
    stud = indices[i, 0]
    a = indices[i, 1]
    b = indices[i, 2]
    c = indices[i, 3]
    d = indices[i, 4]
    start = (positions[a] + positions[d]) * 0.5
    end = (positions[b] + positions[c]) * 0.5
    center = (start + end) * 0.5
    axis = wp.normalize(end - start)
    across = (positions[d] - positions[a]) + (positions[c] - positions[b])
    normal = wp.normalize(wp.cross(axis, across))
    if wp.length(normal) < 0.5:
        return
    half_length = dimensions[i, 0] * 0.5
    half_width = dimensions[i, 1] * 0.5
    if stud >= 0:
        # Approximate the shank diameter by the slit width.
        limit = half_length - half_width
        slide = wp.clamp(wp.dot(positions[stud] - center, axis), -limit, limit)
        offset = slide * axis - gap * normal
        # Share displacement equally across the five free particles.
        center += (positions[stud] - center - offset) * 0.2
        positions[stud] = center + offset
        # Remove transverse relative velocity without injecting startup impulses.
        relative = velocities[stud] - (velocities[a] + velocities[b] + velocities[c] + velocities[d]) * 0.25
        delta = (relative - wp.dot(relative, axis) * axis) * 0.2
        velocities[stud] = velocities[stud] - 4.0 * delta
        for j in range(1, 5):
            particle = indices[i, j]
            velocities[particle] = velocities[particle] + delta

    x = half_length * axis
    y = half_width * wp.cross(normal, axis)
    positions[a] = center - x - y
    positions[b] = center + x - y
    positions[c] = center + x + y
    positions[d] = center - x + y


class SlidingClosures:
    def __init__(self, data, device):
        indices = []
        dimensions = []
        used = set()
        studs = {}
        for button, hole in closed_pairs(data):
            if 'rim' in hole:
                key = tuple(hole['rim'])
                if key in studs:
                    raise ValueError('Multiple buttons in the same hole')
                studs[key] = button['triangle'][0]
        for features in data['anchors'].values():
            for hole in features:
                if 'rim' not in hole:
                    continue
                rim = hole['rim']
                stud = studs.get(tuple(rim), -1)
                particles = rim if stud < 0 else [stud, *rim]
                if len(set(particles)) != len(particles) or used.intersection(particles):
                    raise ValueError('A particle cannot belong to multiple slots')
                used.update(particles)
                indices.append([stud, *rim])
                dimensions.append([hole['length'], hole['width']])
        self.count = len(indices)
        if self.count:
            self.indices = wp.array(np.asarray(indices, dtype=np.int32), dtype=int, device=device)
            self.dimensions = wp.array(np.asarray(dimensions, dtype=np.float32), dtype=float, device=device)

    def apply(self, state, gap):
        if self.count:
            wp.launch(_project_slots, dim=self.count, device=state.particle_q.device,
                      inputs=[self.indices, self.dimensions, state.particle_q, state.particle_qd, gap])
