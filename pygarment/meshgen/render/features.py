"""Decorate simulated cloth with button heads and stitched rims."""
import json

import numpy as np
import trimesh

from pygarment.meshgen.feature_mapping import closed_pairs, local_frame


def _head_frame(button, hole, positions, faces):
    if hole is None or 'rim' not in hole:
        return local_frame(hole or button, positions)
    a, b, c, d = positions[hole['rim']]
    start = (a + d) / 2
    axis = (b + c) / 2 - start
    shank = positions[button['triangle'][0]]
    t = np.dot(shank - start, axis) / max(np.dot(axis, axis), 1e-8)
    origin = start + np.clip(t, 0, 1) * axis
    # The thin rim can twist. Average the surrounding face normals by
    # area so one folded triangle cannot flip the whole button head.
    neighbors = faces[np.isin(faces, hole['rim']).any(axis=1)]
    triangles = positions[neighbors]
    normal = np.cross(triangles[:, 1] - triangles[:, 0],
                      triangles[:, 2] - triangles[:, 0]).sum(axis=0)
    transverse = np.cross(normal, axis)
    if np.linalg.norm(transverse) < 1e-8:
        normal = np.cross(axis, (d - a) + (c - b))
        transverse = np.cross(normal, axis)
        if np.linalg.norm(transverse) < 1e-8:
            return origin, local_frame(hole, positions)[1]
    normal /= np.linalg.norm(normal)
    transverse /= np.linalg.norm(transverse)
    along = np.cross(transverse, normal)
    x, y = (-transverse, along) if hole['orientation'] == 'vertical' else (along, transverse)
    return origin, np.column_stack([x, y, normal])


def decorated_scene(mesh, paths):
    scene = trimesh.Scene(mesh)
    data = json.loads(paths.g_features.read_text())
    # Textured OBJ import may reorder or duplicate vertices along UV seams.
    with paths.g_sim.open() as source:
        positions = np.array([line.split()[1:4] for line in source if line.startswith('v ')], dtype=float)
        source.seek(0)
        faces = np.array([[int(ref.split('/')[0]) - 1 for ref in line.split()[1:]]
                          for line in source if line.startswith('f ')], dtype=int)
    covers = {button['triangle'][0]: hole for button, hole in closed_pairs(data)}
    colors = {'ivory': '#fff5dc', 'black': '#222222', 'brown': '#84452e'}
    for panel, anchors in data['anchors'].items():
        for index, feature in enumerate(anchors):
            name = f'{panel}_{index}'
            if 'rim' in feature:
                corners = positions[feature['rim']]
                trim = trimesh.util.concatenate([
                    trimesh.creation.cylinder(radius=0.025, segment=[a, b], sections=8)
                    for a, b in zip(corners, np.roll(corners, -1, axis=0))
                ])
                trim.visual.face_colors = trimesh.visual.color.hex_to_rgba('#43232b')
                scene.add_geometry(trim, node_name=name)
                continue
            hole = covers.get(feature['triangle'][0])
            origin, axes = _head_frame(feature, hole, positions, faces)
            if feature['type'] == 'button':
                size, height = feature['diameter'], feature['thickness']
                if feature['shape'] == 'round':
                    trim = trimesh.creation.cylinder(size / 2, height, sections=32)
                else:
                    trim = trimesh.creation.box([size, size, height])
                color = colors[feature['color']]
                offset = 0.15 if hole and 'rim' in hole else 0.07
            else:
                # Legacy feature files contain a center marking only.
                height = 0.04
                dims = [feature['length'], feature['width']]
                if feature['orientation'] == 'vertical':
                    dims.reverse()
                trim = trimesh.creation.box([*dims, height])
                color = '#43232b'
                offset = 0.015
            trim.visual.face_colors = trimesh.visual.color.hex_to_rgba(color)
            transform = np.eye(4)
            transform[:3, :3] = axes
            transform[:3, 3] = origin + axes[:, 2] * (offset + height / 2)
            scene.add_geometry(trim, node_name=name, transform=transform)
    return scene
