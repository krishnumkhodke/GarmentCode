"""Convert pattern features and surface seams to mesh particle references."""
import numpy as np
from matplotlib.path import Path


def prepare_surface_seams(mesh):
    """Sample internal polylines at the same spacing as their sewn boundaries."""
    links = []
    for seam in mesh.pattern.get('surface_seams', []):
        host = mesh.panels[seam['panel']]
        path = np.asarray(mesh.pattern['panels'][seam['panel']]['internal_interfaces'][seam['path']])
        if len(path) != len(seam['edges']) + 1:
            raise ValueError('Surface seam segment count mismatch')
        for ref, start, end in zip(seam['edges'], path, path[1:]):
            patch = mesh.panels[ref['panel']]
            edge = patch.edges[ref['edge']]
            ids = edge.vertex_range[::-1] if ref['reverse'] else edge.vertex_range
            for vertex, point in zip(ids, np.linspace(start, end, len(ids))):
                key = tuple(point)
                index = host.surface_points.setdefault(key, len(host.surface_points))
                links.append((host, index, patch, vertex))
    return links


def surface_pairs(mesh, links):
    pairs = set()
    for host, index, patch, vertex in links:
        target = host.surface_ids[index]
        a, = mesh._get_glob_ids(host, [target])
        b, = mesh._get_glob_ids(patch, [vertex])
        pairs.add((int(a), int(b)))
    return sorted(pairs)


def insert_features(panel, points, boundary):
    """Keep exact button centers and constrain both CDT passes around each slit."""
    if not panel.features and not panel.surface_points:
        return boundary
    outline = Path(np.array([points[i] for i in boundary[:, 0]]))
    constraints = boundary.tolist()
    panel.surface_ids = []
    for point in panel.surface_points:
        if not outline.contains_point(point):
            raise ValueError(f'Internal seam outside {panel.panel_name}')
        panel.surface_ids.append(len(points))
        points.append(np.asarray(point))
    panel.feature_ids = []
    for feature in panel.features:
        center = np.asarray(feature['position'], dtype=float)
        if feature['type'] == 'button':
            # A button on a sewn edge uses the shared particle. Inserting
            # another point on that boundary breaks seam correspondence.
            ends = np.asarray(points)[boundary]
            delta = ends[:, 1] - ends[:, 0]
            t = np.sum((center - ends[:, 0]) * delta, axis=1) / np.sum(delta**2, axis=1)
            closest = ends[:, 0] + np.clip(t, 0, 1)[:, None] * delta
            dist = np.linalg.norm(closest - center, axis=1)
            k = dist.argmin()
            if dist[k] < 1e-6 and max(boundary[k]) < panel.n_stitches:
                panel.feature_ids.append([int(boundary[k, int(t[k] > .5)])])
                continue
            vertices = [center]
        elif feature['type'] == 'buttonhole':
            length, width = feature['length'] / 2, feature['width'] / 2
            # The two short ends define the sliding axis. Keep the perimeter
            # ordered counterclockwise under either orientation.
            local = np.array([[-length, -width], [length, -width],
                              [length, width], [-length, width]])
            if feature['orientation'] == 'vertical':
                local = local @ np.array([[0, 1], [-1, 0]])
            vertices = center + local
        else:
            raise ValueError(f"Unknown feature {feature['type']}")
        if not outline.contains_points(vertices).all():
            raise ValueError(f'Feature outside {panel.panel_name}')
        ids = list(range(len(points), len(points) + len(vertices)))
        if len(ids) > 1:
            constraints.extend(zip(ids, ids[1:] + ids[:1]))
        points.extend(vertices)
        panel.feature_ids.append(ids)
    if len(set(map(tuple, points))) != len(points):
        raise ValueError(f'Coincident feature points on {panel.panel_name}')
    return np.asarray(constraints, dtype=int)


def map_features(mesh, panel):
    points = np.asarray(panel.panel_vertices)
    anchors = []
    for feature, indices in zip(panel.features, panel.feature_ids):
        vertex = indices[0]
        for face in panel.panel_faces:
            if vertex not in face:
                continue
            local = np.roll(face, -list(face).index(vertex))
            ids = mesh._get_glob_ids(panel, local)
            if len(set(ids)) == 3:
                basis = points[local[1:]] - points[vertex]
                anchor = dict(feature, triangle=list(map(int, ids)), basis=basis.tolist())
                if len(indices) == 4:
                    anchor['rim'] = list(map(int, mesh._get_glob_ids(panel, indices)))
                anchors.append(anchor)
                break
        else:
            raise ValueError(f'Feature outside {panel.panel_name}')
    return anchors


def closed_pairs(data):
    def resolve(ref):
        return data['anchors'][ref['panel']][ref['feature']]

    for pair in data['fastenings']:
        if pair['fastened']:
            yield resolve(pair['button']), resolve(pair['buttonhole'])


def local_frame(anchor, positions):
    origin, a, b = positions[anchor['triangle']]
    x, y = np.linalg.solve(anchor['basis'], np.array([a - origin, b - origin]))
    normal = np.cross(x, y)
    normal /= np.linalg.norm(normal)
    x /= np.linalg.norm(x)
    return origin, np.column_stack([x, np.cross(normal, x), normal])


def split_layer_bindings(mesh, layers):
    """Map a strip spanning two hosts in the flat patterns, before draping.

    The base runs along local X. Each host supplies one end segment.
    Use material coordinates because the initial box stretches the shoulder
    triangles across the full front-to-back distance.
    """
    grouped = {}
    for seam in layers:
        grouped.setdefault(seam['edges'][0]['panel'], []).append(seam)
    bindings = {}
    for name, seams in grouped.items():
        if len(seams) == 1:
            continue
        if (len(seams) != 2 or len({s['panel'] for s in seams}) != 2
                or len({s['layer'] for s in seams}) != 1):
            raise ValueError('Expected two separate hosts for a split attachment')
        strip = mesh.panels[name]
        coords = np.asarray(strip.panel_vertices)
        ids = mesh._get_glob_ids(strip, range(len(coords)))
        mappings = []
        for seam in seams:
            ref, = seam['edges']
            edge = strip.edges[ref['edge']]
            path = mesh.pattern['panels'][seam['panel']]['internal_interfaces'][seam['path']]
            start, end = np.asarray(path[::-1] if ref['reverse'] else path)
            a, b = coords[edge.vertex_range[0]], coords[edge.vertex_range[-1]]
            if not np.isclose(a[1], b[1]) or np.isclose(a[0], b[0]):
                raise ValueError('Split layer requires straight horizontal base segments')
            u = (end - start) / (b[0] - a[0])
            host = mesh.panels[seam['panel']]
            faces = np.asarray(host.panel_faces)
            triangles = np.asarray(host.panel_vertices)[faces]
            basis = triangles[:, 1:] - triangles[:, :1]
            # The ordered triangle winding distinguishes the two fabric sides.
            v = np.array([-u[1], u[0]]) * np.sign(np.linalg.det(basis[0]))
            xy = start + (coords - a) @ np.array([u, v])
            mappings.append(((a[0]+b[0])/2, host, faces, triangles, np.linalg.inv(basis), xy))
        mappings.sort(key=lambda item: item[0])
        mid = (mappings[0][0] + mappings[1][0]) / 2
        bindings[name] = []
        for k, child in enumerate(ids):
            _, host, faces, triangles, inverse, xy = mappings[int(coords[k, 0] > mid)]
            uv = np.einsum('ij,ijk->ik', xy[k] - triangles[:, 0], inverse)
            weights = np.column_stack((1 - uv.sum(axis=1), uv))
            face = weights.min(axis=1).argmax()
            if weights[face].min() < -1e-5:
                raise ValueError(f'{name} crosses the neckline or armhole. Increase margins or reduce width.')
            parent = mesh._get_glob_ids(host, faces[face])
            bindings[name].append([int(child), list(map(int, parent)), weights[face].tolist()])
    return bindings
