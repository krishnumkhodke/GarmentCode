"""Display-only weave, knit stitches and raised ribs in flat panel coordinates."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageColor, ImageOps
import trimesh

from .thickness import panel_shell

# Tile dimensions in centimetres and stitch counts, independent of mesh density.
TILES = {'woven': (1.6, 1.6, 20, 20), 'jersey': (2., 1.6, 8, 8),
         'rib knit': (3.6, 2.4, 12, 10)}


def _knit(x, y, rib):
    # Each column has two slanted legs which overlap the previous course.
    dx = x - np.floor(x) - .5
    height = np.full_like(x, -.25)
    for row in (-1, 0, 1):
        t = y % 1 - row
        for side in (-1, 1):
            u = np.clip(t, -.16, 1.16)
            center = side * (.09 + .27 * u + .025 * np.sin(2*np.pi*u))
            dist = np.hypot(dx - center, .8*(t-u))
            strand = np.sqrt(np.maximum(0, .206**2 - dist**2))
            twist = np.sin(2*np.pi*(u*4 + 2.6*(dx-center)))
            z = strand * (1. + .055*twist) + .055*u
            height = np.maximum(height, np.where(dist < .206, z, -.08))
    if rib:
        # Recessed reverse stitches between pairs of knit columns.
        purl = .13*np.cos(2*np.pi*(y+.24*np.cos(np.pi*dx))) + .06
        height = np.where(np.floor(x) % 3 == 2, purl, height)
    return height


@lru_cache(maxsize=3)
def _swatch(construction):
    from scipy.ndimage import gaussian_filter
    width, height, cols, rows = TILES[construction]
    size = 512
    v, u = np.mgrid[:size, :size] / size
    x, y = u*cols, (1-v)*rows
    if construction == 'woven':
        a, b = np.cos(2*np.pi*x), np.cos(2*np.pi*y)
        over = np.sin(np.pi*x)*np.sin(np.pi*y)
        relief = np.maximum(-.10*a + .10*over, -.10*b - .10*over)
        shade = .94 + .34*relief
    else:
        rib = construction == 'rib knit'
        relief = _knit(x, -y, rib)
        shade = .74 + .98*relief
        if rib:
            shade *= .91 + .09*np.cos(2*np.pi*(x-1)/3)
    relief = gaussian_filter(relief, 1.3, mode='wrap')
    shade = gaussian_filter(shade, 1., mode='wrap')
    # Differentiate in texture space with periodic boundaries, +Y up.
    dx = np.roll(relief, -1, 1) - np.roll(relief, 1, 1)
    dy = np.roll(relief, 1, 0) - np.roll(relief, -1, 0)
    normal = np.dstack((-dx, -dy*width/height, np.full_like(dx, 4*cols/size)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    color = np.repeat(np.clip(shade*255, 0, 255).astype('uint8')[:, :, None], 3, axis=2)
    return Image.fromarray(color), Image.fromarray(((normal+1)*127.5).astype('uint8'))


def _ribs(mesh, uv_cm, period):
    # Subdivide the render copy uniformly to avoid T-junctions. Keep seams
    # and openings fixed. Fall back to maps on very dense meshes.
    vertices, faces = mesh.vertices, mesh.faces
    levels = 0
    while len(faces)*4 <= 450000 and levels < 4:
        vertices, faces, attrs = trimesh.remesh.subdivide(
            vertices, faces, vertex_attributes={'uv': uv_cm})
        uv_cm = attrs['uv']
        levels += 1
    if not levels:
        return mesh.copy(), uv_cm
    result = trimesh.Trimesh(vertices, faces, process=False)
    boundary = result.edges_unique[np.bincount(result.edges_unique_inverse)==1]
    from scipy.spatial import cKDTree
    distance = cKDTree(uv_cm[np.unique(boundary)]).query(uv_cm)[0]
    fade = np.clip(distance / .32, 0., 1.)
    amplitude = .078 * fade * (1 - np.cos(2*np.pi*(uv_cm[:,0]/period + 1/6)))
    result.vertices += result.vertex_normals * amplitude[:,None]
    return result, uv_cm


def _align_print(mesh, uv):
    """Translate UV islands across straight seams with a constant UV offset."""
    from scipy.sparse.csgraph import connected_components
    from collections import defaultdict

    count, island = connected_components(mesh.edges_sparse, directed=False)
    if count < 2:
        return uv
    # OBJ seams have separate UV vertices at identical 3D positions.
    _, first, inverse = np.unique(mesh.vertices, axis=0, return_index=True, return_inverse=True)
    partners = first[inverse.ravel()]
    pairs = defaultdict(list)
    for i in np.flatnonzero(island != island[partners]):
        j = partners[i]
        if island[i] > island[j]:
            i, j = j, i
        pairs[island[i], island[j]].append((i, j))

    seams = []
    for (a, b), indices in pairs.items():
        if len(indices) < 3:
            continue
        left, right = np.asarray(indices).T
        offset = uv[left] - uv[right]
        if np.ptp(offset, axis=0).max() > .001:
            continue
        span = np.linalg.norm(np.ptp(uv[left], axis=0))
        seams.append((span, a, b, offset.mean(axis=0)))

    # Prefer long joins when a closed garment cannot match every seam.
    group = np.arange(count)
    shifts = np.zeros((count, 2))
    for _, a, b, offset in sorted(seams, key=lambda s: -s[0]):
        if group[a] != group[b]:
            moving = group == group[b]
            shifts[moving] += shifts[a] + offset - shifts[b]
            group[moving] = group[a]
    return uv + shifts[island]


def _fair_isle_layout(mesh, names, uv, period):
    """Place motifs on the shirt centerline and run rows around each sleeve."""
    for name in np.unique(names):
        if name not in {'left_ftorso', 'right_ftorso', 'left_btorso', 'right_btorso',
                        'left_sleeve_f', 'left_sleeve_b', 'right_sleeve_f', 'right_sleeve_b'}:
            continue
        ids = np.unique(mesh.faces[names == name])
        x, y = uv[ids].T
        left = name.startswith('left_')
        if 'sleeve' in name:
            # Sleeve panels are drafted along X, mirrored across the body.
            across = y - (y.min() + y.max()) / 2
            up = x.max() - x if left else x - x.min()
        else:
            across = x - (x.min() if left else x.max())
            up = y - y.min()
        uv[ids] = np.column_stack((across, up)) + np.array([.5, .43]) * period


def _fair_isle(base, accent, size):
    """A repeating stitch chart with snow stars, firs and stranded borders."""
    from PIL import ImageDraw
    spruce = (21, 70, 59)
    chart = Image.new('RGB', (48, 96), base)
    draw = ImageDraw.Draw(chart)
    for y in (0, 48):
        draw.rectangle((0, y, 47, y+13), fill=spruce)
        for r in (0, 2, 11, 13):
            draw.line((0, y+r, 47, y+r), fill=accent)
        for x in range(48):
            d = abs(x % 12 - 6)
            for r in (4+d, 9-d):
                draw.point((x, y+r), fill=accent)
        for x in range(0, 48, 4):
            draw.point((x, y+16), fill=accent)
            draw.point((x, y+45), fill=accent)
    # Symmetric eight-pointed star, with smaller crosses on both sides.
    for y in range(-13, 14):
        for x in range(-13, 14):
            i, j = sorted((abs(x), abs(y)))
            if (i <= 1 or (i == j and j <= 9) or (j > 6 and i == j-7)
                    or (j == 8 and i >= 4) or i+j == 5):
                draw.point((24+x, 31+y), fill=accent)
    for x, y in [(5, 31), (43, 31), (6, 20), (42, 20), (6, 41), (42, 41)]:
        draw.line((x-2, y, x+2, y), fill=accent)
        draw.line((x, y-2, x, y+2), fill=accent)
    # Snow-tipped evergreen silhouettes.
    draw.rectangle((0, 65, 47, 90), fill=spruce)
    for x in (0, 24, 48):
        draw.rectangle((x-1, 86, x+1, 89), fill=accent)
        for y, radius in ((67, 5), (72, 7), (77, 9)):
            for r in range(radius+1):
                draw.line((x-r, y+r, x+r, y+r), fill=accent)
        for y in (69, 78, 87):
            draw.line((x+10, y, x+14, y), fill=accent)
            draw.line((x+12, y-2, x+12, y+2), fill=accent)
    return chart.resize(size, Image.Resampling.NEAREST)


def _print_mask(style):
    """One seamless repeat, sampled at pixel centers."""
    y, x = (np.mgrid[:512, :512] + .5) / 512
    if style == 'horizontal stripes':
        ink = y < .35
    elif style == 'vertical stripes':
        ink = x < .35
    elif style == 'diagonal stripes':
        ink = (x + y) % 1 < .35
    elif style == 'gingham':
        ink = .5 * (x < .5) + .5 * (y < .5)
    elif style == 'plaid':
        def band(t):
            return .47 * (t < .32) + .9 * (abs(t-.65) < .025) + .7 * (abs(t-.75) < .012)
        ink = 1 - (1-band(x)) * (1-band(y))
    elif style == 'polka dots':
        ink = np.hypot(x-.5, y-.5) < .21
    elif style == 'chevron':
        ink = (y + abs(x-.5)) % 1 < .38
    elif style == 'flowers':
        r = np.hypot(x-.5, y-.5)
        angle = np.arctan2(y-.5, x-.5)
        ink = (r < .06) | ((r > .10) & (r < .31 + .105*np.cos(6*angle)))
    else:
        raise ValueError(f'Unsupported print {style}')
    return Image.fromarray((ink*255).astype('uint8'))


def _repeat(image, counts):
    # Limit both maps to 2048px per side even for large print repeats.
    tile = image.resize(tuple(min(512, 2048//n) for n in counts), Image.Resampling.LANCZOS)
    return Image.fromarray(np.tile(np.asarray(tile), (counts[1], counts[0], 1)))


def needs_textile_parts(fabric, paths):
    """Keep explicitly sized panels even when decorative weave is disabled."""
    import json
    if fabric is None:
        return False
    if fabric.surface_detail or fabric.thickness_mm is not None:
        return True
    if not paths.in_g_spec.exists():
        return False
    pattern = json.loads(paths.in_g_spec.read_text())['pattern']
    return any(recipe.get('thickness_mm') is not None
               for recipe in pattern.get('panel_fabrics', {}).values())


def textile_parts(mesh, fabric, paths, color=(49, 130, 150, 255)):
    """Apply panel fabrics to complete UV islands, retaining the original atlas scale."""
    import json
    from dataclasses import replace
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    from pygarment.fabric import Fabric

    pattern = json.loads(paths.in_g_spec.read_text())['pattern'] if paths.in_g_spec.exists() else {}
    panels = pattern.get('ribbed_panels', [])
    recipes = {name: Fabric(**values) for name, values in pattern.get('panel_fabrics', {}).items()}
    if recipes or ((panels or fabric.print_style == 'fair isle') and paths.g_face_panels.exists()):
        # The single-material OBJ retains BoxMesh face order, including after
        # UV vertices are split. No nearest-position guess at touching seams.
        names = json.loads(paths.g_face_panels.read_text())
        if len(names) != len(mesh.faces):
            raise ValueError('Panel map does not match the garment mesh. Regenerate BoxMesh.')
        for name in panels:
            recipes.setdefault(name, replace(fabric, construction='rib knit'))
        groups = {}
        for name in dict.fromkeys(names):
            groups.setdefault(recipes.get(name, fabric), []).append(name)
        ordered = sorted(groups, key=lambda recipe: recipe != fabric)
        return _textured_groups(mesh, color, [(np.isin(names, groups[r]), r) for r in ordered],
                                face_names=np.asarray(names))

    # Older waist-cuff exports only have vertex labels.
    if not panels or fabric.construction == 'rib knit':
        return [textile_mesh(mesh, fabric, color)]

    # OBJ loading can reorder vertices and duplicate seam points. Match only
    # the unshared interior vertices and extend their labels to island edges.
    labels = paths.g_mesh_segmentation.read_text().splitlines()
    with paths.g_sim.open() as source:
        vertices = np.array([line.split()[1:4] for line in source if line.startswith('v ')], float)
    seeds = vertices[np.isin(labels, panels)]
    if not len(seeds):
        return [textile_mesh(mesh, fabric, color)]
    _, islands = connected_components(mesh.edges_sparse, directed=False)
    _, ids = cKDTree(mesh.vertices).query(seeds)
    rib = np.isin(islands[mesh.faces[:, 0]], islands[ids])
    return _textured_groups(mesh, color, [(~rib, fabric), (rib, replace(fabric, construction='rib knit'))])


def _textured_groups(mesh, color, groups, face_names=None):
    parts = []
    for mask, recipe in groups:
        if mask.any():
            part = mesh.copy()
            part.update_faces(mask)
            part.remove_unreferenced_vertices()
            names = face_names[mask] if face_names is not None else None
            parts.append(textile_mesh(part, recipe, color, atlas_padding=1.-mesh.visual.uv.max(),
                                      face_names=names))
    return parts


def _leather_mesh(mesh, fabric, uv_cm, face_names):
    from .leather import DEFAULT_DYE, REPEAT_CM, leather

    base = fabric.base_color or DEFAULT_DYE
    dye = None
    period = REPEAT_CM
    if fabric.print_style != 'solid':
        # Fit a whole number of print repeats into one hide tile.
        step = fabric.repeat_cm * 100 / fabric.stitch_scale
        stars = fabric.print_style == 'fair isle'
        rows = max(1, round(REPEAT_CM / step / (2 if stars else 1)))
        cols = rows * (2 if stars else 1)
        period = cols * step
        accent = ImageColor.getrgb(fabric.accent_color)
        if stars:
            if face_names is not None:
                _fair_isle_layout(mesh, face_names, uv_cm, np.array([step, 2*step]))
            tile = _fair_isle(ImageColor.getrgb(base), accent, (48, 96))
        else:
            tile = ImageOps.colorize(_print_mask(fabric.print_style), base, accent)
        dye = _repeat(tile, (cols, rows)).resize((1024, 1024), Image.Resampling.LANCZOS)
    result = mesh.copy()
    result.visual = trimesh.visual.TextureVisuals(uv=uv_cm / period, material=leather(base, dye=dye))
    return result


def textile_mesh(mesh, fabric, color=(49, 130, 150, 255), *, atlas_padding=None, face_names=None):
    """Return a display mesh. Never change simulation indices or its UV atlas."""
    if not fabric.surface_detail:
        result = mesh.copy()
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=ImageColor.getrgb(fabric.base_color)+(255,) if fabric.base_color else color,
            roughnessFactor=fabric.properties().roughness, metallicFactor=0., doubleSided=True)
        result.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=material)
    else:
        result = _surface(mesh, fabric, color, atlas_padding, face_names)
    return panel_shell(result, fabric.thickness_mm)


def _surface(mesh, fabric, color, atlas_padding, face_names):
    uv = getattr(mesh.visual, 'uv', None)
    if uv is None:
        raise ValueError('Fabric detail requires GarmentCode panel UVs')
    # normalize_UVs uses a square atlas with 3 cm padding at its far edge.
    padding = 1. - np.max(uv) if atlas_padding is None else atlas_padding
    if not np.isfinite(uv).all() or padding <= 0:
        raise ValueError("Expected normalized, padded GarmentCode panel UVs")
    uv_cm = uv * (3. / padding) * (100. / fabric.stitch_scale)
    if fabric.print_style != 'solid':
        uv_cm = _align_print(mesh, uv_cm)
    if fabric.leather_surface:
        return _leather_mesh(mesh, fabric, uv_cm, face_names)
    kind = fabric.construction
    width, height, cols, _ = TILES[kind]
    if fabric.print_style != 'solid':
        # Fit whole stitch tiles into a print repeat to avoid a join.
        counts = [max(1, round(fabric.repeat_cm*100 / (fabric.stitch_scale*side)))
                  for side in (width, height)]
        if fabric.print_style == 'fair isle':
            counts[1] *= 2
            if face_names is not None:
                # Rotate in physical coordinates before normalizing by a non-square repeat.
                _fair_isle_layout(mesh, face_names, uv_cm, np.array([width, height])*counts)
    if kind == 'rib knit':
        result, uv_cm = _ribs(mesh, uv_cm, width*3/cols)
    else:
        result = mesh.copy()
    albedo, normals = _swatch(kind)
    if fabric.base_color or fabric.print_style != 'solid':
        # Bake sRGB dye into the color map. Legacy color factors are linear.
        if fabric.base_color:
            base = ImageColor.getrgb(fabric.base_color)
        else:
            rgb = np.asarray(color[:3]) / 255.
            srgb = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
            base = tuple(np.rint(srgb*255).astype(int))
        color = [255, 255, 255, color[3]]
        if fabric.print_style == 'solid':
            dye = Image.new('RGB', albedo.size, base)
        else:
            width, height = width*counts[0], height*counts[1]
            albedo, normals = _repeat(albedo, counts), _repeat(normals, counts)
            accent = ImageColor.getrgb(fabric.accent_color)
            if fabric.print_style == 'fair isle':
                dye = _fair_isle(base, accent, albedo.size)
            else:
                mask = _print_mask(fabric.print_style).resize(albedo.size, Image.Resampling.LANCZOS)
                dye = ImageOps.colorize(mask, base, accent)
        albedo = ImageChops.multiply(albedo, dye)
    material = trimesh.visual.material.PBRMaterial(
        name=kind, baseColorFactor=color, baseColorTexture=albedo,
        normalTexture=normals, doubleSided=True, metallicFactor=0.,
        roughnessFactor=fabric.properties().roughness)
    result.visual = trimesh.visual.TextureVisuals(uv=uv_cm / [width, height], material=material)
    return result
