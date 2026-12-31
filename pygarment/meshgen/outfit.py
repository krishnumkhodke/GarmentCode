"""Sequential cloth draping, ordered from skin to outerwear."""
from copy import deepcopy
from pathlib import Path
import yaml
import trimesh

from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.data_config import Properties
from pygarment.meshgen.boxmeshgen import BoxMesh
from pygarment.meshgen.sim_config import PathCofig
from pygarment.meshgen.simulation import run_sim


def drape_outfit(designs, output, body_name='mean_all',
                 sim_config='assets/Sim_props/gui_sim_props.yaml'):
    """Drape independent design dictionaries, retaining all prior layers as colliders."""
    designs = list(designs)
    if len(designs) < 2:
        raise ValueError('An outfit requires at least two layers')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    body = BodyParameters(Path('assets/bodies') / f'{body_name}.yaml')
    manifest = {
        'body': body_name,
        'layers': [f'patterns/layer_{i:02d}/design_params.yaml' for i in range(1, len(designs) + 1)],
    }
    (output / 'outfit.yaml').write_text(yaml.safe_dump(manifest, sort_keys=False))
    scene = trimesh.Scene()
    inner = []
    issues = []
    for index, design in enumerate(designs, 1):
        name = f'layer_{index:02d}'
        source = output / 'patterns' / name
        source.mkdir(parents=True)
        piece = MetaGarment(name, body, deepcopy(design))
        piece.assert_non_empty(filter_belts=False)
        piece.assembly().serialize(source, to_subfolder=False, with_3d=False,
                                   with_text=False, view_ids=False)
        body.save(source)
        (source / 'design_params.yaml').write_text(yaml.safe_dump({'design': design}, sort_keys=False))
        paths = PathCofig(in_element_path=source, out_path=output, in_name=name,
                          out_name=name, body_name=body_name, smpl_body=False, add_timestamp=False)
        props = Properties(str(sim_config))
        props.set_section_stats('sim', fails={}, sim_time={}, spf={}, fin_frame={},
                                body_collisions={}, self_collisions={})
        props.set_section_stats('render', render_time={})
        mesh = BoxMesh(paths.in_g_spec, props['sim']['config']['resolution_scale'])
        mesh.load()
        mesh.serialize(paths, store_panels=False, uv_config=props['render']['config']['uv_texture'])
        run_sim(mesh.name, props, paths, render_stills=False, inspect_partial=True, inner_layers=tuple(inner))
        props.serialize(paths.element_sim_props)
        stats = props['sim']['stats']
        failures = [key for key, names in stats['fails'].items() if mesh.name in names]
        if failures or not paths.g_sim.exists():
            raise RuntimeError(f'{name} failed to drape: {failures}')
        for prior, count in enumerate(stats.get('layer_intersections', {}).get(mesh.name, []), 1):
            if count:
                issues.append(f'{name} crosses layer_{prior:02d} at {count} mesh edges')
        inner.append(paths.g_sim)
        _append(scene, paths, name, index, piece.fabric)
    scene.export(output / 'outfit.glb')
    return issues


def _append(scene, paths, name, index, fabric=None):
    from pygarment.meshgen.render.features import decorated_scene
    mesh = trimesh.load_mesh(paths.g_sim)
    colors = ['#e5b15f', '#256486', '#80568f', '#41826a']
    color = trimesh.visual.color.hex_to_rgba(colors[(index - 1) % len(colors)])
    from pygarment.meshgen.render.textile import needs_textile_parts, textile_parts
    if needs_textile_parts(fabric, paths):
        mesh = textile_parts(mesh, fabric, paths, color)
    else:
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=color, doubleSided=True, metallicFactor=0,
            roughnessFactor=fabric.properties().roughness if fabric else .85))
    layer = decorated_scene(mesh, paths) if paths.g_features.exists() else trimesh.Scene(mesh)
    for i, geometry in enumerate(layer.dump()):
        scene.add_geometry(geometry, node_name=f'{name}_{i}', geom_name=f'{name}_{i}')
