"""Deterministic, periodically sampled leather grain. UV repeat is in centimetres."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor
import trimesh

REPEAT_CM = 45
DEFAULT_DYE = '#613F2D'


@lru_cache(maxsize=1)
def _grain():
    from scipy.ndimage import gaussian_filter, map_coordinates
    size = 1024
    rng = np.random.default_rng(48)
    coords = np.indices((size, size), dtype='f') / size

    def noise(count):
        grid = rng.standard_normal((count, count), dtype='f')
        field = map_coordinates(grid, coords * count, order=3, mode='grid-wrap')
        return (field - field.mean()) / field.std()

    # Large variations in the dye and smaller scattered worn, polished ridges.
    dye = .65*noise(7) + .5*noise(17) + .45*noise(39) + .3*noise(92)
    hide = noise(149)
    pores = noise(520)
    grain = rng.standard_normal((size, size), dtype='f')
    fissures = np.exp(-5*(hide + .22*pores)**2)
    scuffs = np.clip(.53*dye + .7*noise(64) + .5*pores - 1.3, 0, 2)
    tone = 5.6*dye + 2.5*hide + 2*pores + 3*grain - 5*fissures + 18*scuffs
    relief = gaussian_filter(.08*hide + .05*pores + .05*grain - .14*fissures, .45, mode='wrap')
    dx = np.roll(relief, -1, 1) - np.roll(relief, 1, 1)
    dy = np.roll(relief, 1, 0) - np.roll(relief, -1, 0)
    normal = np.dstack((-dx, -dy, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # glTF packs roughness in green and metallic in blue.
    roughness = np.clip(.55 - .035*dye + .05*fissures - .08*scuffs + .025*grain, .32, .8)
    packed = np.dstack((np.ones_like(dx), roughness, np.zeros_like(dx)))
    return (tone, Image.fromarray(((normal+1)*127.5).astype('uint8')),
            Image.fromarray((packed*255).astype('uint8')))


def leather(base_color=DEFAULT_DYE, *, dye=None):
    """Make a weathered, nonmetallic PBR swatch. Color is sRGB hex."""
    tone, normal, packed = _grain()
    rgb = np.array(dye if dye is not None else ImageColor.getrgb(base_color), dtype='f')
    albedo = rgb + tone[..., None] * np.clip(.5 + rgb/160., .5, 1.25)
    return trimesh.visual.material.PBRMaterial(
        name='Weathered leather', doubleSided=True, metallicFactor=0., roughnessFactor=1.,
        baseColorTexture=Image.fromarray(np.clip(albedo, 0, 255).astype('uint8')),
        normalTexture=normal, metallicRoughnessTexture=packed)
