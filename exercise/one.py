"""
1. Make the same T-shirt with an open and closed front
Keep the body and every other design setting identical. Change only design['shirt']['open_front']['v']. Before running anything, write down your predictions:
- Will both versions still have left_ftorso and right_ftorso?
    yes, meta garments creates a Shirt object in its subs for both cases, only diffrence is in stiching rule and translation of the front panels.
- Will both halves still expose front_in?
    yes, however Shirt only exposes bottom interface. closed front stitches the front in's but open front does not.
- Which entry should disappear from pattern['stitches']?
    stich betweeen left and right front in's should disappear.
- In the box mesh, will the two center-front edges share vertices in both versions?
    no
Then compare the two assembled patterns. Look up the stitch by panel names, since its position in the list can vary. 
Done when: you can point to the line that creates the interface, the line that decides whether to sew it, and the mesh consequence of skipping that line. 
On the open-front branch, also notice the small translations applied to the front panels.
"""
from assets.bodies.body_params import BodyParameters
import yaml
from assets.garment_programs.meta_garment import MetaGarment
from pygarment.data_config import Properties
from datetime import datetime
import shutil
from pathlib import Path

bodies_measurements = {
        # Our model
        'neutral': '../assets/bodies/mean_all.yaml',
        'mean_female': '../assets/bodies/mean_female.yaml',
        'mean_male': '../assets/bodies/mean_male.yaml',

        # SMPL
        'f_smpl': '../assets/bodies/f_smpl_average_A40.yaml',
        'm_smpl': '../assets/bodies/m_smpl_average_A40.yaml'
    }
body_to_use = 'm_smpl'
body = BodyParameters(bodies_measurements[body_to_use])
design = {
    't-shirt': '../assets/design_params/t-shirt.yaml',
    't-shirt-open': '../assets/design_params/t-shirt-open.yaml'
}
designs = {}
for df in design:
    with open(design[df], 'r') as f:
        designs[df] = yaml.safe_load(f)['design']

test_garments = [MetaGarment(df, body, designs[df]) for df in designs]
for piece in test_garments:
    pattern = piece.assembly()
    if piece.is_self_intersecting():
        print(f'{piece.name} is Self-intersecting')
    # Save as json file
    sys_props = Properties('./system.json')
    folder = pattern.serialize(
            Path(sys_props['output']), 
            tag='_' + datetime.now().strftime("%y%m%d-%H-%M-%S"), 
            to_subfolder=True, 
            with_3d=False, with_text=False, view_ids=False,
            with_printable=True
            )

    body.save(folder)
    if piece.name in design:
        shutil.copy(design[piece.name], folder)
    else:
        shutil.copy(design['t-shirt'], folder)

    print(f'Success! {piece.name} saved to {folder}')