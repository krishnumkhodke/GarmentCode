"""Drape designs in order from innermost to outermost on one body."""
import argparse
from pathlib import Path

import yaml

from pygarment.meshgen.outfit import drape_outfit


def read_layers(files):
    """Accept separate designs or a saved outfit with relative design paths."""
    body = 'mean_all'
    if len(files) == 1:
        manifest = yaml.safe_load(files[0].read_text())
        if 'layers' not in manifest:
            raise ValueError('Provide at least two garment designs or an outfit.yaml')
        body = manifest.get('body', body)
        files = [files[0].parent / path for path in manifest['layers']]
    return body, [yaml.safe_load(path.read_text())['design'] for path in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layers', nargs='+', type=Path, help='Ordered design YAML files or outfit.yaml')
    parser.add_argument('--body', help='Override the mannequin (default mean_all for separate designs)')
    parser.add_argument('--output', required=True, type=Path, help='New output directory')
    parser.add_argument('--sim-config', type=Path, default='assets/Sim_props/gui_sim_props.yaml')
    args = parser.parse_args()
    body, designs = read_layers(args.layers)
    for warning in drape_outfit(designs, args.output, args.body or body, args.sim_config):
        print(f'Warning: {warning}')
    print(args.output / 'outfit.glb')


if __name__ == '__main__':
    main()
