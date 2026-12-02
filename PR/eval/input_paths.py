"""Input handling shared by the MulRan and KITTI evaluation entry points."""

from pathlib import Path

import numpy as np


def add_input_arguments(parser):
    parser.add_argument('--dataset-root', type=Path, help='Root of the scans referenced by the index files')
    parser.add_argument('--index-dir', type=Path, help='Directory of query/database pickles; defaults to dataset root')
    parser.add_argument('--mos-labels', type=Path, help='Root of aligned MOS predictions; enables binary feature masking')


def configure_inputs(parser, params, args):
    params.dataset_folder = str((args.dataset_root or Path(params.dataset_folder)).expanduser().resolve())
    params.eval_index_dir = (args.index_dir or Path(params.dataset_folder)).expanduser()
    params.mos_labels = args.mos_labels.expanduser() if args.mos_labels else None
    if not Path(params.dataset_folder).is_dir():
        parser.error(f"Scan directory does not exist: {params.dataset_folder}")
    if params.mos_labels is not None:
        if not params.mos_labels.is_dir():
            parser.error(f"MOS prediction directory does not exist: {params.mos_labels}")
        if params.model_params.version not in ('MinkLoc3D-I', 'MinkLoc3D-SI'):
            parser.error('MOS feature masking requires an intensity-enabled model config (-I or -SI).')


def apply_mos_mask(pc, filename, params):
    if getattr(params, 'mos_labels', None) is None:
        return

    scan_path = Path(filename)
    directory = params.mos_labels
    if params.dataset_name == 'kitti':
        directory = directory / 'sequences'
    label_path = directory / scan_path.parent.parent.name / 'predictions' / scan_path.with_suffix('.label').name
    labels = np.fromfile(label_path, dtype=np.uint32) & 0xFFFF
    if len(labels) != len(pc):
        raise ValueError(f"MOS label count differs from point count: {label_path} ({len(labels)} != {len(pc)})")

    # Preserve the archived masking method: keep XYZ and use a binary fourth channel.
    pc[:, 3] = labels != 251
