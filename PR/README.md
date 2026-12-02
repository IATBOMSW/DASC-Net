# Place Recognition

This is the PR branch of the paper (§3.3), from `DRIR-Net-new`. The active
model is `MinkLoc` in `models/minkloc.py`, which uses the sector-based
`PPLoc3D` point encoder, the MinkFPN voxel backbone with cross-attention
(`models/minkfpn.py`), and GeM pooling for a 256-dimensional descriptor.

## Weights

| Dataset | Weight in `weights/` | Model config in `config/` |
| --- | --- | --- |
| MulRan | `dasc_pr_mulran_s.pth` | `model_config_s.txt` |
| MulRan | `dasc_pr_mulran_si.pth` (default) | `model_config_mulran.txt` |
| KITTI | `dasc_pr_kitti_s.pth` | `model_config_s.txt` |
| KITTI | `dasc_pr_kitti_si.pth` (default) | `model_config_kitti.txt` |

S drops the fourth input channel; SI uses it. These configs use quantization
`2.5,2.0,1.875`, the 8192-point input, and the 256-dimensional output.

## Environment

Use Linux, CUDA and matching PyTorch, torchvision and MinkowskiEngine builds.
The upstream MinkLoc3D-SI notes reference Python 3.8/CUDA 11.0/
MinkowskiEngine 0.5.0. For this modified branch, start with Python 3.8,
a compatible PyTorch 1.x stack, and MinkowskiEngine 0.5.x, then install
`pip install -r requirements.txt` from `PR/`. The documented models disable
local self-attention and do not require the custom CUDA extension; its source
is retained under `models/transformer/cuda_ops/` for optional variants.
Use a dedicated environment (the local package is named `datasets`).

## Prepare scans and indices

The evaluation programs expect **8192 float32 XYZI points per scan**, not
the raw full-size dataset or MOS's KITTI XYZ+semantic format. For S weights
the eval loader still reads four values per point before discarding I.
Prepare the sampled scans and pose CSVs before generating indices.

```text
DATA/
  KITTI/sequences_fps_cos_256_32/08/
    velodyne/000000.bin
    poses_split1.csv
    poses_split2.csv
  Mulran/cos_fps/DCC01/
    Ouster/<timestamp>.bin
    scan_poses.csv
  ...  # three runs each for DCC, KAIST and Riverside
```

All pose CSVs have a `timestamp,northing,easting` header. Use the same
coordinate convention as the split boxes in the generators (positions in
meters). MulRan timestamps are the scan stems; KITTI timestamps are integer
frame indices (padded to six digits when resolving `.bin`). If your two
KITTI CSVs were already subsampled, they must remain aligned to the scan
filenames. Generators store paths relative to `DATA`; use `--runs-folder` to
change the dataset subdirectory.

From `PR/`, set `DATA` and `INDEX` to your paths:

```bash
DATA=/path/to/datasets
INDEX=/path/to/evaluation_indices
python generating_queries_mulran/generate_test_sets_mulran.py \
  --dataset-root "$DATA" --output-dir "$INDEX"
python generating_queries_kitti/generate_test_sets_kitti.py \
  --dataset-root "$DATA" --output-dir "$INDEX"
```

The MulRan generator uses the three 150 m test boxes per scene, samples
every tenth input row, and indexes positives within 25 m across runs.
The KITTI generator uses the supplied split CSVs and spatial filters for
cross-split evaluation. It does not make a time-based split from the raw
trajectory. Its default match radius is 5 m; pass `--radius 25` to use
a 25 m match radius.

## Evaluate

Run from `PR/`. `--dataset-root` overrides the folder in
`config/config_*.txt`; `--index-dir` points to the generated pickles.
Omit `--location` to evaluate all three MulRan scenes. The scripts print
AR@N (the first value is AR@1) and AR@1% per scene.

```bash
# MulRan with the S configuration
python -m eval.evaluate_mulran --dataset-root "$DATA" --index-dir "$INDEX" \
  --model_config config/model_config_s.txt \
  --weights weights/dasc_pr_mulran_s.pth

# KITTI with the S configuration
python -m eval.evaluate_kitti --dataset-root "$DATA" --index-dir "$INDEX" \
  --model_config config/model_config_s.txt \
  --weights weights/dasc_pr_kitti_s.pth

# Intensity-enabled weights, with MOS label masks
MOS="$(cd ../MOS && pwd)"
python -m eval.evaluate_mulran --dataset-root "$DATA" --index-dir "$INDEX" \
  --mos-labels "$MOS/preb_out_mulran/Mulran/mos_preb"
python -m eval.evaluate_kitti --dataset-root "$DATA" --index-dir "$INDEX" \
  --mos-labels "$MOS/preb_out/Seg/mos_preb"
```

The last two commands use the SI defaults. Only use sparse MOS labels from
the **same scan and point order**.
KITTI looks for `sequences/08/predictions/<frame>.label` below
`--mos-labels`; MulRan uses `<run>/predictions/<timestamp>.label`.
This option sets the fourth channel to 0 for moving ID 251 and 1 otherwise,
without removing any XYZ points.
For a physically filtered experiment, resample the static clouds to 8192
and use their separate `--dataset-root` with corresponding relative paths
in the index files. Omit `--mos-labels` for that run.

Additional robustness, timing, threshold, and training scripts are included.
The commands above use `eval.evaluate_mulran` and `eval.evaluate_kitti`.
