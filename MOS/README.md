# Moving Object Segmentation

This is the paper's §3.2 implementation from `SegDenseMos`.
`models/MinkowskiEngine/customminkunet.py` and
`models/MinkowskiEngine/minkunet.py` provide the 4D motion U-Net and its
multi-scale `SelectiveInceptionBlock` with ECA. In
`models/models.py`, `SegModel` feeds the current sparse logits and current
raw XYZ at different timestamps to `MinkFPNDense`
(`models/MinkLoc/minkfpn.py`), which has separate motion and semantic heads.

## Weights

| Checkpoint                          | Use                                                                        |
| ----------------------------------- | -------------------------------------------------------------------------- |
| `weights/dasc_mos.ckpt`           | Default for KITTI, MulRan, and DOALS predictions and Lightning validation. |
| `weights/dasc_mos_alternate.ckpt` | Alternate checkpoint for the same model and configs.                       |

## Environment

Use Linux and a CUDA GPU. A starting point for the legacy modules is Python
3.8, CUDA 11.x, matching PyTorch 1.x (at least 1.10) and MinkowskiEngine 0.5.x.
Install the CUDA-enabled build of MinkowskiEngine for the same PyTorch and
CUDA versions. From `MOS/`, install `pip install -r requirements.txt`
afterwards; old Lightning releases may require `pip<24.1`.
`setup.py` and PointNet2 sources are included for legacy branches; the
documented MOS entry points do not require their optional CUDA extension.
These environment suggestions are based on imports, not a tested lockfile.

## SemanticKITTI-MOS (sequence 08)

Edit `DATA.SCAN_PATH` and `DATA.SCAN_RAW` in `config/config.yaml` to match
your paths. `SCAN_PATH` and `SCAN_RAW` are parents of `08/`, not the dataset root.

```text
sequences_fps_cos_256_32/08/
  velodyne/000000.bin     # float32 XYZ + semantic label ID, 8192 rows
  poses.txt               # SuMa odometry in the format expected by this loader
  calib.txt               # KITTI Tr (LiDAR-to-camera calibration)
sequences/08/
  velodyne/000000.bin     # original float32 XYZI
  labels/000000.label     # one uint32 packed semantic/instance label per raw point
```

The two trees must contain the same ordered scan stems. Supply one pose per
sparse scan in order. The paper samples 256 azimuth sectors by 32 points after
cosine height warping, then aligns 10 scans. Use the original preprocessed data
or recreate it with identical sampling and point order; the active dataloader
does not generate it. Do not pass PR's XYZI as the KITTI MOS training input:
the sparse MOS loader reads its fourth value as a semantic label ID.

From `MOS/`, with the YAML paths set:

```bash
python -m scripts.predict_mos_raw --config config/config.yaml --split valid
python scripts/evaluate_mos.py --dataset /path/to/KITTI/sequences \
  --predictions preb_out_raw/Seg/mos_preb --split valid

python -m scripts.predict_mos --config config/config.yaml --split valid
python scripts/evaluate_mos_sparse.py --dataset /path/to/KITTI/sequences_fps_cos_256_32 \
  --predictions preb_out/Seg/mos_preb --split valid --embedded-labels
```

The first pair measures dense/raw moving IoU; the second measures sparse
moving IoU. Pass `--weights weights/dasc_mos_alternate.ckpt` to select the
alternate checkpoint. `scripts/validation.py` is the Lightning validation path with
training-style metrics. The default `RAW_TIME_INDEX: 1` keeps the current sparse
and raw timestamps distinct; setting it to 0 uses the same timestamp on the
same frame.
For retraining, `python -m scripts.train --config config/config.yaml` uses the
sequence split 00-07 and 09-10 for training, 08 for validation.

## DOALS town

Set `SCAN_PATH` and `SCAN_RAW` in `config/config_town.yaml`.
The unfiltered layout is `<SCAN_RAW>/town/data/<frame>.bin`, float32
`x,y,z,motion_flag` where 0 is static and 1 is moving (-1 is ignored).
The pose file is `<SCAN_PATH>/town/data_poses_kitti.txt`, and the sparse
clouds are read from `<SCAN_PATH>/town/data/`. The config uses the same root
for both by default; if using a preprocessed sparse tree, keep the stems aligned.

```bash
python -m scripts.predict_mos_town_raw --config config/config_town.yaml
python scripts/evaluate_mos_town.py --dataset /path/to/small_town_simulation \
  --predictions preb_out_town_raw/Town/mos_preb
```

## MulRan and PR input

In `config/config_mulran.yaml`, point `SCAN_PATH` to the sparse tree and
`SCAN_RAW` to the raw tree. Both use `<run>/Ouster/<timestamp>.bin`
(float32 four channels); every sparse run also needs `scan_poses.txt` from
KISS-ICP, one 3x4 or 4x4 pose per scan in LiDAR coordinates. Select desired
runs under `DATA.SPLIT.TEST`.

```bash
python -m scripts.predict_mos_mulran_icp --config config/config_mulran.yaml
python -m scripts.predict_mos_mulran_icp_raw_filter --config config/config_mulran.yaml
```

The first exports sparse `*.label` under `preb_out_mulran/Mulran/mos_preb/`
with moving ID 251. Use the same point order in the PR XYZI scans for
feature masking. The second exports variable-length static XYZI under
`preb_out_mulran_raw_filter/Mulran/point_clouds/`; this copy preserves the
original intensity instead of writing the model's time coordinate. Resample
to 8192 before using those files in PR. MulRan MOS was visualized in the paper.
