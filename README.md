# DASC-Net

Experiment package for *Dynamic-Aware and Static Context Network for
large-scale 3D place recognition*, Knowledge-Based Systems 319 (2025), 113577.
[Paper DOI](https://doi.org/10.1016/j.knosys.2025.113577).

| Stage | Source in the original workspace | Start here |
| --- | --- | --- |
| Moving object segmentation (MOS) | `SegDenseMos` | [MOS instructions](MOS/README.md) |
| Place recognition (PR) | `DRIR-Net-new` | [PR instructions](PR/README.md) |

Each stage has its own configuration, evaluation scripts, and pretrained
weights. Work from the relevant stage directory: both stages use local
import names such as `models`.

For a PR run, first prepare the fixed-size scans and query/database index
files. To include MOS, generate labels aligned with those scans or prepare
a separate tree of filtered, resampled scans. The PR README explains the
difference between these inputs.

Prepare the datasets, downsampled scans, and pose CSVs before evaluation.
The included index generators use the prepared pose CSVs to build query
and database index files. Use checkpoint and pickle files only from trusted
sources.
