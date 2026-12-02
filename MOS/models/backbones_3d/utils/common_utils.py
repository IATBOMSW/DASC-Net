import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def get_voxel_centers(voxel_coords, voxel_size, point_cloud_range):
    """
    Args:
        voxel_coords: (N, 3)
        voxel_size:
        point_cloud_range:

    Returns:

    """
    assert voxel_coords.shape[1] == 3
    voxel_centers = voxel_coords[:, [0, 1, 2]].float()  # (xyz)
    voxel_size = torch.tensor(voxel_size, device=voxel_centers.device).float()
    # pc_range = torch.tensor(point_cloud_range[0:3], device=voxel_centers.device).float()
    voxel_centers = (voxel_centers + 0.5) * voxel_size
    return voxel_centers