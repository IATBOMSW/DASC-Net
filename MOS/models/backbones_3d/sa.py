import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.backbones_3d.pointnet2_stack import pointnet2_modules as pointnet2_stack_modules
from models.backbones_3d.utils import common_utils
from typing import List
from torchtyping import TensorType

from vispy.scene import visuals, SceneCanvas
from .pointnet2_stack.visualize import VoxelLaserScanVis

class SA(nn.Module):
    def __init__(self, hparams: dict):
        super().__init__()

        self.point_cloud_range = np.array(hparams["DATA"]["POINT_CLOUD_RANGE"])
        self.voxel_size = hparams["DATA"]['VOXEL_SIZE']
        self.dt_prediction = hparams["DATA"]['DELTA_T_DATA']
        ds = self.voxel_size[0]
        self.quantization = torch.Tensor([ds, ds, ds, self.dt_prediction])
        self.n_past_steps = hparams["MODEL"]['N_PAST_STEPS']

        self.SA_cfg = hparams["MODEL"]["PFE"]["SA_LAYER"]
        self.SA_layers = nn.ModuleList()
        self.SA_layer_names = []
        self.downsample_times_map = {}

        c_in = 0

        for src_name in hparams["MODEL"]["PFE"]["FEATURES_SOURCE"]:
            if src_name in ['bev', 'raw_points']:
                continue
            self.downsample_times_map[src_name] = self.SA_cfg[src_name]["DOWNSAMPLE_FACTOR"]

            if self.SA_cfg[src_name].get('INPUT_CHANNELS', None) is None:
                input_channels = self.SA_cfg[src_name]["MLPS"][0][0] \
                    if isinstance(self.SA_cfg[src_name]["MLPS"][0], list) else self.SA_cfg[src_name]["MLPS"][0]
            else:
                input_channels = self.SA_cfg[src_name]['INPUT_CHANNELS']

            cur_layer, cur_num_c_out = pointnet2_stack_modules.build_local_aggregation_module(
                input_channels=input_channels, config=self.SA_cfg[src_name]
            )
            self.SA_layers.append(cur_layer)
            self.SA_layer_names.append(src_name)

            c_in += cur_num_c_out

        self.vsa_point_feature_fusion = nn.Sequential(
            nn.Linear(c_in, hparams["MODEL"]["PFE"]["NUM_OUTPUT_FEATURES"], bias=False),
            nn.BatchNorm1d(hparams["MODEL"]["PFE"]["NUM_OUTPUT_FEATURES"]),
            nn.ReLU(),
        )

        self.sa_mos = nn.Sequential(
            nn.Linear(hparams["MODEL"]["PFE"]["NUM_OUTPUT_FEATURES"],
                      hparams["MODEL"]["PFE"]["NUM_OUTPUT_MOS"], bias=True),
        )

        self.sa_seg = nn.Sequential(
            nn.Linear(hparams["MODEL"]["PFE"]["NUM_OUTPUT_FEATURES"],
                      hparams["MODEL"]["PFE"]["NUM_OUTPUT_SEG"], bias=True),
        )


    def batch_feat_size(self,x) -> List[int]:
        _, batch_feat_size = torch.unique(x[:,-1], return_counts=True)
        return batch_feat_size.tolist()

    def batch_tolist(self, x:TensorType, seq:List[int]) -> List[TensorType]:
        x = list(torch.split(x, seq))
        return x

    @staticmethod
    def aggregate_keypoint_features_from_one_source(
            batch_size, aggregate_func, xyz, xyz_features, xyz_bs_idxs, new_xyz, new_xyz_batch_cnt,
            filter_neighbors_with_roi=False, radius_of_neighbor=None, num_max_points_of_part=200000, rois=None,
            n_past_steps=10
    ):
        """

        Args:
            aggregate_func:
            xyz: (N, 3)
            xyz_features: (N, C)
            xyz_bs_idxs: (N)
            new_xyz: (M, 3)
            new_xyz_batch_cnt: (batch_size), [N1, N2, ...]

            filter_neighbors_with_roi: True/False
            radius_of_neighbor: float
            num_max_points_of_part: int
            rois: (batch_size, num_rois, 7 + C)
        Returns:

        """
        xyz_batch_cnt = xyz.new_zeros(batch_size).int()
        if filter_neighbors_with_roi:
            point_features = torch.cat((xyz, xyz_features), dim=-1) if xyz_features is not None else xyz
            point_features_list = []
            for bs_idx in range(batch_size):
                bs_mask = (xyz_bs_idxs == bs_idx)
                _, valid_mask = sample_points_with_roi(
                    rois=rois[bs_idx], points=xyz[bs_mask],
                    sample_radius_with_roi=radius_of_neighbor, num_max_points_of_part=num_max_points_of_part,
                )
                point_features_list.append(point_features[bs_mask][valid_mask])
                xyz_batch_cnt[bs_idx] = valid_mask.sum()

            valid_point_features = torch.cat(point_features_list, dim=0)
            xyz = valid_point_features[:, 0:3]
            xyz_features = valid_point_features[:, 3:] if xyz_features is not None else None
        else:
            # for batch=1
            for bs_idx in range(batch_size):
                xyz_batch_cnt[bs_idx] = (xyz_bs_idxs == bs_idx).sum()
            # for batch=10
            # for bs_idx in range(batch_size):
            #     xyz_batch_cnt[bs_idx] = (xyz_bs_idxs == (bs_idx-n_past_steps+1)).sum()

        pooled_points, pooled_features = aggregate_func(
            xyz=xyz.contiguous(),
            xyz_batch_cnt=xyz_batch_cnt,
            new_xyz=new_xyz,
            new_xyz_batch_cnt=new_xyz_batch_cnt,
            features=xyz_features.contiguous(),
        )
        return pooled_features

    def forward(self, batch_dict):
        batch_size = 1
        keypoints = batch_dict["keypoint"]
        # keypoints_feature = batch_dict["point_features"]
        new_xyz = keypoints[:, 0:3].contiguous()

        # batch_size = self.n_past_steps
        # keypoints = batch_dict["past_point_clouds"]
        # # keypoints_feature = batch_dict["point_features"]
        # new_xyz = keypoints[:, 0:3].contiguous()

        new_xyz_batch_list = self.batch_feat_size(keypoints)
        new_xyz_batch_cnt = torch.Tensor(new_xyz_batch_list).int().to(keypoints.device)

        # new_xyz_batch_cnt = new_xyz.new_zeros(batch_size).int()
        # for k in range(batch_size):
        #     new_xyz_batch_cnt[k] = (keypoints[:, -1]*10 == (k+1-batch_size)).sum()


        point_features_list = []

        for k, src_name in enumerate(self.SA_layer_names):
            past_coords = batch_dict['multi_scale_3d_features'][src_name].C
            # past_coords = torch.mul(past_coords[:, 1:], self.quantization)
            past_features = batch_dict['multi_scale_3d_features'][src_name].F

            # value_mask = torch.tensor([-9, -6, -3, 0]).to(past_coords.device)
            value_mask = torch.tensor([1]).to(past_coords.device)
            past_mask = torch.isin(past_coords[:, -1], value_mask)
            cur_coords = past_coords[past_mask]
            cur_features = past_features[past_mask]

            # cur_coords = past_coords
            # cur_features = past_features

            xyz = common_utils.get_voxel_centers(
                cur_coords[:, 1:4], voxel_size=self.voxel_size, point_cloud_range=self.point_cloud_range
            )

            # # new canvas prepared for visualizing data
            # canvas = SceneCanvas(keys='interactive', show=True)
            # vis = VoxelLaserScanVis(canvas=canvas)
            # vis.run(new_xyz=keypoints, xyz=xyz)

            # xyz_bs_idxs=cur_coords[:, -1], for batch_size=10
            # xyz_bs_idxs=cur_coords[:, 0], for batch_size=1
            pooled_features = self.aggregate_keypoint_features_from_one_source(
                batch_size=batch_size, aggregate_func=self.SA_layers[k],
                xyz=xyz.contiguous(), xyz_features=cur_features, xyz_bs_idxs=cur_coords[:, 0],
                new_xyz=new_xyz, new_xyz_batch_cnt=new_xyz_batch_cnt,
                filter_neighbors_with_roi=False,
                radius_of_neighbor=None,
                rois=None,
                n_past_steps=self.n_past_steps
            )

            point_features_list.append(pooled_features)

        point_features = torch.cat(point_features_list, dim=-1)
        # point_features = torch.cat((keypoints_feature, point_features), dim=-1)

        # for mlp
        # batch_dict['point_features_before_fusion'] = point_features.view(-1, point_features.shape[-1])
        point_features = self.vsa_point_feature_fusion(point_features.view(-1, point_features.shape[-1]))
        # point_mos = self.sa_mos(point_features)
        # point_seg = self.sa_seg(point_features)
        # return point_mos, point_seg
        point_features = self.sa_mos(point_features)
        return point_features


        # # for voxel
        # batch_dict['point_features'] = self.batch_tolist(point_features, new_xyz_batch_list)
        # batch_dict['point_coords'] = self.batch_tolist(keypoints[:, 0:3], new_xyz_batch_list)
        # return batch_dict