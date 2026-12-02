import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from torchtyping import TensorType
import MinkowskiEngine as ME
from models.transformer.pipline import PPLoc3D
from models.transformer.local_feature import LocalFeature
from models.transformer.global_feature import GlobalFeature
from models.transformer.final_feature import FinalFeature
from models.transformer.transformers import TransformerCrossEncoderLayer, TransformerCrossEncoder
from models.MinkowskiEngine.customminkunet import CustomMinkUNet
from models.backbones_3d.pointnet import PointNetfeat
from models.backbones_3d.sa import SA

class ClassNet(nn.Module):
    def __init__(self, hparams: dict):
        super().__init__()

        self.dt_prediction = hparams["MODEL"]["DELTA_T_PREDICTION"]
        self.voxel_size = hparams["DATA"]['VOXEL_SIZE']
        self.point_cloud_range = hparams["DATA"]['POINT_CLOUD_RANGE']
        ds = self.voxel_size[0]
        self.quantization_seg = torch.Tensor([ds, ds, ds])
        self.quantization_mos = torch.Tensor([ds, ds, ds, self.dt_prediction])


        self.m_in = hparams["MODEL"]["VOXEL_WISE"]["in_feature"]
        self.m_out = hparams["MODEL"]["VOXEL_WISE"]["out_feature"]
        self.conv0_kernel_size = hparams["MODEL"]["VOXEL_WISE"]["kernel_size"]
        self.dimension = hparams["MODEL"]["VOXEL_WISE"]["dimension"]

        self.mos_out = hparams["MODEL"]["MOS_CLASS"]
        self.out_channels = hparams["MODEL"]["SEG_CLASS"]
        self.num_feature_in = hparams["MODEL"]["CROSS_ATTENTION"]["num_feature_in"]

        self.MinkUNet = CustomMinkUNet(in_channels=1, out_channels=self.mos_out, D=4)

        self.sector = hparams["MODEL"]["POINT_WISE"]["sector"]
        self.npoint = hparams["MODEL"]["POINT_WISE"]["npoint"]
        self.k = hparams["MODEL"]["POINT_WISE"]["knn"]
        self.d = hparams["MODEL"]["POINT_WISE"]["divice"]
        self.num_points = hparams["MODEL"]["POINT_WISE"]["num_points"]

        self.local_feature = LocalFeature(sectors=self.sector, npoint=self.npoint,
                                          k=self.k, d=self.d, num_points=self.npoint*self.d)
        self.global_feature = GlobalFeature(sectors=self.sector, npoint=self.npoint,
                                            num_points=self.num_points, out_channels=self.out_channels)
        self.final_feature = FinalFeature(sectors=self.sector, npoint=self.npoint,
                                          k=self.k, d=self.d)

        self.nss = hparams["MODEL"]["CROSS_ATTENTION"]["num_sub_sectors"]
        self.nhead = hparams["MODEL"]["CROSS_ATTENTION"]["num_heads"]
        self.dim_feedforward = hparams["MODEL"]["CROSS_ATTENTION"]["d_feedforward"]
        self.dropout = hparams["MODEL"]["CROSS_ATTENTION"]["dropout"]
        self.transformer_act = hparams["MODEL"]["CROSS_ATTENTION"]["transformer_act"]
        self.pre_norm = hparams["MODEL"]["CROSS_ATTENTION"]["pre_norm"]
        self.attention_type = hparams["MODEL"]["CROSS_ATTENTION"]["attention_type"]
        self.sa_val_has_pos_emb = hparams["MODEL"]["CROSS_ATTENTION"]["sa_val_has_pos_emb"]
        self.ca_val_has_pos_emb = hparams["MODEL"]["CROSS_ATTENTION"]["ca_val_has_pos_emb"]
        self.num_encoder_layers = hparams["MODEL"]["CROSS_ATTENTION"]["num_encoder_layers"]
        self.transformer_encoder_has_pos_emb = hparams["MODEL"]["CROSS_ATTENTION"]["transformer_encoder_has_pos_emb"]


        encoder_layer = TransformerCrossEncoderLayer(
            d_model=self.num_feature_in,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation=self.transformer_act,
            normalize_before=self.pre_norm,
            sa_val_has_pos_emb=self.sa_val_has_pos_emb,
            ca_val_has_pos_emb=self.ca_val_has_pos_emb,
            attention_type=self.attention_type,
        )
        self.transformer_encoder = TransformerCrossEncoder(
            cross_encoder_layer=encoder_layer,
            num_layers=self.num_encoder_layers,
            norm=nn.LayerNorm(self.num_feature_in) if self.transformer_encoder_has_pos_emb else None,
            return_intermediate=False)



        self.dconv1 = nn.Conv1d(self.num_feature_in, self.num_feature_in, 1)
        self.dconv2 = nn.Conv1d(self.num_feature_in, self.out_channels, 1, bias=True)
        self.dbn1 = nn.BatchNorm1d(self.num_feature_in)

        self.pointnet_seg = PointNetfeat(num_points=self.num_points, global_feat=False,
                                         feature_transform=False, max_pool=True, out_channels=self.num_feature_in)

        self.final_base = ME.MinkowskiConvolution(self.m_out, 1, kernel_size=1, bias=True, dimension=self.dimension)
        self.final_car = ME.MinkowskiConvolution(self.m_out, 1, kernel_size=1, bias=True, dimension=self.dimension)
        self.final_person = ME.MinkowskiConvolution(self.m_out, 1, kernel_size=1, bias=True, dimension=self.dimension)
        self.final_cyclist = ME.MinkowskiConvolution(self.m_out, 1, kernel_size=1, bias=True, dimension=self.dimension)

        # receptive field
        self.conv_base = nn.Sequential(
            ME.MinkowskiConvolution(
                self.m_out, self.m_out, kernel_size=[1, 1, 1], stride=1, dimension=3),
            ME.MinkowskiBatchNorm(self.m_out),
            ME.MinkowskiReLU(inplace=True)
        )

        self.conv_car = nn.Sequential(
            ME.MinkowskiConvolution(
                self.m_out, self.m_out, kernel_size=[4, 2, 2], stride=1, dimension=3),
            ME.MinkowskiBatchNorm(self.m_out),
            ME.MinkowskiReLU(inplace=True)
        )

        self.conv_person = nn.Sequential(
            ME.MinkowskiConvolution(
                self.m_out, self.m_out, kernel_size=[1, 1, 2], stride=1, dimension=3),
            ME.MinkowskiBatchNorm(self.m_out),
            ME.MinkowskiReLU(inplace=True)
        )

        self.conv_cyclist = nn.Sequential(
            ME.MinkowskiConvolution(
                self.m_out, self.m_out, kernel_size=[2, 1, 2], stride=1, dimension=3),
            ME.MinkowskiBatchNorm(self.m_out),
            ME.MinkowskiReLU(inplace=True)
        )

        self.sa_module = SA(hparams)


    def time_feat_size(self, x) -> List[int]:
        _, time_feat_size = torch.unique(x[:, -1], return_counts=True)
        return time_feat_size.tolist()

    def batch_feat_size(self, x) -> List[int]:
        _, batch_feat_size = torch.unique(x[:, 0], return_counts=True)
        return batch_feat_size.tolist()

    def batch_tolist(self, x: TensorType, seq: List[int]) -> List[TensorType]:
        x = list(torch.split(x, seq))
        return x

    def my_combine_cross_attention(self, x, y_c, y_f, time_file=None):
        x_batch_feat_size = self.batch_feat_size(x.C)
        y_batch_feat_size = self.batch_feat_size(y_c)

        x_feats_un = self.batch_tolist(x.F, x_batch_feat_size)
        y_feats_un = self.batch_tolist(y_f, y_batch_feat_size)

        x_feats_un_reshape = [x_feats_un[i].view(self.nss, -1, self.num_feature_in) for i in range(len(x_feats_un))]
        y_feats_un_reshape = [y_feats_un[i].view(self.nss, -1, self.num_feature_in) for i in range(len(y_feats_un))]

        x_feats_padded = torch.cat(x_feats_un_reshape, dim=0).permute(1, 0, 2)
        y_feats_padded = torch.cat(y_feats_un_reshape, dim=0).permute(1, 0, 2)

        x_feats_mask = torch.zeros(x_feats_padded.shape[1], x_feats_padded.shape[0], dtype=torch.bool).to(
            x_feats_padded.device)
        y_feats_mask = torch.zeros(y_feats_padded.shape[1], y_feats_padded.shape[0], dtype=torch.bool).to(
            y_feats_padded.device)

        x_feats_cond, y_feats_cond, cross_attention_time_dict = self.transformer_encoder(
            x_feats_padded, y_feats_padded,
            src_key_padding_mask=x_feats_mask,
            tgt_key_padding_mask=y_feats_mask,
            src_pos=None,
            tgt_pos=None,
            time_file=time_file
        )

        x_feats_cond = torch.squeeze(x_feats_cond, dim=0).permute(1, 0, 2)
        y_feats_cond = torch.squeeze(y_feats_cond, dim=0).permute(1, 0, 2)

        x_feats = x_feats_cond.contiguous().view(-1, self.num_feature_in)
        y_feats = y_feats_cond.contiguous().view(-1, self.num_feature_in)

        x = ME.TensorField(features=x_feats, coordinates=x.C.type_as(x_feats))

        return x, y_feats, cross_attention_time_dict


    def forward(self, batch_dict):



        # divide by time dense point cloud
        past_point_clouds = batch_dict["past_point_clouds"]
        past_batch_size = self.time_feat_size(past_point_clouds)
        past_un = self.batch_tolist(past_point_clouds[:, 0:3], past_batch_size)
        quantization_seg = self.quantization_seg.type_as(past_point_clouds[0])

        # segnet
        x_seg_c = [
            torch.div(past, quantization_seg) for past in past_un
        ]

        x_seg_f = [
            torch.ones(len(past), 1).type_as(past)
            for past in past_un
        ]

        c, f = ME.utils.sparse_collate(x_seg_c, x_seg_f)
        x_seg_tf = ME.TensorField(features=f, coordinates=c.type_as(f))

        # backbone
        x_seg_sparse = x_seg_tf.sparse()
        x_seg = self.MinkUNet(x_seg_sparse, batch_dict)

        batch_dict = self.sa_module(batch_dict)
        y_seg_lf = batch_dict['point_features']
        y_seg_gf = self.global_feature(y_seg_lf)

        x_seg = ME.TensorField(features=y_seg_gf, coordinates=c.type_as(f))

        # # sparse point cloud
        # past_point_clouds = batch_dict["past_point_clouds"]
        # past_batch_size = self.time_feat_size(past_point_clouds)
        # past_un = self.batch_tolist(past_point_clouds[:, 0:3], past_batch_size)

        # # point-wise featrue
        # y_seg_c = torch.stack([past for past in past_un])
        # # y_seg_f = self.pointnet_seg(y_seg_c.unsqueeze(1))
        # y_seg_lf = self.local_feature(y_seg_c.unsqueeze(1), x_seg_head.F)
        # y_seg_gf = self.global_feature(y_seg_lf)
        #
        # # sector cross attetion
        # y_seg_c_list = [item for item in y_seg_c]
        # y_seg_c = ME.utils.batched_coordinates(y_seg_c_list).to(y_seg_c.device)
        # y_seg = y_seg_gf.view(-1, self.num_feature_in)
        # x_seg_att, y_seg_att, cross_attention_time_dict = self.my_combine_cross_attention(x_seg_back, y_seg_c, y_seg)
        #
        # # point-wise multi-head
        # y_seg_att = y_seg_att.contiguous().view(-1, self.num_points, self.num_feature_in, 1).permute(0, 2, 1, 3)
        # y_seg_ff = self.final_feature(y_seg_att)

        x_seg = x_seg.sparse()

        # voxel-wise multi-head
        x_base = self.conv_base(x_seg)
        x_car = self.conv_car(x_seg)
        x_person = self.conv_person(x_seg)
        x_cyclist = self.conv_cyclist(x_seg)

        x_base = self.final_base(x_base)
        x_car = self.final_car(x_car)
        x_person = self.final_person(x_person)
        x_cyclist = self.final_cyclist(x_cyclist)

        x_f_final = torch.cat((x_base.F, x_car.F, x_person.F, x_cyclist.F), dim=-1)
        preb_seg = ME.SparseTensor(features=x_f_final, coordinates=x_seg.C)
        x_seg_out = preb_seg.slice(x_seg_tf)
        x_seg_out.coordinates[:, 1:] = torch.mul(x_seg_out.coordinates[:, 1:], quantization_seg)


        return x_seg_out.F, x_seg_out.F, None
