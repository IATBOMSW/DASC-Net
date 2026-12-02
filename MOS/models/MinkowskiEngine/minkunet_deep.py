# Copyright (c) Chris Choy (chrischoy@ai.stanford.edu).
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
# of the Software, and to permit persons to whom the Software is furnished to do
# so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Please cite "4D Spatio-Temporal ConvNets: Minkowski Convolutional Neural
# Networks", CVPR'19 (https://arxiv.org/abs/1904.08755) if you use any part
# of the code.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD

import MinkowskiEngine as ME
from MinkowskiEngine.modules.resnet_block import BasicBlock, Bottleneck

from models.MinkowskiEngine.resnet import ResNetBase
import numpy as np

from typing import List
from torchtyping import TensorType
from models.transformer.transformers import TransformerCrossEncoderLayer, TransformerCrossEncoder
from models.transformer.position_embedding import PositionEmbeddingLearned

class ECALayer(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((np.log2(channels) + b) / gamma))
        k_size = t if t % 2 else t + 1
        self.avg_pool = ME.MinkowskiGlobalPooling()
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size,
                              padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.broadcast_mul = ME.MinkowskiBroadcastMultiplication()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y_sparse = self.avg_pool(x)

        # Apply 1D convolution along the channel dimension
        y = self.conv(y_sparse.F.unsqueeze(-1).transpose(-1, -2)
                      ).transpose(-1, -2).squeeze(-1)
        # y is (batch_size, channels) tensor

        # Multi-scale information fusion
        y = self.sigmoid(y)
        # y is (batch_size, channels) tensor

        y_sparse = ME.SparseTensor(y, coordinate_map_key=y_sparse.coordinate_map_key,
                                   coordinate_manager=y_sparse.coordinate_manager)
        # y must be features reduced to the origin
        return self.broadcast_mul(x, y_sparse)


class SelectiveInceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dimension):
        super().__init__()
        # receptive field 1x1
        if in_channels != out_channels:
            self.conv1x1 = nn.Sequential(
                ME.MinkowskiConvolution(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=1,
                    dimension=dimension),
                ME.MinkowskiBatchNorm(
                    out_channels)
            )
        else:
            self.conv1x1 = lambda x: x

        # receptive field 3x3
        self.conv3x3 = nn.Sequential(
            ME.MinkowskiConvolution(
                in_channels, out_channels, kernel_size=1, stride=1, dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels),
            ME.MinkowskiReLU(inplace=True),
            ME.MinkowskiConvolution(
                out_channels, out_channels, kernel_size=3, stride=1, dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels)
        )

        # receptive field 5x5
        self.conv5x5 = nn.Sequential(
            ME.MinkowskiConvolution(
                in_channels, out_channels, kernel_size=3, stride=1, dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels),
            ME.MinkowskiReLU(inplace=True),
            ME.MinkowskiConvolution(
                out_channels, out_channels, kernel_size=3, stride=1, dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels)
        )


        self.convs = [self.conv1x1, self.conv3x3, self.conv5x5]

        self.trans_layers = nn.ModuleList()

        for i in range(len(self.convs)):
            self.trans_layers.append(
                nn.Sequential(
                    ME.MinkowskiConvolution(
                        out_channels, out_channels, kernel_size=1, stride=1, dimension=dimension),
                    ME.MinkowskiBatchNorm(out_channels),
                    ME.MinkowskiReLU(inplace=True),
                    ME.MinkowskiConvolution(
                        out_channels, out_channels, kernel_size=1, stride=1, dimension=dimension),
                    ME.MinkowskiBatchNorm(out_channels)
                )
            )
        self.trans_layer2 = nn.Sequential(
            ME.MinkowskiConvolution(
                out_channels, len(self.convs)*out_channels, kernel_size=1, stride=1, dimension=dimension),
            ME.MinkowskiBatchNorm(len(self.convs)*out_channels),
        )

        self.eca1x1 = ECALayer(out_channels)
        self.eca3x3 = ECALayer(out_channels)
        self.eca5x5 = ECALayer(out_channels)


    def wrap(self, x, F):
        return ME.SparseTensor(
            F,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager,
        )

    def forward(self, x):
        x0 = self.conv1x1(x)
        x1 = self.conv3x3(x)
        x2 = self.conv5x5(x)


        x0 = self.eca1x1(x0)
        x1 = self.eca3x3(x1)
        x2 = self.eca5x5(x2)


        w0 = self.trans_layers[0](x0)
        w1 = self.trans_layers[1](x1)
        w2 = self.trans_layers[2](x2)

        w = w0+w1+w2
        w = self.trans_layer2(w)

        f = w.F.reshape(w.F.shape[0], 3, -1)
        f = F.softmax(f, dim=1).permute(1, 0, 2)
        w0, w1, w2 = self.wrap(w, f[0]), self.wrap(w, f[1]), self.wrap(w, f[2])
        x = w0*x0+w1*x1+w2*x2

        return x



class MinkUNetBase(ResNetBase):
    BLOCK = None
    PLANES = None
    DILATIONS = (1, 1, 1, 1, 1, 1, 1, 1)
    LAYERS = (2, 2, 2, 2, 2, 2, 2, 2)
    PLANES = (32, 64, 128, 256, 256, 128, 96, 96)
    INIT_DIM = 32
    OUT_TENSOR_STRIDE = 1

    def m_space_n_time(self, m, n):
        return [m, m, m, n]


    # To use the model, must call initialize_coords before forward pass.
    # Once data is processed, call clear to reset the model before calling
    # initialize_coords
    def __init__(self, in_channels, out_channels, D=3, hparams=None):
        ResNetBase.__init__(self, in_channels, out_channels, D)

        self.voxel_size = hparams["DATA"]['VOXEL_SIZE']
        self.dt_prediction = hparams["MODEL"]["DELTA_T_PREDICTION"]
        x_ds = self.voxel_size[0]
        y_ds = self.voxel_size[1]
        z_ds = self.voxel_size[2]
        self.quantization_mos = torch.Tensor([x_ds, y_ds, z_ds, self.dt_prediction])

        self.hparams = hparams['MODEL']
        self.with_cross_att = True if 'CROSS_ATTENTION' in self.hparams else False
        if self.with_cross_att:
            cross_att_key = 'CROSS_ATTENTION' if 'CROSS_ATTENTION' in self.hparams else None

        if self.with_cross_att:
            d_embed = self.INIT_DIM # cross attention after first layer of conv
            self.transformer_encoder_has_pos_emb = self.hparams[cross_att_key]['transformer_encoder_has_pos_emb']
            self.pos_embed = PositionEmbeddingLearned(3, d_embed)

            encoder_layer = TransformerCrossEncoderLayer(
                d_model=d_embed,
                nhead=self.hparams[cross_att_key]['num_heads'],
                dim_feedforward=self.hparams[cross_att_key]['d_feedforward'],
                dropout=self.hparams[cross_att_key]['dropout'],
                activation=self.hparams[cross_att_key]['transformer_act'],
                normalize_before=self.hparams[cross_att_key]['pre_norm'],
                sa_val_has_pos_emb=self.hparams[cross_att_key]['sa_val_has_pos_emb'],
                ca_val_has_pos_emb=self.hparams[cross_att_key]['ca_val_has_pos_emb'],
                attention_type=self.hparams[cross_att_key]['attention_type'],
            )
            self.transformer_encoder = TransformerCrossEncoder(
                cross_encoder_layer=encoder_layer,
                num_layers=self.hparams[cross_att_key]['num_encoder_layers'],
                norm=nn.LayerNorm(d_embed) if self.hparams[cross_att_key]['pre_norm'] else None,
                return_intermediate=False)

    def network_initialization(self, in_channels, out_channels, D):
        # Output of the first conv concated to conv6
        self.inplanes = self.INIT_DIM
        self.mk1 = 5
        self.mk2 = 2
        self.mk3 = 2
        self.ms = 2
        self.conv0p1s1 = ME.MinkowskiConvolution(
            in_channels,
            self.inplanes,
            kernel_size=self.m_space_n_time(self.mk1, 1),
            dimension=D,
        )
        self.bn0 = ME.MinkowskiBatchNorm(self.inplanes)


        self.conv1p1s2 = ME.MinkowskiConvolution(
            self.inplanes,
            self.inplanes,
            kernel_size=self.m_space_n_time(self.mk2, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bn1 = ME.MinkowskiBatchNorm(self.inplanes)
        self.block1 = self._make_layer(self.BLOCK, self.PLANES[0], self.LAYERS[0])


        self.conv2p2s2 = ME.MinkowskiConvolution(
            self.inplanes,
            self.inplanes,
            kernel_size=self.m_space_n_time(self.mk2, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bn2 = ME.MinkowskiBatchNorm(self.inplanes)
        self.block2 = self._make_layer(self.BLOCK, self.PLANES[1], self.LAYERS[1])


        self.conv3p4s2 = ME.MinkowskiConvolution(
            self.inplanes,
            self.inplanes,
            kernel_size=self.m_space_n_time(self.mk2, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bn3 = ME.MinkowskiBatchNorm(self.inplanes)
        self.block3 = self._make_layer(self.BLOCK, self.PLANES[2], self.LAYERS[2])


        self.conv4p8s2 = ME.MinkowskiConvolution(
            self.inplanes,
            self.inplanes,
            kernel_size=self.m_space_n_time(self.mk3, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bn4 = ME.MinkowskiBatchNorm(self.inplanes)
        self.block4 = self._make_layer(self.BLOCK, self.PLANES[3], self.LAYERS[3])

        self.convtr4p16s2 = ME.MinkowskiConvolutionTranspose(
            self.inplanes,
            self.PLANES[4],
            kernel_size=self.m_space_n_time(self.mk3, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bntr4 = ME.MinkowskiBatchNorm(self.PLANES[4])

        self.inplanes = self.PLANES[4] + self.PLANES[2] * self.BLOCK.expansion
        self.block5 = self._make_layer(self.BLOCK, self.PLANES[4], self.LAYERS[4])
        self.convtr5p8s2 = ME.MinkowskiConvolutionTranspose(
            self.inplanes,
            self.PLANES[5],
            kernel_size=self.m_space_n_time(self.mk2, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bntr5 = ME.MinkowskiBatchNorm(self.PLANES[5])

        self.inplanes = self.PLANES[5] + self.PLANES[1] * self.BLOCK.expansion
        self.block6 = self._make_layer(self.BLOCK, self.PLANES[5], self.LAYERS[5])
        self.convtr6p4s2 = ME.MinkowskiConvolutionTranspose(
            self.inplanes,
            self.PLANES[6],
            kernel_size=self.m_space_n_time(self.mk2, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bntr6 = ME.MinkowskiBatchNorm(self.PLANES[6])

        self.inplanes = self.PLANES[6] + self.PLANES[0] * self.BLOCK.expansion
        self.block7 = self._make_layer(self.BLOCK, self.PLANES[6], self.LAYERS[6])
        self.convtr7p2s2 = ME.MinkowskiConvolutionTranspose(
            self.inplanes,
            self.PLANES[7],
            kernel_size=self.m_space_n_time(self.mk2, 1),
            stride=self.m_space_n_time(self.ms, 1),
            dimension=D,
        )
        self.bntr7 = ME.MinkowskiBatchNorm(self.PLANES[7])


        self.inplanes = self.PLANES[7] + self.INIT_DIM
        self.block8 = self._make_layer(self.BLOCK, self.PLANES[7], self.LAYERS[7])


        self.final_mos = ME.MinkowskiConvolution(
            self.PLANES[7] * self.BLOCK.expansion,
            out_channels,
            kernel_size=1,
            bias=True,
            dimension=D,
        )

        self.relu = ME.MinkowskiReLU(inplace=True)


    def batch_feat_size(self, x) -> List[int]:
        _, batch_feat_size = torch.unique(x[:, 0], return_counts=True)
        return batch_feat_size.tolist()

    def time_feat_size(self, x) -> List[int]:
        _, time_feat_size = torch.unique(x[:, -1], return_counts=True)
        return time_feat_size.tolist()

    def batch_tolist(self, x: TensorType, seq: List[int]) -> List[TensorType]:
        x = list(torch.split(x, seq))
        return x

    def sector_combine_cross_attention(self, x, y_c, y_f, time_file=None):
        x_batch_feat_size = self.time_feat_size(x.C)
        y_batch_feat_size = self.batch_feat_size(y_c)

        x_pe = self.batch_tolist(self.pos_embed(
            torch.mul(x.C[:, 1:5], self.quantization_mos.type_as(x.C[0]))[:, 0:3].to(torch.float)
        ), x_batch_feat_size)
        y_pe = self.batch_tolist(self.pos_embed(y_c[:, 1:4].to(torch.float)), y_batch_feat_size)

        x_feats_un = self.batch_tolist(x.F, x_batch_feat_size)
        y_feats_un = self.batch_tolist(y_f, y_batch_feat_size)

        cross_sector = 16

        x_feats_un_reshape = [x_feats_un[i].view(cross_sector, -1, 32) for i in range(len(x_feats_un))]
        y_feats_un_reshape = [y_feats_un[i].view(cross_sector, -1, 32) for i in range(len(y_feats_un))]

        x_feats_padded = torch.cat(x_feats_un_reshape, dim=0).permute(1, 0, 2)
        y_feats_padded = torch.cat(y_feats_un_reshape, dim=0).permute(1, 0, 2)

        x_pe_reshape = [x_pe[i].view(cross_sector, -1, 32) for i in range(len(x_pe))]
        y_pe_reshape = [y_pe[i].view(cross_sector, -1, 32) for i in range(len(y_pe))]

        x_pe_padded = torch.cat(x_pe_reshape, dim=0).permute(1, 0, 2)
        y_pe_padded = torch.cat(y_pe_reshape, dim=0).permute(1, 0, 2)

        x_feats_mask = torch.zeros(x_feats_padded.shape[1], x_feats_padded.shape[0], dtype=torch.bool).to(
            x_feats_padded.device)
        y_feats_mask = torch.zeros(y_feats_padded.shape[1], y_feats_padded.shape[0], dtype=torch.bool).to(
            y_feats_padded.device)

        # start_time = time.time()
        x_feats_cond, y_feats_cond, cross_attention_time_dict = self.transformer_encoder(
            x_feats_padded, y_feats_padded,
            src_key_padding_mask=x_feats_mask,
            tgt_key_padding_mask=y_feats_mask,
            src_pos=x_pe_padded if self.transformer_encoder_has_pos_emb else None,
            tgt_pos=y_pe_padded if self.transformer_encoder_has_pos_emb else None,
            time_file=time_file
        )
        # end_time = time.time()
        # print(f"运行时间1: {end_time-start_time}秒")

        x_feats_cond = torch.squeeze(x_feats_cond, dim=0).permute(1, 0, 2)
        y_feats_cond = torch.squeeze(y_feats_cond, dim=0).permute(1, 0, 2)

        x_feats = x_feats_cond.contiguous().view(-1, 32)
        y_feats = y_feats_cond.contiguous().view(-1, 32)

        # x_feats = x.F + x_feats

        x = ME.TensorField(features=x_feats, coordinates=x.C.type_as(x_feats))

        return x, y_feats, cross_attention_time_dict




    def forward(self, batch_dict):

        # pre-processing
        past_point_clouds = [batch_dict["past_point_clouds"]]
        quantization_mos = self.quantization_mos.type_as(past_point_clouds[0])

        # mosnet
        x_mos_c = [
            torch.div(point_cloud, quantization_mos) for point_cloud in past_point_clouds
        ]

        # default
        x_mos_f = [
            torch.ones(len(point_cloud), 1).type_as(point_cloud)
            for point_cloud in past_point_clouds
        ]

        coords, features = ME.utils.sparse_collate(x_mos_c, x_mos_f)
        tensor_field = ME.TensorField(features=features, coordinates=coords.type_as(features))
        x = tensor_field.sparse()

        x = self.conv0p1s1(x)
        x = self.bn0(x)
        x = self.relu(x)

        y_c = batch_dict["y_c"]
        y_feat = batch_dict["y_feat"]
        if self.with_cross_att:
            x_den = x.slice(tensor_field)
            x_den_att, y_f_att, cross_attention_time_dict = self.sector_combine_cross_attention(x_den, y_c, y_feat)
            x = x_den_att.sparse()

        # minkunet
        # out = self.conv0p1s1(x)
        # out = self.bn0(out)
        # out_p1 = self.relu(out)

        out = self.conv1p1s2(x)
        out = self.bn1(out)
        out = self.relu(out)
        out_b1p2 = self.block1(out)

        out = self.conv2p2s2(out_b1p2)
        out = self.bn2(out)
        out = self.relu(out)
        out_b2p4 = self.block2(out)

        out = self.conv3p4s2(out_b2p4)
        out = self.bn3(out)
        out = self.relu(out)
        out_b3p8 = self.block3(out)

        # tensor_stride=16
        out = self.conv4p8s2(out_b3p8)
        out = self.bn4(out)
        out = self.relu(out)
        out = self.block4(out)

        # tensor_stride=8
        out = self.convtr4p16s2(out)
        out = self.bntr4(out)
        out = self.relu(out)

        out = ME.cat(out, out_b3p8)
        out = self.block5(out)

        # tensor_stride=4
        out = self.convtr5p8s2(out)
        out = self.bntr5(out)
        out = self.relu(out)

        out = ME.cat(out, out_b2p4)
        out = self.block6(out)

        # tensor_stride=2
        out = self.convtr6p4s2(out)
        out = self.bntr6(out)
        out = self.relu(out)

        out = ME.cat(out, out_b1p2)
        out = self.block7(out)

        # tensor_stride=1
        out = self.convtr7p2s2(out)
        out = self.bntr7(out)
        out = self.relu(out)

        out = ME.cat(out, x)
        out = self.block8(out)

        out = self.final_mos(out)

        return out.slice(tensor_field).F


class MinkUNet14(MinkUNetBase):
    BLOCK = BasicBlock
    LAYERS = (1, 1, 1, 1, 1, 1, 1, 1)


class MinkUNet18(MinkUNetBase):
    BLOCK = BasicBlock
    LAYERS = (2, 2, 2, 2, 2, 2, 2, 2)


class MinkUNet34(MinkUNetBase):
    BLOCK = BasicBlock
    LAYERS = (2, 3, 4, 6, 2, 2, 2, 2)


class MinkUNet50(MinkUNetBase):
    BLOCK = Bottleneck
    LAYERS = (2, 3, 4, 6, 2, 2, 2, 2)


class MinkUNet101(MinkUNetBase):
    BLOCK = Bottleneck
    LAYERS = (2, 3, 4, 23, 2, 2, 2, 2)


class MinkUNet14A(MinkUNet14):
    PLANES = (32, 64, 128, 256, 128, 128, 96, 96)


class MinkUNet14B(MinkUNet14):
    PLANES = (32, 64, 128, 256, 128, 128, 128, 128)


class MinkUNet14C(MinkUNet14):
    PLANES = (32, 64, 128, 256, 192, 192, 128, 128)


class MinkUNet14D(MinkUNet14):
    PLANES = (32, 64, 128, 256, 384, 384, 384, 384)


class MinkUNet18A(MinkUNet18):
    PLANES = (32, 64, 128, 256, 128, 128, 96, 96)


class MinkUNet18B(MinkUNet18):
    PLANES = (32, 64, 128, 256, 128, 128, 128, 128)


class MinkUNet18D(MinkUNet18):
    PLANES = (32, 64, 128, 256, 384, 384, 384, 384)


class MinkUNet34A(MinkUNet34):
    PLANES = (32, 64, 128, 256, 256, 128, 64, 64)


class MinkUNet34B(MinkUNet34):
    PLANES = (32, 64, 128, 256, 256, 128, 64, 32)


class MinkUNet34C(MinkUNet34):
    PLANES = (32, 64, 128, 256, 256, 128, 96, 96)


if __name__ == "__main__":
    from tests.python.common import data_loader

    # loss and network
    criterion = nn.CrossEntropyLoss()
    net = MinkUNet14A(in_channels=3, out_channels=5, D=2)
    print(net)

    # a data loader must return a tuple of coords, features, and labels.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = net.to(device)
    optimizer = SGD(net.parameters(), lr=1e-2)

    for i in range(10):
        optimizer.zero_grad()

        # Get new data
        coords, feat, label = data_loader(is_classification=False)
        input = ME.SparseTensor(feat, coordinates=coords, device=device)
        label = label.to(device)

        # Forward
        output = net(input)

        # Loss
        loss = criterion(output.F, label)
        print("Iteration: ", i, ", Loss: ", loss.item())

        # Gradient
        loss.backward()
        optimizer.step()

    # Saving and loading a network
    torch.save(net.state_dict(), "test.pth")
    net.load_state_dict(torch.load("test.pth"))
