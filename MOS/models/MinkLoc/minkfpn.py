# Author: Jacek Komorowski
# Warsaw University of Technology

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import MinkowskiEngine as ME
from MinkowskiEngine.modules.resnet_block import BasicBlock
from models.MinkLoc.resnet import ResNetBase
import numpy as np

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super(GeM, self).__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps
        self.f = ME.MinkowskiGlobalAvgPooling()

    def forward(self, x: ME.SparseTensor):
        # This implicitly applies ReLU on x (clamps negative values)
        temp = ME.SparseTensor(x.F.clamp(min=self.eps).pow(self.p), coordinates=x.C)
        temp = self.f(temp)             # Apply ME.MinkowskiGlobalAvgPooling
        return temp.F.pow(1./self.p)    # Return (batch_size, n_features) tensor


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

    def m_space_n_time(self, m, n):
        return [m, m, m, n]

    def __init__(self, in_channels, out_channels, dimension):
        super().__init__()
        # receptive field 1x1
        if in_channels != out_channels:
            self.conv1x1 = nn.Sequential(
                ME.MinkowskiConvolution(
                    in_channels,
                    out_channels,
                    kernel_size=self.m_space_n_time(1, 1),
                    stride=self.m_space_n_time(1, 1),
                    dimension=dimension),
                ME.MinkowskiBatchNorm(
                    out_channels)
            )
        else:
            self.conv1x1 = lambda x: x

        # receptive field 3x3
        self.conv3x3 = nn.Sequential(
            ME.MinkowskiConvolution(
                in_channels, out_channels,
                kernel_size=self.m_space_n_time(1, 1),
                stride=self.m_space_n_time(1, 1),
                dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels),
            ME.MinkowskiReLU(inplace=True),
            ME.MinkowskiConvolution(
                out_channels, out_channels,
                kernel_size=self.m_space_n_time(3, 1),
                stride=self.m_space_n_time(1, 1),
                dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels)
        )

        # receptive field 5x5
        self.conv5x5 = nn.Sequential(
            ME.MinkowskiConvolution(
                in_channels, out_channels,
                kernel_size=self.m_space_n_time(3, 1),
                stride=self.m_space_n_time(1, 1),
                dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels),
            ME.MinkowskiReLU(inplace=True),
            ME.MinkowskiConvolution(
                out_channels, out_channels,
                kernel_size=self.m_space_n_time(3, 1),
                stride=self.m_space_n_time(1, 1),
                dimension=dimension),
            ME.MinkowskiBatchNorm(out_channels)
        )


        self.convs = [self.conv1x1, self.conv3x3, self.conv5x5]

        self.trans_layers = nn.ModuleList()

        for i in range(len(self.convs)):
            self.trans_layers.append(
                nn.Sequential(
                    ME.MinkowskiConvolution(
                        out_channels, out_channels,
                        kernel_size=self.m_space_n_time(1, 1),
                        stride=self.m_space_n_time(1, 1),
                        dimension=dimension),
                    ME.MinkowskiBatchNorm(out_channels),
                    ME.MinkowskiReLU(inplace=True),
                    # ME.MinkowskiConvolution(
                    #     out_channels, out_channels,
                    #     kernel_size=self.m_space_n_time(1, 1),
                    #     stride=self.m_space_n_time(1, 1),
                    #     dimension=dimension),
                    # ME.MinkowskiBatchNorm(out_channels)
                )
            )
        self.trans_layer2 = nn.Sequential(
            ME.MinkowskiConvolution(
                out_channels, len(self.convs)*out_channels,
                kernel_size=self.m_space_n_time(1, 1),
                stride=self.m_space_n_time(1, 1),
                dimension=dimension),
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

class MinkFPN(ResNetBase):
    # Feature Pyramid Network (FPN) architecture implementation using Minkowski ResNet building blocks
    def __init__(self, in_channels, out_channels, num_classes, num_top_down=1, conv0_kernel_size=5, block=BasicBlock,
                 layers=(1, 1, 1), planes=(32, 64, 64), D=4):
        assert len(layers) == len(planes)
        assert 1 <= len(layers)
        assert 0 <= num_top_down <= len(layers)

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_bottom_up = len(layers)
        self.num_top_down = num_top_down
        self.conv0_kernel_size = conv0_kernel_size
        self.block = block
        self.layers = layers
        self.planes = planes
        self.lateral_dim = out_channels
        self.init_dim = planes[0]

        ResNetBase.__init__(self, in_channels, out_channels, D)

    def m_space_n_time(self, m, n):
        return [m, m, m, n]

    def network_initialization(self, in_channels, out_channels, D):
        assert len(self.layers) == len(self.planes)
        assert len(self.planes) == self.num_bottom_up

        self.convs = nn.ModuleList()    # Bottom-up convolutional blocks with stride=2
        self.bn = nn.ModuleList()       # Bottom-up BatchNorms
        self.blocks = nn.ModuleList()   # Bottom-up blocks
        self.tconvs = nn.ModuleList()   # Top-down tranposed convolutions
        self.tbn = nn.ModuleList()      # Top-down BatchNorms
        self.conv1x1 = nn.ModuleList()  # 1x1 convolutions in lateral connections

        # The first convolution is special case, with kernel size = 5
        self.inplanes = self.planes[0]
        self.conv0 = ME.MinkowskiConvolution(in_channels, self.inplanes,
                                             kernel_size=self.m_space_n_time(self.conv0_kernel_size, 1),
                                             dimension=D)
        self.bn0 = ME.MinkowskiBatchNorm(self.inplanes)

        for plane, layer in zip(self.planes, self.layers):
            self.convs.append(ME.MinkowskiConvolution(self.inplanes, self.inplanes,
                                                      kernel_size=self.m_space_n_time(2, 1),
                                                      stride=self.m_space_n_time(2, 1),
                                                      dimension=D))
            self.bn.append(ME.MinkowskiBatchNorm(self.inplanes))
            self.blocks.append(self._make_layer(self.block, plane, layer))

        # Lateral connections
        for i in range(self.num_top_down):
            self.conv1x1.append(ME.MinkowskiConvolution(self.planes[-1 - i], self.lateral_dim,
                                                        kernel_size=self.m_space_n_time(1, 1),
                                                        stride=self.m_space_n_time(1, 1),
                                                        dimension=D))
            self.tconvs.append(ME.MinkowskiConvolutionTranspose(self.lateral_dim, self.lateral_dim,
                                                                kernel_size=self.m_space_n_time(2, 1),
                                                                stride=self.m_space_n_time(2, 1),
                                                                dimension=D))
            self.tbn.append(ME.MinkowskiBatchNorm(self.lateral_dim))
        # There's one more lateral connection than top-down TConv blocks
        if self.num_top_down < self.num_bottom_up:
            # Lateral connection from Conv block 1 or above
            self.conv1x1.append(ME.MinkowskiConvolution(self.planes[-1 - self.num_top_down],
                                                        self.lateral_dim,
                                                        kernel_size=self.m_space_n_time(1, 1),
                                                        stride=self.m_space_n_time(1, 1),
                                                        dimension=D))
        else:
            # Lateral connection from Con0 block
            self.conv1x1.append(ME.MinkowskiConvolution(self.planes[0], self.lateral_dim,
                                                        kernel_size=self.m_space_n_time(1, 1),
                                                        stride=self.m_space_n_time(1, 1),
                                                        dimension=D))

        self.relu = ME.MinkowskiReLU(inplace=True)

        self.pooling = GeM()


class MinkFPNDense(MinkFPN):
    def __init__(self, in_channels, out_channels, num_classes, num_classes2, num_top_down=1, conv0_kernel_size=5, block=BasicBlock,
                 layers=(1, 1, 1), planes=(32, 64, 64), planes2=(32, 32), D=4):
        super().__init__(in_channels, out_channels, num_classes, num_top_down, conv0_kernel_size, block,
                 layers, planes, D=4)

        self.tconv1 = ME.MinkowskiConvolutionTranspose(out_channels, planes2[0],
                                                       kernel_size=self.m_space_n_time(2, 1),
                                                       stride=self.m_space_n_time(2, 1),
                                                       dimension=D)
        self.tbn1 = ME.MinkowskiBatchNorm(planes2[0])
        self.tconv2 = ME.MinkowskiConvolutionTranspose(planes2[0], planes2[1],
                                                       kernel_size=self.m_space_n_time(2, 1),
                                                       stride=self.m_space_n_time(2, 1),
                                                       dimension=D)
        self.tbn2 = ME.MinkowskiBatchNorm(planes2[1])
        self.inplanes = planes2[1]
        self.block2 = self._make_layer(self.block, planes2[1], 1)

        # self.select = SelectiveInceptionBlock(
        #     in_channels=planes2[0],
        #     out_channels=planes2[0],
        #     dimension=D)

        self.final_seg = ME.MinkowskiConvolution(
            planes2[0],
            num_classes2,
            kernel_size=1,
            bias=True,
            dimension=D,
        )

        self.final_mos = ME.MinkowskiConvolution(
            planes2[1],
            num_classes,
            kernel_size=1,
            bias=True,
            dimension=D,
        )


    def forward(self, x):

        # *** BOTTOM-UP PASS ***
        # First bottom-up convolution is special (with bigger stride)
        feature_maps = []
        feature_maps2 = []
        x = self.conv0(x)
        x = self.bn0(x)
        x = self.relu(x)
        feature_maps2.append(x)
        if self.num_top_down == self.num_bottom_up:
            feature_maps.append(x)

        # BOTTOM-UP PASS
        for ndx, (conv, bn, block) in enumerate(zip(self.convs, self.bn, self.blocks)):
            x = conv(x)     # Decreases spatial resolution (conv stride=2)
            x = bn(x)
            x = self.relu(x)
            x = block(x)
            if self.num_bottom_up - 1 - self.num_top_down <= ndx < len(self.convs) - 1:
                feature_maps.append(x)
            if ndx == 0:
                feature_maps2.append(x)

        assert len(feature_maps) == self.num_top_down

        x = self.conv1x1[0](x)

        # TOP-DOWN PASS
        for ndx, (tconv, tbn) in enumerate(zip(self.tconvs, self.tbn)):
            x = tconv(x)        # Upsample using transposed convolution
            x = tbn(x)
            x = self.relu(x)
            x = x + self.conv1x1[ndx+1](feature_maps[-ndx - 1])

        x = self.tconv1(x)
        x = self.tbn1(x)
        x = self.relu(x)
        x = x + feature_maps2[-1]

        x = self.tconv2(x)
        x = self.tbn2(x)
        x = self.relu(x)
        x_seg = self.final_seg(x)

        x = x + feature_maps2[-2]
        x = self.block2(x)
        x = self.final_mos(x)

        return x, x_seg



