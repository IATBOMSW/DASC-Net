import torch.nn

from models.pplnet.pos_embeding import *
from models.pplnet.dgcnn import get_graph_feature_per_sector

import matplotlib.pyplot as plt

from models.pplnet.pointmlp import PreExtraction, PosExtraction

def visual_pc(x):
    for j in range(x.shape[0]):
        # 三维点可视化
        pc_tT = x[j][:, 0:3].numpy()
        x_rawT = pc_tT[:, 0]
        y_rawT = pc_tT[:, 1]
        z_rawT = pc_tT[:, 2]

        fig = plt.figure()
        ax_raw = fig.add_subplot(111, projection='3d')

        color_raw = np.arange(pc_tT.shape[0])

        ax_raw.scatter(x_rawT, y_rawT, z_rawT, c=color_raw, cmap='viridis', s=1)

        ax_raw.set_xlim(-100, 100)
        ax_raw.set_ylim(-100, 100)
        ax_raw.set_zlim(-100, 100)

        ax_raw.set_title('Raw Visualization')

        plt.tight_layout()
        plt.show()


class STN3d(nn.Module):
    def __init__(self, num_points=2500, k=3, use_bn=True):
        super(STN3d, self).__init__()
        self.k = k
        self.kernel_size = 3 if k == 3 else 1
        self.channels = 1 if k == 3 else k
        self.num_points = num_points
        self.use_bn = use_bn
        self.conv1 = torch.nn.Conv2d(self.channels, 64, (1, self.kernel_size))
        self.conv2 = torch.nn.Conv2d(64, 128, (1,1))
        self.conv3 = torch.nn.Conv2d(128, 1024, (1,1))
        self.mp1 = torch.nn.MaxPool2d((num_points, 1), 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k*k)
        self.fc3.weight.data.zero_()
        self.fc3.bias.data.zero_()
        self.relu = nn.ReLU()

        if use_bn:
            self.bn1 = nn.BatchNorm2d(64)
            self.bn2 = nn.BatchNorm2d(128)
            self.bn3 = nn.BatchNorm2d(1024)
            self.bn4 = nn.BatchNorm1d(512)
            self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batchsize = x.size()[0]
        if self.use_bn:
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.relu(self.bn3(self.conv3(x)))
        else:
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
        x = self.mp1(x)
        x = x.view(-1, 1024)

        if self.use_bn:
            x = F.relu(self.bn4(self.fc1(x)))
            x = F.relu(self.bn5(self.fc2(x)))
        else:
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.eye(self.k).astype(np.float32))).view(
            1, self.k*self.k).repeat(batchsize, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x

class PNT_GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6, kernel=(4096,1)):
        super(PNT_GeM,self).__init__()
        self.p = nn.Parameter(torch.ones(1)*p)
        self.eps = eps
        self.kernel = kernel

    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)

    def gem(self, x, p=3, eps=1e-6):
        return F.avg_pool2d(x.clamp(min=eps).pow(p), kernel_size=self.kernel).pow(1./p)

    def __repr__(self):
        return self.__class__.__name__ + '(' + 'p=' + '{:.4f}'.format(self.p.data.tolist()[0]) + ', ' + 'eps=' + str(self.eps) + ')'

class PPLoc3D(nn.Module):
    def __init__(self, combine_params=None, num_points=4096, output_dim=256):
        super(PPLoc3D, self).__init__()

        self.t_net = combine_params['pplnet']['t_net']
        self.sectors = combine_params['pplnet']['sectors']
        self.npoint = combine_params['pplnet']['npoint']
        self.k = combine_params['pplnet']['knn']
        self.d = combine_params['pplnet']['divide']
        self.p_num_reduce = combine_params['pplnet']['p_num_reduce']
        self.num_points = num_points
        self.output_dim = output_dim

        assert self.num_points == self.sectors*self.npoint, 'num_points must be equal sectors*npoint'


        self.conv0 = torch.nn.Conv2d(2, 64, (1, 1))
        self.bn0 = nn.BatchNorm2d(64)
        self.conv0_add = torch.nn.Conv2d(48, 64, (1, 1))
        self.bn0_add = nn.BatchNorm2d(64)



        if self.t_net:
            self.stn = STN3d(num_points=self.num_points, k=3, use_bn=False)
            # self.feature_trans = STN3d(num_points=num_points, k=64, use_bn=False)

            self.pos_ecoding_l = PositionEmbeddingCoordsSine(n_dim=2, d_model=64)

            self.convDG1 = torch.nn.Conv2d(2 * 64, 64, (1, 1))
            self.bnDG1 = nn.BatchNorm2d(64)

            self.convDG2 = torch.nn.Conv2d(64, 64, (1, 1))
            self.bnDG2 = nn.BatchNorm2d(64)

            self.conv2 = torch.nn.Conv2d(64, 256, (1, 1))
            self.bn2 = nn.BatchNorm2d(256)
            self.conv2_add = torch.nn.Conv2d(256, 32, (1, 1))
            self.bn2_add = nn.BatchNorm2d(32)
        else:
            self.npoint = int(self.npoint)

            self.pos_ecoding_l = PositionEmbeddingCoordsSine(n_dim=2, d_model=64)

            self.pos_ecoding_ml = PositionalEncodingLocal(d_features_in=16, d_features_out=64,
                                                         sectors=self.sectors // self.d, npoint=self.npoint * self.d)

            self.convDG1 = torch.nn.Conv2d(2 * 64, 2 * 64, (1, 1))
            self.bnDG1 = nn.BatchNorm2d(2 * 64)

            self.convDG2 = torch.nn.Conv2d(2 * 64, 2 * 64, (1, 1))
            self.bnDG2 = nn.BatchNorm2d(2 * 64)

            self.conv2 = torch.nn.Conv2d(128, 128, (1, 1), (1, 1))
            self.bn2 = nn.BatchNorm2d(128)

            self.avg_pooling = torch.nn.AvgPool2d((1, self.npoint), 1)
            self.max_pooling = torch.nn.MaxPool2d((1, self.npoint), 1)

            self.fpn1 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(1, 1), padding=(0, 0), bias=False)
            self.fpn2 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(1, 3), padding=(0, 1), bias=False)
            self.fpn3 = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(1, 5), padding=(0, 2), bias=False)


            self.conv3 = torch.nn.Conv2d(256, 256, (1, 1))
            self.bn3 = nn.BatchNorm2d(256)
            self.conv4 = torch.nn.Conv2d(256, 256, (1, 1))
            self.bn4 = nn.BatchNorm2d(256)

            self.conv_s1 = torch.nn.Conv2d(256, 64, (1, 1))
            self.bn_s1 = nn.BatchNorm2d(64)
            self.conv_s2 = torch.nn.Conv2d(64, 32, (1, 1))
            self.bn_s2 = nn.BatchNorm2d(32)
            # self.conv_s3 = torch.nn.Conv2d(256, 32, (1, 1))
            # self.bn_s3 = nn.BatchNorm2d(32)


            # self.convs1 = torch.nn.Conv2d(32, 32, (1, 2), (1, 2))
            # self.bns1 = nn.BatchNorm2d(32)
            # self.convs2 = torch.nn.Conv2d(32, 64, (1, 2), (1, 2))
            # self.bns2 = nn.BatchNorm2d(64)
            #
            # self.convt2 = torch.nn.ConvTranspose2d(64, 32, (1, 2), (1, 2))
            # self.bnt2 = nn.BatchNorm2d(32)
            # self.convt1 = torch.nn.ConvTranspose2d(32, 32, (1, 2), (1, 2))
            # self.bnt1 = nn.BatchNorm2d(32)


            self.conv_t1 = torch.nn.Conv2d(32, 64, (1, 1))
            self.bn_t1 = nn.BatchNorm2d(64)
            self.conv_t2 = torch.nn.Conv2d(64, 256, (1, 1))
            self.bn_t2 = nn.BatchNorm2d(256)

            self.pos_ecoding_g = PositionalEncodingGlobal(sectors=self.sectors)

            encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=1024, activation='relu')
            self.att2 = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)

            self.pntnet_pooling = PNT_GeM(kernel=(self.num_points, 1))


            self.pre_block_module = PreExtraction(channels=128, out_channels=128,
                                                  blocks=2, groups=1,
                                                    res_expansion=1.0, bias=True, activation="relu", use_xyz=False)

            self.pos_block_module = PosExtraction(channels=128, blocks=2, groups=1,
                                             res_expansion=1.0, bias=True, activation="relu")

            # pre_blocks = [1, 1]
            # pos_blocks = [1, 1]
            # self.stages = len(pre_blocks)
            # dim_expansion = [1, 2]
            # groups = 1
            # last_channel = 64
            # res_expansion = 1.0
            # activation = "relu"
            # bias = True
            # use_xyz = False
            # self.pre_blocks_list = nn.ModuleList()
            # self.pos_blocks_list = nn.ModuleList()
            # for i in range(self.stages):
            #     out_channel = last_channel * dim_expansion[i]
            #     pre_block_num = pre_blocks[i]
            #     pos_block_num = pos_blocks[i]
            #     # append pre_block_list
            #     pre_block_module = PreExtraction(last_channel, out_channel, pre_block_num, groups=groups,
            #                                      res_expansion=res_expansion,
            #                                      bias=bias, activation=activation, use_xyz=use_xyz)
            #     self.pre_blocks_list.append(pre_block_module)
            #     # append pos_block_list
            #     pos_block_module = PosExtraction(out_channel, pos_block_num, groups=1,
            #                                      res_expansion=res_expansion, bias=bias, activation=activation)
            #     self.pos_blocks_list.append(pos_block_module)
            #     last_channel = out_channel

    def forward(self, x):
        batch_size = x.shape[0]

        # visual_pc(x[0].squeeze(0).cpu())

        if self.t_net:
            # trans = self.stn(x)
            # x = torch.matmul(torch.squeeze(x), trans)
            x = x.view(batch_size, 1, -1, 3)

        if self.t_net:
            x = x.view(batch_size, self.sectors, self.npoint, 3)
            x_r = torch.norm(x[:, :, :, 0:2], p=2, dim=-1).unsqueeze(-1)
            x_z = x[:, :, :, 2:]
            x = torch.cat((x_r, x_z), dim=-1)
        else:
            x = x.view(batch_size, self.sectors, self.npoint, 3)
            plnt_x = x.contiguous().view(batch_size, -1, 3)
            # visual_pc(x.contiguous().view(batch_size, -1, 3).cpu())
            # re-organize
            x_r = torch.norm(x[:, :, :, 0:2], p=2, dim=-1).unsqueeze(-1)
            x_z = x[:, :, :, 2:]
            x = torch.cat((x_r, x_z), dim=-1)

        # local positional encoding
        x = x.permute(0, 3, 1, 2)
        x = x.view(batch_size, -1, self.sectors//self.d, self.npoint*self.d)
        x = self.pos_ecoding_ml(x)
        x = x.view(batch_size, -1, self.sectors, self.npoint)
        x = F.relu(self.bn0_add(self.conv0_add(x)))

        # local feature aggregation
        x_t = x.permute(0, 2, 1, 3).contiguous().view(batch_size * self.sectors//self.d, -1, self.npoint*self.d) # [b,d,g]

        x_t = get_graph_feature_per_sector(x_t, k=self.k, cat=True)  # [b,d,g,k]
        x_t = x_t.permute(0, 2, 3, 1)  # [b,g,k,d]
        x_t = self.pre_block_module(x_t)  # [b,d,g]
        x_t = self.pos_block_module(x_t)  # [b,d,g]

        x_t = x_t.contiguous().view(batch_size, self.sectors//self.d, -1, self.npoint*self.d)
        x = x_t.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.sectors, self.npoint)

        # x_t = x_t.contiguous().view(batch_size, self.sectors//self.d, -1, self.npoint*self.d, self.k)
        # x_t = x_t.permute(0, 2, 1, 3, 4).contiguous().view(batch_size, -1, self.sectors*self.npoint, self.k)
        # x_t = F.relu(self.bnDG1(self.convDG1(x_t)))
        # x_t = F.relu(self.bnDG2(self.convDG2(x_t)))
        # x_t = x_t.max(dim=-1, keepdim=True)[0]
        # x = x_t.contiguous().view(batch_size, -1, self.sectors, self.npoint)

        # if self.t_net:
        #     x_feat = x.view(batch_size, -1, self.sectors * self.npoint, 1)
        #     x_feat = self.bn2(self.conv2(x_feat))
        #     x = F.relu(self.bn2_add(self.conv2_add(x_feat)))
        #
        #     return x, x_feat.squeeze(-1).transpose(2, 1).contiguous().view(-1, 256)

        # # subregion pyramid pooling
        # x = F.relu(self.bn2(self.conv2(x)))

        x_avg = self.avg_pooling(x)
        x_avg = x_avg.permute(0, 3, 2, 1)
        x_fpn1 = self.fpn1(x_avg)
        x_fpn2 = self.fpn2(x_avg)
        x_fpn3 = self.fpn3(x_avg)
        x_feat = (x_fpn1 + x_fpn2 + x_fpn3).permute(0, 3, 2, 1)

        # x_feat = self.max_pooling(x)

        # global transformer
        x_feat = x_feat.permute(0, 1, 3, 2)
        x_feat = self.pos_ecoding_g(x_feat).squeeze(2).permute(2, 0, 1)
        x_feat = self.att2(x_feat)
        x_feat = x_feat.permute(1, 2, 0).unsqueeze(3).repeat(1, 1, 1, self.npoint)
        x_feat = torch.cat((x, x_feat), dim=1)
        # x_feat = F.relu(self.bn3(self.conv3(x_feat)))
        x_feat = F.relu(self.bn3(self.conv3(x_feat)))

        x = F.relu(self.bn_s1(self.conv_s1(x_feat)))
        x = F.relu(self.bn_s2(self.conv_s2(x)))
        # x = F.relu(self.bn_s3(self.conv_s3(x_feat)))
        # x = x_feat.view(batch_size, -1, self.sectors*self.npoint, 1)

        # # # # FPN point wise feature
        # x_up = F.relu(self.bn_t1(self.conv_t1(x)))
        # x_up = self.conv_t2(x_up)
        # x_feat = x_up

        x = x.view(batch_size, -1, self.sectors*self.npoint, 1)
        x_feat = x_feat.view(batch_size, -1, self.sectors * self.npoint, 1)

        return plnt_x, x, x_feat.squeeze(-1).transpose(2, 1).contiguous().view(-1, 256)