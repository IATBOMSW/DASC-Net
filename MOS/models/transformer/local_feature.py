#
# from models.transformer.pos_embeding import *
# from models.transformer.dgcnn import get_graph_feature_per_sector, knn
#
#
# class LocalFeature(nn.Module):
#     def __init__(self, sectors=256, npoint=16, k=5, d=4, num_points=4096):
#         super(LocalFeature, self).__init__()
#
#         self.sectors = sectors
#         self.npoint = npoint
#         self.k = k
#         self.d = d
#         self.num_points = num_points
#
#         assert self.num_points == self.sectors*self.npoint, 'num_points must be equal sectors*npoint'
#
#         self.pos_ecoding_l = PositionalEncodingLocal(d_features_in=16, d_features_out=64,
#                                                      sectors=self.sectors // self.d, npoint=self.npoint * self.d)
#
#         self.conv0 = torch.nn.Conv2d(32, 64, (1, 1))
#         self.bn0 = nn.BatchNorm2d(64)
#         self.conv0_add = torch.nn.Conv2d(64, 64, (1, 1))
#         self.bn0_add = nn.BatchNorm2d(64)
#
#         self.convDG1 = torch.nn.Conv2d(2*64, 64, (1, 1))
#         self.bnDG1 = nn.BatchNorm2d(64)
#         self.convDG2 = torch.nn.Conv2d(64, 64, (1, 1))
#         self.bnDG2 = nn.BatchNorm2d(64)
#         self.convSG1 = torch.nn.Conv2d(64, 64, (1, 1))
#         self.bnSG1 = nn.BatchNorm2d(64)
#         self.convSG2 = torch.nn.Conv2d(64, 64, (1, 1))
#         self.bnSG2 = nn.BatchNorm2d(64)
#
#         self.conv1 = torch.nn.Conv2d(128, 128, (1, 1))
#         self.bn1 = nn.BatchNorm2d(128)
#         self.conv2 = torch.nn.Conv2d(128, 64, (1, 1))
#         self.bn2 = nn.BatchNorm2d(64)
#
#
#     def forward(self, x):
#         batch_size = x.shape[0]
#
#         x = x.view(batch_size, -1, self.sectors//self.d, self.npoint*self.d)
#         x = F.relu(self.bn0(self.conv0(x)))
#         x = self.bn0_add(self.conv0_add(x))
#         x_0 = x.view(batch_size, -1, self.sectors*self.npoint, 1)
#
#         # graph convolution (dgcnn)
#         x = x.permute(0, 2, 1, 3).contiguous().view(batch_size * self.sectors//self.d, -1, self.npoint*self.d)
#         x = get_graph_feature_per_sector(x, k=self.k, cat=True)
#         x = x.contiguous().view(batch_size, self.sectors//self.d, -1, self.npoint*self.d, self.k)
#         x = x.permute(0, 2, 1, 3, 4).contiguous().view(batch_size, -1, self.sectors*self.npoint, self.k)
#
#         # feature space
#         x = F.relu(self.bnDG1(self.convDG1(x)))
#         x = F.relu(self.bnDG2(self.convDG2(x)))
#         x = x.max(dim=-1, keepdim=True)[0]
#
#         x = torch.cat((x, x_0), dim=1)
#         x = F.relu(self.bn1(self.conv1(x)))
#         x = self.bn2(self.conv2(x))
#
#         return x


from models.transformer.pos_embeding import *
from models.transformer.dgcnn import get_graph_feature_per_sector, knn
from scipy.spatial import KDTree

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

class LocalFeature(nn.Module):
    def __init__(self, sectors=256, npoint=16, k=5, d=4, num_points=4096, mos_feat=8, seg_feat=16):
        super(LocalFeature, self).__init__()

        self.sectors = sectors
        self.npoint = npoint
        self.k = k
        self.d = d
        self.num_points = num_points
        self.mos_feat = mos_feat
        self.seg_feat = seg_feat

        assert self.num_points == self.sectors*self.npoint, 'num_points must be equal sectors*npoint'

        # self.stn = STN3d(num_points=num_points, k=3, use_bn=False)
        self.pos_ecoding_l = PositionalEncodingLocal(d_features_in=16, d_features_out=64,
                                                     sectors=self.sectors // self.d, npoint=self.npoint * self.d)

        # self.conv0 = torch.nn.Conv2d(48, 64, (1, 1))
        # self.conv1 = torch.nn.Conv2d(64, 64, (1, 1))
        # self.bn0 = nn.BatchNorm2d(64)
        # self.bn1 = nn.BatchNorm2d(64)

        self.conv1_lpd = torch.nn.Conv1d(3, 64, kernel_size=1)
        self.bn1_lpd = nn.BatchNorm1d(64)
        self.conv2_lpd = torch.nn.Conv1d(64, 64, kernel_size=1)
        self.bn2_lpd = nn.BatchNorm1d(64)

        self.convDG1 = torch.nn.Conv2d(64, 64, (1, 1))
        self.bnDG1 = nn.BatchNorm2d(64)
        self.convDG2 = torch.nn.Conv2d(64, 32, (1, 1))
        self.bnDG2 = nn.BatchNorm2d(32)

        self.conv_mos = torch.nn.Conv1d(32, self.mos_feat, 1)
        self.bn_mos = nn.BatchNorm1d(self.mos_feat)

        # self.conv2 = torch.nn.Conv2d(3, 64, (1, 1))
        # self.bn2 = nn.BatchNorm2d(64)
        # self.conv3 = torch.nn.Conv2d(64, 64, (1, 1))
        # self.bn3 = nn.BatchNorm2d(64)

        # self.conv_mos = torch.nn.Conv2d(32, self.mos_feat, (1, 1))
        # self.bn_mos = nn.BatchNorm2d(self.mos_feat)
        # self.conv_seg = torch.nn.Conv2d(64, self.seg_feat, (1, 1))
        # self.bn_seg = nn.BatchNorm2d(self.seg_feat)

    def forward(self, x):
        # batch_size = x.shape[0]

        x = torch.squeeze(x, dim=1).view(-1, self.npoint*self.d, 3).transpose(2, 1)  # [B,num_dims,num]
        # batch_size, num_dims, num_points = x.shape
        xInit3d = x

        x = F.relu(self.bn1_lpd(self.conv1_lpd(x)))
        x = F.relu(self.bn2_lpd(self.conv2_lpd(x)))

        idx = knn(xInit3d, k=self.k)
        x = get_graph_feature_per_sector(x, idx=idx, k=self.k, cat=False)  # [b,64,num,k]
        x = self.convDG1(x)  # [b,64,num,k]
        x = self.convDG2(x)  # [b,64,num,k]
        x = x.max(dim=-1, keepdim=True)[0].squeeze(-1)  # [b,64,num]

        x_mos = self.bn_mos(self.conv_mos(x))
        x_mos = x_mos.transpose(2, 1).contiguous().view(-1, self.mos_feat)

        return x_mos

        # re_organize
        # x = x.view(batch_size, self.sectors // self.d, self.npoint * self.d, 3)
        # x_r = torch.norm(x[:, :, :, 0:2], p=2, dim=-1).unsqueeze(-1)
        # x_z = x[:, :, :, 2:]
        # x_p = torch.cat((x_r, x_z), dim=-1)

        # local point feature
        # x_p = x_p.permute(0, 3, 1, 2)
        # x_p = x_p.view(batch_size, -1, self.sectors//self.d, self.npoint*self.d)
        # x_p = self.pos_ecoding_l(x_p)
        # x_p = x_p.view(batch_size, -1, self.sectors, self.npoint)
        # x_p = F.relu(self.bn0(self.conv0(x_p)))
        # x_p = F.relu(self.bn1(self.conv1(x_p)))
        #
        # # find feature knn
        # x_p = x_p.permute(0, 2, 1, 3).contiguous().view(batch_size * self.sectors//self.d, -1, self.npoint*self.d)
        # x_p = get_graph_feature_per_sector(x_p, k=self.k, cat=False)
        # x_p = x_p.contiguous().view(batch_size, self.sectors//self.d, -1, self.npoint*self.d, self.k)
        # x = x_p.permute(0, 2, 1, 3, 4).contiguous().view(batch_size, -1, self.sectors*self.npoint, self.k)

        # # base coords
        # x = x.permute(0, 3, 1, 2)
        # x = F.relu(self.bn2(self.conv2(x)))
        # x = x.view(batch_size, -1, self.sectors * self.npoint, 1).repeat(1, 1, 1, self.k)
        #
        # # feature cat
        # x = torch.cat((x, x_p), dim=1)

        # # dgcnn
        # x = F.relu(self.bnDG1(self.convDG1(x)))
        # x = F.relu(self.bnDG2(self.convDG2(x)))
        # x = x.max(dim=-1, keepdim=True)[0]

        # # one brach for mosnet, one brach for segnet
        # x_mos = self.bn_mos(self.conv_mos(x))
        # # x_seg = self.bn_seg(self.conv_seg(x))
        # x_mos = x_mos.squeeze(-1).transpose(2, 1).contiguous().view(-1, self.mos_feat)
        # # x_seg = x_seg.squeeze(-1).transpose(2, 1).contiguous().view(-1, self.seg_feat)

        # return x_mos