import torch.nn

from models.pplnet.pos_embeding import *
from models.pplnet.dgcnn import get_graph_feature_per_sector


class PointFPN(nn.Module):
    def __init__(self, combine_params=None):
        super(PointFPN, self).__init__()

        self.t_net = combine_params['pplnet']['t_net']
        self.sectors = combine_params['pplnet']['sectors']
        self.npoint = combine_params['pplnet']['npoint']
        self.k = combine_params['pplnet']['knn']
        self.d = combine_params['pplnet']['divide']
        self.p_num_reduce = combine_params['pplnet']['p_num_reduce']


        self.convs1 = torch.nn.Conv2d(32, 32, (2, 2), (2, 2))
        self.bns1 = nn.BatchNorm2d(32)
        self.convs2 = torch.nn.Conv2d(32, 64, (2, 2), (2, 2))
        self.bns2 = nn.BatchNorm2d(64)

        self.convt2 = torch.nn.ConvTranspose2d(64, 32, (2, 2), (2, 2))
        self.bnt2 = nn.BatchNorm2d(32)
        self.convt1 = torch.nn.ConvTranspose2d(32, 32, (2, 2), (2, 2))
        self.bnt1 = nn.BatchNorm2d(32)

        self.convc2 = torch.nn.Conv2d(64, 32, (1, 1))
        self.bnc2 = nn.BatchNorm2d(32)
        self.convc1 = torch.nn.Conv2d(64, 32, (1, 1))
        self.bnc1 = nn.BatchNorm2d(32)


        self.conv_up = torch.nn.Conv2d(32, 128, (1, 1))
        self.bn_up = nn.BatchNorm2d(128)

        self.conv_final = torch.nn.Conv2d(256, 256, (1, 1))
        self.bn_final = nn.BatchNorm2d(256)


    def forward(self, x, x_feat):
        batch_size = x.shape[0]

        x = x.view(batch_size, -1, self.sectors, self.npoint)

        # FPN point wise feature
        xs1 = F.relu(self.bns1(self.convs1(x)))
        xs2 = F.relu(self.bns2(self.convs2(xs1)))

        xt2 = F.relu(self.bnt2(self.convt2(xs2)))

        xt2 = self.convc2(torch.cat((xs1, xt2), dim=1))
        xt2 = F.relu(self.bnc2(xt2))

        xt1 = F.relu(self.bnt1(self.convt1(xt2)))

        xt1 = self.convc1(torch.cat((xt1, x), dim=1))
        xt1 = F.relu(self.bnc1(xt1))

        out = F.relu(self.bn_up(self.conv_up(xt1))).view(batch_size, -1, self.sectors * self.npoint, 1)
        out = self.bn_final(self.conv_final(torch.cat((out, x_feat), dim=1)))
        out = out.squeeze(-1).transpose(2, 1).contiguous().view(-1, 256)

        return out