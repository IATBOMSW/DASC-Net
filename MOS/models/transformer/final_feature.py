import torch.nn

from models.transformer.pos_embeding import *
from models.transformer.dgcnn import get_graph_feature_per_sector, knn

class FinalFeature(nn.Module):
    def __init__(self, sectors=256, npoint=16, k=5, d=4):
        super(FinalFeature, self).__init__()

        self.sectors = sectors
        self.npoint = npoint
        self.k = k
        self.d = d

        self.conv0 = torch.nn.Conv2d(64, 64, (1, 1))
        self.conv1 = torch.nn.Conv2d(64, 64, (1, 1))
        self.bn0 = nn.BatchNorm2d(64)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv_cls = torch.nn.Conv2d(64, 4, (1, 1))
        self.bn_cls = nn.BatchNorm2d(4)
        self.conv_mos = torch.nn.Conv2d(64, 2, (1, 1))
        self.bn_mos = nn.BatchNorm2d(2)


    def forward(self, x):
        batch_size = x.shape[0]

        x = x.view(batch_size, -1, self.sectors*self.npoint, 1)
        x = F.relu(self.bn0(self.conv0(x)))
        x = F.relu(self.bn1(self.conv1(x)))
        x_cls = self.bn_cls(self.conv_cls(x))
        x_mos = self.bn_mos(self.conv_mos(x))

        x_cls = x_cls.squeeze(-1).transpose(2, 1).contiguous().view(-1, 4)
        x_mos = x_mos.squeeze(-1).transpose(2, 1).contiguous().view(-1, 2)

        return x_cls



# from models.transformer.pos_embeding import *
# from models.transformer.dgcnn import get_graph_feature_per_sector, knn
#
# class FinalFeature(nn.Module):
#     def __init__(self, sectors=256, npoint=16, k=5, d=4):
#         super(FinalFeature, self).__init__()
#
#         self.sectors = sectors
#         self.npoint = npoint
#         self.k = k
#         self.d = d
#
#         self.conv0 = torch.nn.Conv2d(64, 64, (1, 1))
#         self.conv1 = torch.nn.Conv2d(64, 64, (1, 1))
#         self.conv2 = torch.nn.Conv2d(64, 4, (1, 1))
#         self.bn0 = nn.BatchNorm2d(64)
#         self.bn1 = nn.BatchNorm2d(64)
#         self.bn2 = nn.BatchNorm2d(4)
#
#         self.conv_base = torch.nn.Conv2d(64, 32, (1, 1))
#         self.bn_base = nn.BatchNorm2d(32)
#         self.final_base = torch.nn.Conv2d(32, 1, (1, 1))
#
#         self.conv_car = torch.nn.Conv2d(64, 32, (1, 5), padding=(0, 2))
#         self.bn_car = nn.BatchNorm2d(32)
#         self.final_car = torch.nn.Conv2d(32, 1, (1, 1))
#
#         self.conv_person = torch.nn.Conv2d(64, 32, (1, 3), padding=(0, 1))
#         self.bn_person = nn.BatchNorm2d(32)
#         self.final_person = torch.nn.Conv2d(32, 1, (1, 1))
#
#         self.conv_cyclist = torch.nn.Conv2d(64, 32, (1, 3), padding=(0, 1))
#         self.bn_cyclist = nn.BatchNorm2d(32)
#         self.final_cyclist = torch.nn.Conv2d(32, 1, (1, 1))
#
#
#     def forward(self, x):
#         batch_size = x.shape[0]
#
#         x = x.view(batch_size, -1, self.sectors*self.npoint, 1)
#         x = F.relu(self.bn0(self.conv0(x)))
#         # x = F.relu(self.bn1(self.conv1(x)))
#         # x = self.bn2(self.conv2(x))
#
#         # multiple-head
#         x_base = F.relu(self.bn_base(self.conv_base(x)))
#         x_base = self.final_base(x_base)
#
#         x_car = F.relu(self.bn_car(self.conv_car(x)))
#         x_car = self.final_car(x_car)
#
#         x_person = F.relu(self.bn_person(self.conv_person(x)))
#         x_person = self.final_person(x_person)
#
#         x_cyclist = F.relu(self.bn_cyclist(self.conv_cyclist(x)))
#         x_cyclist = self.final_cyclist(x_cyclist)
#
#         x = torch.cat((x_base, x_car, x_person, x_cyclist), dim=1)
#         x = x.view(batch_size, -1, self.sectors * self.npoint, 1)
#         x = x.squeeze(-1).transpose(2, 1).contiguous().view(-1, 4)
#
#         return x