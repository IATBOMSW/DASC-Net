# from models.transformer.pos_embeding import *
# from models.transformer.dgcnn import get_graph_feature_per_sector
#
# class GlobalFeature(nn.Module):
#     def __init__(self, sectors=256, npoint=16, num_points=4096, out_channels=128):
#         super(GlobalFeature, self).__init__()
#
#         self.sectors = sectors
#         self.npoint = npoint
#         self.num_points = num_points
#         self.out_channels = out_channels
#
#         assert self.num_points == self.sectors*self.npoint, 'num_points must be equal sectors*npoint'
#
#         self.conv0 = torch.nn.Conv2d(64, 64, (1, 1))
#         self.bn0 = nn.BatchNorm2d(64)
#         self.conv0_add = torch.nn.Conv2d(64, 128, (1, 1))
#         self.bn0_add = nn.BatchNorm2d(128)
#
#         self.mp1 = torch.nn.MaxPool2d((1, self.npoint), 1)
#
#         self.pos_ecoding_g = PositionalEncodingGlobal(sectors=self.sectors)
#
#         encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=512, activation='relu')
#         self.att2 = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)
#
#         self.conv1 = torch.nn.Conv2d(256, 256, (1, 1))
#         self.bn1 = nn.BatchNorm2d(256)
#         self.conv2 = torch.nn.Conv2d(256, 64, (1, 1))
#         self.bn2 = nn.BatchNorm2d(64)
#         self.conv3 = torch.nn.Conv2d(64, 32, (1, 1))
#         self.bn3 = nn.BatchNorm2d(32)
#
#     def forward(self, x):
#         batch_size = x.shape[0]
#
#         x = x.contiguous().view(batch_size, -1, self.sectors, self.npoint)
#         x = F.relu(self.bn0(self.conv0(x)))
#         x = F.relu(self.bn0_add(self.conv0_add(x)))
#
#         # global pos embeding
#         x_feat = self.mp1(x)
#         x_feat = x_feat.permute(0, 1, 3, 2)
#         x_feat = self.pos_ecoding_g(x_feat).squeeze(2).permute(2, 0, 1)
#
#         # global transformer
#         x_feat = self.att2(x_feat)
#         x_feat = x_feat.permute(1, 2, 0).unsqueeze(3).repeat(1, 1, 1, self.npoint)
#         x_feat = torch.cat((x, x_feat), dim=1).view(batch_size, -1, self.sectors*self.npoint, 1)
#
#         # mlp
#         x_feat = F.relu(self.bn1(self.conv1(x_feat)))
#         x_feat = F.relu(self.bn2(self.conv2(x_feat)))
#         x_feat = self.bn3(self.conv3(x_feat))
#
#         return x_feat



from models.transformer.pos_embeding import *
from models.transformer.dgcnn import get_graph_feature_per_sector

class GlobalFeature(nn.Module):
    def __init__(self, sectors=256, npoint=16, num_points=4096, out_channels=128):
        super(GlobalFeature, self).__init__()

        self.sectors = sectors
        self.npoint = npoint
        self.num_points = num_points
        self.out_channels = out_channels

        assert self.num_points == self.sectors*self.npoint, 'num_points must be equal sectors*npoint'

        self.conv0 = torch.nn.Conv2d(32, 32, (1, 1))
        self.bn0 = nn.BatchNorm2d(32)

        self.mp1 = torch.nn.MaxPool2d((1, self.npoint), 1)

        self.pos_ecoding_g = PositionalEncodingGlobal(sectors=self.sectors)

        encoder_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=256, activation='relu')
        self.att2 = torch.nn.TransformerEncoder(encoder_layer, num_layers=1)

        # self.conv_add = torch.nn.Conv2d(128, 256, (1, 1))
        # self.bn_add = nn.BatchNorm2d(256)

        self.conv1 = torch.nn.Conv2d(64, 64, (1, 1))
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = torch.nn.Conv2d(64, self.out_channels, (1, 1))
        self.bn2 = nn.BatchNorm2d(self.out_channels)

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batch_size = x.shape[0]

        x = x.contiguous().view(batch_size, self.sectors, self.npoint, -1).permute(0, 3, 1, 2)
        # x = F.relu(self.bn0(self.conv0(x)))

        # global pos embeding
        x_feat = self.mp1(x)
        x_feat = x_feat.permute(0, 1, 3, 2)
        x_feat = self.pos_ecoding_g(x_feat).squeeze(2).permute(2, 0, 1)

        # global transformer
        x_feat = self.att2(x_feat)
        x_feat = x_feat.permute(1, 2, 0).unsqueeze(3).repeat(1, 1, 1, self.npoint)
        x_feat = torch.cat((x, x_feat), dim=1).view(batch_size, -1, self.sectors*self.npoint, 1)

        # # mlp
        x = F.relu(self.bn1(self.conv1(x_feat)))
        x = self.bn2(self.conv2(x))

        x = x.squeeze(-1).transpose(2, 1).contiguous().view(-1, self.out_channels)

        return x