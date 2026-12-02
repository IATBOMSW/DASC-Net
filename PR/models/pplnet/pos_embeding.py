import torch
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F
import math

class PositionEmbeddingCoordsSine(nn.Module):
    """Similar to transformer's position encoding, but generalizes it to
    arbitrary dimensions and continuous coordinates.

    Args:
        n_dim: Number of input dimensions, e.g. 2 for image coordinates.
        d_model: Number of dimensions to encode into
        temperature:
        scale:
    """
    def __init__(self, n_dim: int = 1, d_model: int = 256, temperature=10000, scale=None):
        super().__init__()

        self.n_dim = n_dim
        self.num_pos_feats = d_model // n_dim // 2 * 2
        self.temperature = temperature
        self.padding = d_model - self.num_pos_feats * self.n_dim

        if scale is None:
            scale = 1.0
        self.scale = scale * 2 * math.pi

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: Point positions (*, d_in)

        Returns:
            pos_emb (*, d_out)
        """
        assert xyz.shape[-1] == self.n_dim

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=xyz.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2).trunc() / self.num_pos_feats)

        xyz = xyz * self.scale
        pos_divided = xyz.unsqueeze(-1) / dim_t
        pos_sin = pos_divided[..., 0::2].sin()
        pos_cos = pos_divided[..., 1::2].cos()
        pos_emb = torch.stack([pos_sin, pos_cos], dim=-1).reshape(*xyz.shape[:-1], -1)

        # Pad unused dimensions with zeros
        pos_emb = F.pad(pos_emb, (0, self.padding))
        return pos_emb



class PositionalEncodingLocal(nn.Module):
    def __init__(self, d_features_in=16, d_features_out=64, sectors=256, npoint=16):
        super(PositionalEncodingLocal, self).__init__()

        self.d_features_in = d_features_in
        self.d_features_out = d_features_out
        self.sectors = sectors
        self.npoint = npoint

        alpha = 2 * math.pi / sectors
        # alpha = 1
        beta = npoint
        pe = torch.zeros(d_features_in * 2)

        div_term = torch.exp(torch.arange(0, d_features_in * 2, 2).float() / d_features_in * 2 * (-math.log(2*beta)))
        # div_term = torch.exp(torch.arange(0, d_features_in * 2, 2).float() / d_features_in * 2 * (-math.log(d_features_in/2)))

        pe[0::2] = torch.cos(alpha * div_term)
        pe[1::2] = torch.sin(alpha * div_term)


        self.register_buffer('pe', pe)

        # self.w = nn.Parameter(torch.randn(d_features_in * 3, d_features_out) * 1 / math.sqrt(2*d_features_out/3))


    def forward(self, x):
        """
        x: [B, 2, S, npoint]

        x_emb: [B, 3*L, S, npoint]
        """
        x_pe = torch.zeros([x.shape[0], 3*self.d_features_in, self.sectors, self.npoint], dtype=torch.float).to(x.device)

        x_r = x[:, 0, :, :].unsqueeze(1)
        # x_r = x_r * self.pe.view(1, -1, 1, 1)

        x_pe[:, 0::3, :, :] = x_r * (self.pe[0::2]).view(1, -1, 1, 1)
        x_pe[:, 1::3, :, :] = x_r * (self.pe[1::2]).view(1, -1, 1, 1)

        x_z = x[:, 1, :, :].unsqueeze(1).repeat(1, self.d_features_in, 1, 1)

        x_pe[:, 2::3, :, :] = x_z

        # x = torch.cat((x_r, x_z), dim=1)

        # x = torch.matmul(x.permute(0, 2, 3, 1), self.w).permute(0, 3, 1, 2)

        return x_pe

class PositionalEncodingGlobal(nn.Module):
    def __init__(self, sectors=64):
        super(PositionalEncodingGlobal, self).__init__()

        pe = torch.zeros(sectors)
        position = torch.arange(0, sectors, dtype=torch.float)
        div_term = math.pi / sectors
        pe[0::2] = torch.sin(position * div_term)[0::2]
        pe[1::2] = torch.cos(position * div_term)[1::2]

        self.register_buffer('pe', pe)

        self.weights = nn.Parameter(torch.randn(sectors, sectors) * 1 / math.sqrt(sectors))

    def forward(self, x):
        """
        x: [B, C, 1, S]

        x_emb: [B, C(+p), 1, S]
        """

        pe = torch.matmul(self.pe.unsqueeze(0), self.weights)

        x = x + pe.view(1, 1, 1, -1).repeat(1, 1, x.shape[2], 1)

        return x