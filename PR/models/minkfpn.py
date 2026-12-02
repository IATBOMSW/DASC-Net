# Author: Jacek Komorowski
# Warsaw University of Technology

import torch
import torch.nn as nn
import MinkowskiEngine as ME
from MinkowskiEngine.modules.resnet_block import BasicBlock
from models.resnet import ResNetBase
from typing import List
from torchtyping import TensorType
from models.transformer.transformers import TransformerCrossEncoderLayer, TransformerCrossEncoder
from models.transformer.position_embedding import PositionEmbeddingLearned
from models.pplnet.pointfpn import PointFPN
import time

def pad_sequence(sequences, require_padding_mask=False, require_lens=False,
                 batch_first=False):
    """List of sequences to padded sequences

    Args:
        sequences: List of sequences (N, D)
        require_padding_mask:

    Returns:
        (padded_sequence, padding_mask), where
           padded sequence has shape (N_max, B, D)
           padding_mask will be none if require_padding_mask is False
    """
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=batch_first)
    padding_mask = None
    padding_lens = None

    if require_padding_mask:
        B = len(sequences)
        seq_lens = list(map(len, sequences))
        padding_mask = torch.zeros((B, padded.shape[0]), dtype=torch.bool, device=padded.device)
        for i, l in enumerate(seq_lens):
            padding_mask[i, l:] = True

    if require_lens:
        padding_lens = [seq.shape[0] for seq in sequences]

    return padded, padding_mask, padding_lens


def unpad_sequences(padded, seq_lens):
    """Reverse of pad_sequence"""
    sequences = [padded[..., :seq_lens[b], b, :] for b in range(len(seq_lens))]
    return sequences

class MinkFPN(ResNetBase):
    # Feature Pyramid Network (FPN) architecture implementation using Minkowski ResNet building blocks
    def __init__(self, in_channels, out_channels, num_top_down=1, conv0_kernel_size=5, block=BasicBlock,
                 layers=(1, 1, 1), planes=(32, 64, 64), quantization_size=[2.5,2.0,1.875], combine_params=None, dataset_name='USyd'):
        assert len(layers) == len(planes)
        assert 1 <= len(layers)
        assert 0 <= num_top_down <= len(layers)
        self.num_bottom_up = len(layers)
        self.num_top_down = num_top_down
        self.conv0_kernel_size = conv0_kernel_size
        self.block = block
        self.layers = layers
        self.planes = planes
        self.lateral_dim = out_channels
        self.init_dim = planes[0]
        ResNetBase.__init__(self, in_channels, out_channels, D=3)

        self.quantization = torch.Tensor([quantization_size[0], quantization_size[1], quantization_size[2]])

        self.dataset = dataset_name

        self.with_cross_att = True if 'cross_attention' in combine_params else False
        if self.with_cross_att:
            cross_att_key = 'cross_attention' if 'cross_attention' in combine_params else 'multi_cross_attention'
        self.with_self_att = combine_params['self_attention'] if 'self_attention' in combine_params else None

        if self.with_cross_att:
            d_embed = planes[0] # cross attention after first layer of conv
            self.transformer_encoder_has_pos_emb = combine_params[cross_att_key]['transformer_encoder_has_pos_emb']
            self.pos_embed = PositionEmbeddingLearned(3, d_embed)

            encoder_layer = TransformerCrossEncoderLayer(
                d_model=d_embed,
                nhead=combine_params[cross_att_key]['nhead'],
                dim_feedforward=combine_params[cross_att_key]['d_feedforward'],
                dropout=combine_params[cross_att_key]['dropout'],
                activation=combine_params[cross_att_key]['transformer_act'],
                normalize_before=combine_params[cross_att_key]['pre_norm'],
                sa_val_has_pos_emb=combine_params[cross_att_key]['sa_val_has_pos_emb'],
                ca_val_has_pos_emb=combine_params[cross_att_key]['ca_val_has_pos_emb'],
                attention_type=combine_params[cross_att_key]['attention_type'],
            )
            self.transformer_encoder = TransformerCrossEncoder(
                cross_encoder_layer=encoder_layer,
                num_layers=combine_params[cross_att_key]['num_encoder_layers'],
                norm=nn.LayerNorm(d_embed) if combine_params[cross_att_key]['pre_norm'] else None,
                return_intermediate=False)

            # self.pointfpn = PointFPN(combine_params=combine_params)

        if self.with_self_att:
            from models.transformer.fast_point_transformer import LightweightSelfAttentionLayer

            self.num_attention_layers = combine_params['self_attention']['num_layers']
            d_embed_list = [layer * [plane] for layer, plane in zip(layers, planes)]
            #### oxford####
            if self.dataset == 'Oxford':
                d_embed_list = [planes[0]] + [item for list in d_embed_list for item in list] + [
                    self.lateral_dim] * (num_top_down + 1)
            ###############
            else:
                d_embed_list = [item for list in d_embed_list for item in list] + [self.lateral_dim] * (
                            num_top_down + 1)
            self.self_pos_embed = PositionEmbeddingLearned(3, 3)
            self.self_attention_layers = nn.ModuleList()

            for i in range(self.num_attention_layers):
                self.self_attention_layers.append(LightweightSelfAttentionLayer(
                    in_channels=d_embed_list[i],
                    out_channels=d_embed_list[i],
                    kernel_size=combine_params['self_attention']['kernel_size'],
                    stride=combine_params['self_attention']['stride'],
                    dilation=combine_params['self_attention']['dilation'],
                    num_heads=combine_params['self_attention']['num_heads'],
                    linear_att=combine_params['self_attention']['linear_att']))


    def network_initialization(self, in_channels, out_channels, D):
        assert len(self.layers) == len(self.planes)
        assert len(self.planes) == self.num_bottom_up

        self.convs = nn.ModuleList()    # Bottom-up convolutional blocks with stride=2
        self.bn = nn.ModuleList()       # Bottom-up BatchNorms
        self.blocks = nn.ModuleList()   # Bottom-up blocks
        self.tconvs = nn.ModuleList()   # Top-down tranposed convolutions
        self.conv1x1 = nn.ModuleList()  # 1x1 convolutions in lateral connections

        # The first convolution is special case, with kernel size = 5
        self.inplanes = self.planes[0]
        self.conv0 = ME.MinkowskiConvolution(in_channels, self.inplanes, kernel_size=self.conv0_kernel_size,
                                             dimension=D)
        self.bn0 = ME.MinkowskiBatchNorm(self.inplanes)


        for plane, layer in zip(self.planes, self.layers):
            self.convs.append(ME.MinkowskiConvolution(self.inplanes, self.inplanes, kernel_size=2, stride=2, dimension=D))
            self.bn.append(ME.MinkowskiBatchNorm(self.inplanes))
            self.blocks.append(self._make_layer(self.block, plane, layer))

        # Lateral connections
        for i in range(self.num_top_down):
            self.conv1x1.append(ME.MinkowskiConvolution(self.planes[-1 - i], self.lateral_dim, kernel_size=1,
                                                        stride=1, dimension=D))
            self.tconvs.append(ME.MinkowskiConvolutionTranspose(self.lateral_dim, self.lateral_dim, kernel_size=2,
                                                                stride=2, dimension=D))
        # There's one more lateral connection than top-down TConv blocks
        if self.num_top_down < self.num_bottom_up:
            # Lateral connection from Conv block 1 or above
            self.conv1x1.append(ME.MinkowskiConvolution(self.planes[-1 - self.num_top_down], self.lateral_dim, kernel_size=1,
                                                        stride=1, dimension=D))
        else:
            # Lateral connection from Con0 block
            self.conv1x1.append(ME.MinkowskiConvolution(self.planes[0], self.lateral_dim, kernel_size=1,
                                                        stride=1, dimension=D))

        self.relu = ME.MinkowskiReLU(inplace=True)



    def batch_feat_size(self,x) -> List[int]:
        _, batch_feat_size = torch.unique(x[:,0], return_counts=True)
        return batch_feat_size.tolist()

    def batch_tolist(self, x:TensorType, seq:List[int]) -> List[TensorType]:
        x = list(torch.split(x, seq))
        return x

    def sector_combine_cross_attention(self, x, y_c, y_f, time_file=None):
        x_batch_feat_size = self.batch_feat_size(x.C)
        y_batch_feat_size = self.batch_feat_size(y_c)

        x_pe = self.batch_tolist(self.pos_embed(x.C[:, 1:].to(torch.float)), x_batch_feat_size)
        y_pe = self.batch_tolist(self.pos_embed(y_c[:, 1:].to(torch.float)), y_batch_feat_size)

        x_feats_un = self.batch_tolist(x.F, x_batch_feat_size)
        y_feats_un = self.batch_tolist(y_f, y_batch_feat_size)

        x_feats_un_reshape = [x_feats_un[i].view(64, -1, 32) for i in range(len(x_feats_un))]
        y_feats_un_reshape = [y_feats_un[i].view(64, -1, 32) for i in range(len(y_feats_un))]

        x_feats_padded = torch.cat(x_feats_un_reshape, dim=0).permute(1, 0, 2)
        y_feats_padded = torch.cat(y_feats_un_reshape, dim=0).permute(1, 0, 2)

        x_pe_reshape = [x_pe[i].view(64, -1, 32) for i in range(len(x_pe))]
        y_pe_reshape = [y_pe[i].view(64, -1, 32) for i in range(len(y_pe))]

        x_pe_padded = torch.cat(x_pe_reshape, dim=0).permute(1, 0, 2)
        y_pe_padded = torch.cat(y_pe_reshape, dim=0).permute(1, 0, 2)

        x_feats_mask = torch.zeros(x_feats_padded.shape[1], x_feats_padded.shape[0], dtype=torch.bool).to(x_feats_padded.device)
        y_feats_mask = torch.zeros(y_feats_padded.shape[1], y_feats_padded.shape[0], dtype=torch.bool).to(y_feats_padded.device)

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
        # y_feats_cond = torch.squeeze(y_feats_cond, dim=0).permute(1, 0, 2)

        x_feats = x_feats_cond.contiguous().view(-1, 32)
        # y_feats = y_feats_cond.contiguous().view(-1, 4096, 32)

        # x_feats = x.F + x_feats

        x = ME.TensorField(features=x_feats, coordinates=x.C.type_as(x_feats))

        return x, None, cross_attention_time_dict


    def forward(self, coords, feats=None, y_c=None, y_f=None, y_arug=None):

        quantization = self.quantization.type_as(coords[0])

        coo = [torch.div(coord, quantization).to('cuda') for coord in coords]

        if feats is not None:
            fea = [feat.unsqueeze(-1).to('cuda') for feat in feats]
        else:
            fea = [
                torch.ones(len(coord), 1).type_as(coord).to('cuda')
                for coord in coords
            ]

        c, f = ME.utils.sparse_collate(coo, fea)
        tensor_field = ME.TensorField(features=f, coordinates=c.type_as(f))

        x = tensor_field.sparse()

        # *** BOTTOM-UP PASS ***
        # First bottom-up convolution is special (with bigger stride)
        feature_maps = []

        x = self.conv0(x)
        x = self.bn0(x)
        x = self.relu(x)
        if self.num_top_down == self.num_bottom_up:
            feature_maps.append(x)

        y_f_att = None
        if self.with_cross_att:
            x_den = x.slice(tensor_field)
            x_den_att, y_f_att, cross_attention_time_dict = self.sector_combine_cross_attention(x_den, y_c, y_f)
            x = x_den_att.sparse()
        else:
            cross_attention_time_dict = {'linear_attention': 0, 'dot_prod': 0}


        #### oxford six layers
        if self.with_self_att:
            if self.dataset == 'Oxford':
                tmp_num_attention_layers = self.num_attention_layers
                pos_embeds = self.self_pos_embed(x.C[:, 1:].to(torch.float))
                layer_idx = self.num_attention_layers-tmp_num_attention_layers
                x = self.self_attention_layers[layer_idx](x, pos_embeds)
                tmp_num_attention_layers -= 1
            else:
                tmp_num_attention_layers = self.num_attention_layers

        self_attention_time = 0

        assert torch.all((x_den_att.C - tensor_field.C) == 0)


        # BOTTOM-UP PASS
        for ndx, (conv, bn, block) in enumerate(zip(self.convs, self.bn, self.blocks)):
            x = conv(x)     # Decreases spatial resolution (conv stride=2)
            x = bn(x)
            x = self.relu(x)
            x = block(x)
            if self.num_bottom_up - 1 - self.num_top_down <= ndx < len(self.convs) - 1:
                feature_maps.append(x)

            # self attention
            if self.with_self_att and tmp_num_attention_layers > 0:
                pos_embeds = self.self_pos_embed(x.C[:, 1:].to(torch.float))
                layer_idx = self.num_attention_layers - tmp_num_attention_layers

                if torch.cuda.is_available():
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                x = self.self_attention_layers[layer_idx](x, pos_embeds)
                if torch.cuda.is_available():
                    end.record()
                    torch.cuda.synchronize()
                    self_attention_time += start.elapsed_time(end)

                tmp_num_attention_layers -= 1

        assert len(feature_maps) == self.num_top_down

        x = self.conv1x1[0](x)

        # self attention
        if self.with_self_att and tmp_num_attention_layers > 0:
            pos_embeds = self.self_pos_embed(x.C[:, 1:].to(torch.float))
            layer_idx = self.num_attention_layers-tmp_num_attention_layers

            if torch.cuda.is_available():
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
            x = self.self_attention_layers[layer_idx](x, pos_embeds)
            if torch.cuda.is_available():
                end.record()
                torch.cuda.synchronize()
                self_attention_time += start.elapsed_time(end)

            tmp_num_attention_layers -= 1


        # TOP-DOWN PASS
        for ndx, tconv in enumerate(self.tconvs):
            x = tconv(x)        # Upsample using transposed convolution
            x = x + self.conv1x1[ndx+1](feature_maps[-ndx - 1])

            # self attention
            if self.with_self_att and tmp_num_attention_layers > 0:
                pos_embeds = self.self_pos_embed(x.C[:, 1:].to(torch.float))
                layer_idx = self.num_attention_layers-tmp_num_attention_layers

                if torch.cuda.is_available():
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                x = self.self_attention_layers[layer_idx](x, pos_embeds)
                if torch.cuda.is_available():
                    end.record()
                    torch.cuda.synchronize()
                    self_attention_time += start.elapsed_time(end)
                tmp_num_attention_layers -= 1

        # attention_time = [self_attention_time, cross_attention_time_dict['linear_attention'], cross_attention_time_dict['dot_prod']]

        if y_arug is not None:
            x = x.slice(x_den_att)
            x = ME.TensorField(features=x.F+y_arug, coordinates=c.type_as(f))
            x = x.sparse()

        return x, y_arug
