#!/usr/bin/env python3
# @file      predict_confidences.py
# @author    Benedikt Mersch     [mersch@igg.uni-bonn.de]
# Copyright (c) 2022 Benedikt Mersch, all rights reserved

import click
import yaml
import numpy as np
from pytorch_lightning import Trainer
import torch
import torch.nn.functional as F

import models.models as models


@click.command()
@click.option("--config", "-c", default="config/config.yaml", type=click.Path(exists=True))
@click.option(
    "--weights",
    "-w",
    type=str,
    help="path to checkpoint file (.ckpt) to do inference.",
    default='weights/dasc_mos.ckpt',
)
@click.option(
    "--sequence",
    "-seq",
    type=int,
    help="Run inference on a specific sequence. Otherwise, test split from config is used.",
    default=None,
    multiple=True,
)
@click.option(
    "--dt",
    "-dt",
    type=float,
    help="Desired temporal resolution of predictions.",
    default=None,
)
@click.option("--poses", "-poses", type=str, default=None, help="Specify which poses to use.")
@click.option(
    "--transform",
    "-transform",
    type=bool,
    default=None,
    help="Transform point clouds to common viewpoint.",
)
def main(config, weights, sequence, dt, poses, transform):
    cfg = yaml.safe_load(open(config))
    if poses:
        cfg["DATA"]["POSES"] = poses
    if transform is not None:
        cfg["DATA"]["TRANSFORM"] = transform
    if sequence:
        cfg["DATA"]["SPLIT"]["VAL"] = list(sequence)
    if dt is not None:
        cfg["MODEL"]["DELTA_T_PREDICTION"] = dt
    cfg["TRAIN"]["BATCH_SIZE"] = 1
    cfg["DATA"]["SPLIT"]["TRAIN"] = cfg["DATA"]["SPLIT"]["VAL"]

    if weights is None:
        model = models.SegMOSNet(cfg)
    else:
        # size mismatch for model.sa_module.SA_layers.0.mlps.0.0.weight:
        # copying a param with shape torch.Size([8, 11, 1, 1]) from checkpoint,
        # the shape in current model is torch.Size([11, 14, 1, 1]).
        # model.sa_module.SA_layers.0.mlps.1.0.weight

        # model = models.SegMOSNet.load_from_checkpoint(weights, hparams=cfg)

        model = models.SegMOSNet(cfg)
        # print('Load weights {}.'.format(weights))
        # #------------------------------------------------------#
        # #   根据预训练权重的Key和模型的Key进行加载
        # #------------------------------------------------------#
        model_dict = model.state_dict()
        pretrained_dict = torch.load(weights, map_location='cpu')['state_dict']
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)
        # ------------------------------------------------------#
        #   显示没有匹配上的Key
        # ------------------------------------------------------#
        print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
        print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))

        # model.model.MinkUNet.bn0.bn.weight last.ckpt
        # tensor([0.1283, 0.3720, 0.3296, 0.2779, 0.1788, 0.1432, 0.2755, 0.3455],
        #        requires_grad=True)

    # ckpt = torch.load(weights)
    # model = models.TMOSNet(cfg)
    # model.load_state_dict(ckpt["state_dict"])
    model = model.cuda()
    model.eval()
    model.freeze()

    # Setup trainer
    trainer = Trainer(accelerator="gpu", devices=1, logger=False)

    # Infer!
    trainer.validate(model)


if __name__ == "__main__":
    main()
