#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import click
import yaml
import os
import sys
sys.path.append('.')

import torch
import numpy as np
from pytorch_lightning import Trainer
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from tqdm import tqdm as Tqdm

import models.models as models


class MyTQDMProgressBar(TQDMProgressBar):
    def __init__(self):
        super(MyTQDMProgressBar, self).__init__()

    def init_validation_tqdm(self):
        bar = Tqdm(
            desc="Validation",
            position=0,
            disable=self.is_disabled,
            leave=True,
            dynamic_ncols=True,
            file=sys.stdout,
        )
        return bar
    
@click.command()
### Add your options here
@click.option(
    "--config",
    "-c",
    type=str,
    help="path to the config file (.yaml)",
    default="config/config.yaml",
)
@click.option(
    "--weights",
    "-w",
    type=str,
    help="path to pretrained weights (.ckpt). Use this flag if you just want to load the weights from the checkpoint file without resuming training.",
    default=None,
)
@click.option(
    "--checkpoint",
    "-ckpt",
    type=str,
    help="path to checkpoint file (.ckpt) to resume training.",
    default=None,
)

def main(config, weights, checkpoint):

    # if checkpoint:
    #     cfg = torch.load(checkpoint)["hyper_parameters"]
    # else:
    #     cfg = yaml.safe_load(open(config))

    cfg = yaml.safe_load(open(config))
    # cfg["TRAIN"]["MAX_EPOCH"] = 60
    if weights and checkpoint:
        raise click.UsageError("Choose either --weights or --checkpoint.")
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
        model_dict      = model.state_dict()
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
        #------------------------------------------------------#
        #   显示没有匹配上的Key
        #------------------------------------------------------#
        print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
        print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))

        # model.model.MinkUNet.bn0.bn.weight last.ckpt
        # tensor([0.1283, 0.3720, 0.3296, 0.2779, 0.1788, 0.1432, 0.2755, 0.3455],
        #        requires_grad=True)

        # for param in model.model.MinkUNet.parameters():
        #     param.requires_grad = False


    # Add callbacks
    lr_monitor = LearningRateMonitor(logging_interval="step")
    checkpoint_saver = ModelCheckpoint(
        save_top_k = 2,
        monitor="val_mos_iou_step",
        filename=cfg["EXPERIMENT"]["ID"] + "_{epoch:03d}",
        mode="max",
        save_last=True,
    )

    # Logger
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)
    tb_logger = pl_loggers.TensorBoardLogger(
        log_dir, name=cfg["EXPERIMENT"]["ID"], default_hp_metric=False
    )

    my_progress_bar = MyTQDMProgressBar()

    # Setup trainer
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        logger=tb_logger,
        max_epochs=cfg["TRAIN"]["MAX_EPOCH"],
        accumulate_grad_batches=cfg["TRAIN"]["ACC_BATCHES"],
        callbacks=[lr_monitor, checkpoint_saver, my_progress_bar],
    )
    # Train!
    trainer.fit(model, ckpt_path=checkpoint)

if __name__ == "__main__":
    
    main()
