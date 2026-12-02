#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import os
from re import M
import yaml
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
from collections import defaultdict
from pytorch_lightning.core.lightning import LightningModule
from torch.utils.data import Dataset, DataLoader

from dataloader.datasets import KittiSequentialDataset
from models.loss import SegLoss, MOSLoss, MSELoss
from models.metrics import SegmentMetrics, MOSMetrics, MulMetrics
import matplotlib.pyplot as plt
from models.MinkowskiEngine.customminkunet import CustomMinkUNet
from models.MinkLoc.minkfpn import MinkFPNDense
import MinkowskiEngine as ME
from typing import List
from torchtyping import TensorType

def visual_pc(past_point_clouds, gt_seg_labels):
    past_point_clouds = past_point_clouds.detach().cpu().numpy()
    x_rawT = past_point_clouds[:, 0]
    y_rawT = past_point_clouds[:, 1]
    z_rawT = past_point_clouds[:, 2]

    fig = plt.figure()
    ax_raw = fig.add_subplot(111, projection='3d')

    color = gt_seg_labels.detach().cpu().numpy()

    ax_raw.scatter(x_rawT, y_rawT, z_rawT, c=color, cmap='viridis', s=1)

    ax_raw.set_xlim(-100, 100)
    ax_raw.set_ylim(-100, 100)
    ax_raw.set_zlim(-100, 100)

    ax_raw.set_title('Raw Visualization')

    plt.tight_layout()
    plt.show()


class SegMOSNet(LightningModule):
    def __init__(self, hparams: dict):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.poses = (
            self.hparams["DATA"]["POSES"].split(".")[0]
            if self.hparams["DATA"]["TRANSFORM"]
            else "no_poses"
        )
        self.cfg = hparams
        self.id = self.hparams["EXPERIMENT"]["ID"]
        self.dt_prediction = self.hparams["MODEL"]["DELTA_T_PREDICTION"]
        self.lr = self.hparams["TRAIN"]["LR"]
        self.lr_epoch = hparams["TRAIN"]["LR_EPOCH"]
        self.lr_decay = hparams["TRAIN"]["LR_DECAY"]
        self.weight_decay = hparams["TRAIN"]["WEIGHT_DECAY"]
        self.n_past_steps = hparams["MODEL"]["N_PAST_STEPS"]

        self.save_preb = hparams["DATA"]["SAVE_FLAG"]
        self.train_iou = hparams["DATA"]["TRAIN_IOU_VISUAL"]

        self.batch_size = hparams["TRAIN"]["BATCH_SIZE"]

        self.semantic_config = yaml.safe_load(open(hparams["DATA"]["SEMANTIC_CONFIG_FILE"]))

        self.model = SegModel(hparams)

        self.n_seg_classes = hparams["MODEL"]["SEG_CLASS"]
        self.n_mos_classes = hparams["MODEL"]["MOS_CLASS"]

        self.ignore_index = [
            key for key, ignore in self.semantic_config["learning_ignore"].items() if ignore
        ]

        self.SegmentMetrics = SegmentMetrics(self.n_seg_classes, self.ignore_index)
        self.MosMetrics = MOSMetrics(self.n_mos_classes, self.ignore_index)
        self.RawMetrics = MOSMetrics(self.n_mos_classes, self.ignore_index)
        self.MulMetrics = MulMetrics()

    def forward(self, batch_data, Model_mode):
        out = self.model(batch_data, Model_mode)
        return out

    def training_step(self, batch: tuple, batch_idx, dataloader_index=0):
        Model_mode = 'train'

        # for name, param in self.model.named_parameters():
        #     if name == 'conv.weight':
        #         print(f'weights: {param[:, :, 0, 0]}')

        (loss, train_loss_dict,
         gt_seg_label_list, preb_seg_label_list,
         gt_mos_label_list, preb_mos_label_list,
         gt_raw_label_list, preb_raw_label_list) = self.forward(batch, Model_mode)

        mos_loss = 0.0
        seg_loss = 0.0
        sim_loss = 0.0
        raw_loss = 0.0
        for i in range(0, len(train_loss_dict)):
            mos_loss = mos_loss + train_loss_dict[i]["mos_loss"]
            seg_loss = seg_loss + train_loss_dict[i]["seg_loss"]
            sim_loss = sim_loss + train_loss_dict[i]["sim_loss"]
            raw_loss = raw_loss + train_loss_dict[i]["raw_loss"]
        mos_loss = mos_loss / len(train_loss_dict)
        seg_loss = seg_loss / len(train_loss_dict)
        sim_loss = sim_loss / len(train_loss_dict)
        raw_loss = raw_loss / len(train_loss_dict)

        self.log("train_loss", loss.item(), on_step=True, on_epoch=True, batch_size=self.batch_size)
        self.log("mos_loss", mos_loss, on_step=True, batch_size=self.batch_size)
        self.log("seg_loss", seg_loss, on_step=True, batch_size=self.batch_size)
        self.log("sim_loss", sim_loss, on_step=True, batch_size=self.batch_size)
        self.log("raw_loss", raw_loss, on_step=True, batch_size=self.batch_size)

        if self.train_iou and (self.current_epoch % 5 == 0):
            batch_seg_label = torch.cat(gt_seg_label_list, dim=0)
            batch_seg_preb = torch.cat(preb_seg_label_list, dim=0)

            batch_mos_label = torch.cat(gt_mos_label_list, dim=0)
            batch_mos_preb = torch.cat(preb_mos_label_list, dim=0)

            batch_raw_label = torch.cat(gt_raw_label_list, dim=0)
            batch_raw_preb = torch.cat(preb_raw_label_list, dim=0)

            # for calculating iou
            seg_matrix = (
                self.get_step_seg_matrix(batch_seg_preb, batch_seg_label).detach().cpu()
            )

            mos_matrix = (
                self.get_step_mos_matrix(batch_mos_preb, batch_mos_label).detach().cpu()
            )

            raw_matrix = (
                self.get_step_raw_matrix(batch_raw_preb, batch_raw_label).detach().cpu()
            )

            torch.cuda.empty_cache()

            return {"loss": loss, "seg_matrix": seg_matrix, "mos_matrix": mos_matrix, "raw_matrix":raw_matrix}

        else:
            torch.cuda.empty_cache()
            return {"loss": loss}


    def training_epoch_end(self, training_step_outputs):

        if self.train_iou and (self.current_epoch % 5 == 0):
            # eval seg
            list_dict_seg_matrix = [
                output["seg_matrix"] for output in training_step_outputs
            ]
            agg_seg_matrix = torch.zeros(self.n_seg_classes, self.n_seg_classes)
            for dict_seg_matrix in list_dict_seg_matrix:
                agg_seg_matrix = agg_seg_matrix.add(dict_seg_matrix)
            seg_iou = self.SegmentMetrics.getIoU(agg_seg_matrix)

            # print("train_seg_iou_step ", " car ", "{:.2f}".format(seg_iou[2].item()),
            #       " cyclist ", "{:.2f}".format(seg_iou[3].item()),
            #       " person ", "{:.2f}".format(seg_iou[4].item()),
            #       " background ", "{:.2f}".format(seg_iou[1].item()))
            print("train_seg_iou_step ", " background ", "{:.2f}".format(seg_iou[1].item()),
                  " object ", "{:.2f}".format(seg_iou[2].item()))

            # eval mos
            list_dict_mos_matrix = [
                output["mos_matrix"] for output in training_step_outputs
            ]
            agg_mos_matrix = torch.zeros(self.n_mos_classes, self.n_mos_classes)
            for dict_mos_matrix in list_dict_mos_matrix:
                agg_mos_matrix = agg_mos_matrix.add(dict_mos_matrix)
            mos_iou = self.MosMetrics.getIoU(agg_mos_matrix)
            self.log("train_mos_iou_step", mos_iou[2].item(), batch_size=self.batch_size)
            print("train_mos_iou_step ", " static ", "{:.2f}".format(mos_iou[1].item()),
                  " dynamic ", "{:.2f}".format(mos_iou[2].item()))

            # eval raw
            list_dict_raw_matrix = [
                output["raw_matrix"] for output in training_step_outputs
            ]
            agg_raw_matrix = torch.zeros(self.n_mos_classes, self.n_mos_classes)
            for dict_raw_matrix in list_dict_raw_matrix:
                agg_raw_matrix = agg_raw_matrix.add(dict_raw_matrix)
            raw_iou = self.RawMetrics.getIoU(agg_raw_matrix)
            self.log("train_raw_iou_step", raw_iou[2].item(), batch_size=self.batch_size)
            print("train_raw_iou_step ", " static ", "{:.2f}".format(raw_iou[1].item()),
                  " dynamic ", "{:.2f}".format(raw_iou[2].item()))

        torch.cuda.empty_cache()


    def validation_step(self, batch: tuple, batch_idx):
        Model_mode = 'eval'

        # for name, param in self.model.named_parameters():
        #     if name == 'conv.weight':
        #         print(f'weights: {param[:, :, 0
        #         ., 0]}')

        (gt_seg_label_list, preb_seg_label_list,
         gt_mos_label_list, preb_mos_label_list,
         gt_raw_label_list, preb_raw_label_list,
         val_loss) = self.forward(batch, Model_mode)

        batch_mos_label = torch.cat(gt_mos_label_list, dim=0)
        batch_mos_preb = torch.cat(preb_mos_label_list, dim=0)

        # if 1:
        #     batch_seg_preb, batch_mos_preb = self.MulMetrics.compute_mul_matrix(batch_seg_preb, batch_mos_preb)

        mos_matrix = (
            self.get_step_mos_matrix(batch_mos_preb, batch_mos_label).detach().cpu()
        )

        batch_seg_label = torch.cat(gt_seg_label_list, dim=0)
        batch_seg_preb = torch.cat(preb_seg_label_list, dim=0)

        seg_matrix = (
            self.get_step_seg_matrix(batch_seg_preb, batch_seg_label).detach().cpu()
        )

        self.log("val_loss", val_loss, on_step=True, on_epoch=True, batch_size=self.batch_size)

        torch.cuda.empty_cache()

        if self.current_epoch % 5 == 0:
            batch_raw_label = torch.cat(gt_raw_label_list, dim=0)
            batch_raw_preb = torch.cat(preb_raw_label_list, dim=0)

            raw_matrix = (
                self.get_step_raw_matrix(batch_raw_preb, batch_raw_label).detach().cpu()
            )

            return {"seg_matrix": seg_matrix, "mos_matrix": mos_matrix, "raw_matrix": raw_matrix}
        else:
            return {"seg_matrix": seg_matrix, "mos_matrix": mos_matrix}


    def validation_epoch_end(self, validation_step_outputs):

        if self.current_epoch % 5 == 0:
            # eval raw
            list_dict_raw_matrix = [
                output["raw_matrix"] for output in validation_step_outputs
            ]
            agg_raw_matrix = torch.zeros(self.n_mos_classes, self.n_mos_classes)
            for dict_raw_matrix in list_dict_raw_matrix:
                agg_raw_matrix = agg_raw_matrix.add(dict_raw_matrix)
            raw_iou = self.RawMetrics.getIoU(agg_raw_matrix)
            self.log("val_raw_iou_step", raw_iou[2].item(), batch_size=self.batch_size)
            print("val_raw_iou_step ", " static ", "{:.2f}".format(raw_iou[1].item()),
                  " dynamic ", "{:.2f}".format(raw_iou[2].item()))

        # eval seg
        list_dict_seg_matrix = [
            output["seg_matrix"] for output in validation_step_outputs
        ]
        agg_seg_matrix = torch.zeros(self.n_seg_classes, self.n_seg_classes)
        for dict_seg_matrix in list_dict_seg_matrix:
            agg_seg_matrix = agg_seg_matrix.add(dict_seg_matrix)
        seg_iou = self.SegmentMetrics.getIoU(agg_seg_matrix)

        # print("val_seg_iou_step", iou[1].item())
        # print("val_seg_iou_step ", " car ", "{:.2f}".format(seg_iou[2].item()),
        #       " cyclist ", "{:.2f}".format(seg_iou[3].item()),
        #       " person ", "{:.2f}".format(seg_iou[4].item()),
        #       " background ", "{:.2f}".format(seg_iou[1].item()))
        print("val_seg_iou_step ", " background ", "{:.2f}".format(seg_iou[1].item()),
              " object ", "{:.2f}".format(seg_iou[2].item()))

        # eval mos
        list_dict_mos_matrix = [
            output["mos_matrix"] for output in validation_step_outputs
        ]
        agg_mos_matrix = torch.zeros(self.n_mos_classes, self.n_mos_classes)
        for dict_mos_matrix in list_dict_mos_matrix:
            agg_mos_matrix = agg_mos_matrix.add(dict_mos_matrix)
        mos_iou = self.MosMetrics.getIoU(agg_mos_matrix)
        self.log("val_mos_iou_step", mos_iou[2].item(), batch_size=self.batch_size)
        print("val_mos_iou_step ", " static ", "{:.2f}".format(mos_iou[1].item()),
              " dynamic ", "{:.2f}".format(mos_iou[2].item()))

        torch.cuda.empty_cache()

    def get_step_seg_matrix(self, out, past_labels):
        confusion_matrix = self.SegmentMetrics.compute_confusion_matrix(
            out, past_labels
        )
        return confusion_matrix

    def get_step_mos_matrix(self, out, past_labels):
        confusion_matrix = self.MosMetrics.compute_confusion_matrix(
            out, past_labels
        )
        return confusion_matrix

    def get_step_raw_matrix(self, out, past_labels):
        confusion_matrix = self.RawMetrics.compute_confusion_matrix(
            out, past_labels
        )
        return confusion_matrix

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.lr_epoch, gamma=self.lr_decay
        )
        return [optimizer], [scheduler]

    # data
    def prepare_data(self):
        pass

    def setup(self, stage=None):
        """Dataloader and iterators for training, validation and test data"""

        ########## Point dataset splits
        train_set = KittiSequentialDataset(self.cfg, split="train")

        val_set = KittiSequentialDataset(self.cfg, split="val")

        test_set = KittiSequentialDataset(self.cfg, split="test")

        ########## Generate dataloaders and iterables

        self.train_loader = DataLoader(
            dataset=train_set,
            batch_size=self.cfg["TRAIN"]["BATCH_SIZE"],
            collate_fn=self.collate_fn,
            shuffle=self.cfg["DATA"]["SHUFFLE"],
            num_workers=self.cfg["DATA"]["NUM_WORKER"],
            pin_memory=True,
            drop_last=False,
            timeout=0,
        )
        self.train_iter = iter(self.train_loader)

        self.valid_loader = DataLoader(
            dataset=val_set,
            batch_size=self.cfg["TRAIN"]["BATCH_SIZE"],
            collate_fn=self.collate_fn,
            shuffle=False,
            num_workers=self.cfg["DATA"]["NUM_WORKER"],
            pin_memory=True,
            drop_last=False,
            timeout=0,
        )
        self.valid_iter = iter(self.valid_loader)

        self.test_loader = DataLoader(
            dataset=test_set,
            batch_size=self.cfg["TRAIN"]["BATCH_SIZE"],
            collate_fn=self.collate_fn,
            shuffle=False,
            num_workers=self.cfg["DATA"]["NUM_WORKER"],
            pin_memory=True,
            drop_last=False,
            timeout=0,
        )
        self.test_iter = iter(self.test_loader)

        print(
            "Loaded {:d} training, {:d} validation and {:d} test samples.".format(
                len(train_set), len(val_set), (len(test_set))
            )
        )

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.valid_loader

    def test_dataloader(self):
        return self.test_loader

    @staticmethod
    def collate_fn(batch):
        list_data_dict = [item for item in batch]
        return list_data_dict


#######################################
# Modles
#######################################

class SegModel(nn.Module):
    def __init__(self, hparams: dict):
        super().__init__()

        self.dt_prediction = hparams["MODEL"]["DELTA_T_PREDICTION"]
        # self.point_cloud_range = np.array(hparams["DATA"]["POINT_CLOUD_RANGE"])
        self.voxel_size = hparams["DATA"]['VOXEL_SIZE']
        x_ds = self.voxel_size[0]
        y_ds = self.voxel_size[1]
        z_ds = self.voxel_size[2]
        self.quantization_mos = torch.Tensor([x_ds, y_ds, z_ds, self.dt_prediction])

        # self.voxel_seg_size = hparams["DATA"]['VOXEL_SEG_SIZE']
        # xs_ds = self.voxel_seg_size[0]
        # ys_ds = self.voxel_seg_size[1]
        # zs_ds = self.voxel_seg_size[2]
        # self.quantization_seg = torch.Tensor([xs_ds, ys_ds, zs_ds])

        self.semantic_config = yaml.safe_load(open(hparams["DATA"]["SEMANTIC_CONFIG_FILE"]))

        self.n_past_step = hparams["MODEL"]["N_PAST_STEPS"]
        self.n_seg_classes = hparams["MODEL"]["SEG_CLASS"]
        self.n_mos_classes = hparams["MODEL"]["MOS_CLASS"]
        # self.num_points = hparams["MODEL"]["POINT_WISE"]["num_points"]

        self.ignore_index = [
            key for key, ignore in self.semantic_config["learning_ignore"].items() if ignore
        ]


        # self.sector = hparams["MODEL"]["POINT_WISE"]["sector"]
        # self.npoint = hparams["MODEL"]["POINT_WISE"]["npoint"]
        # self.k = hparams["MODEL"]["POINT_WISE"]["knn"]
        # self.d = hparams["MODEL"]["POINT_WISE"]["divide"]
        # self.num_points = hparams["MODEL"]["POINT_WISE"]["num_points"]
        # self.out_channels = hparams["MODEL"]["SEG_CLASS"]

        self.m_out = 32
        self.dimension = 3
        self.mos_feat = 8
        self.seg_feat = 8

        # self.local_feature = LocalFeature(sectors=self.sector, npoint=self.npoint,
        #                                   k=self.k, d=self.d, num_points=self.num_points,
        #                                   mos_feat=self.mos_feat, seg_feat=self.seg_feat)
        # self.global_feature = GlobalFeature(sectors=self.sector, npoint=self.npoint,
        #                                     num_points=self.num_points, out_channels=self.seg_feat)


        self.MinkUNet = CustomMinkUNet(in_channels=1, out_channels=self.n_mos_classes, D=4)

        # self.MicroMinkUNet = MicroMinkUNet(in_channels=3, out_channels=self.n_mos_classes, D=4)

        self.MinkFine = MinkFPNDense(in_channels=6, out_channels=256,
                                     num_classes=self.n_mos_classes, num_classes2=self.n_seg_classes,
                                     num_top_down=1, conv0_kernel_size=5, layers=(1, 1, 1), planes=(32, 64, 64), planes2=(32, 32), D=4)


        # self.sa_module = SA(hparams)


        self.hparams = hparams
        self.SegLoss = SegLoss(n_classes=self.n_seg_classes, ignore_index=self.ignore_index)
        self.MosLoss = MOSLoss(n_classes=self.n_mos_classes, ignore_index=self.ignore_index)
        self.RawLoss = MOSLoss(n_classes=self.n_mos_classes, ignore_index=self.ignore_index)
        self.MSELoss = MSELoss(n_classes=self.n_mos_classes, ignore_index=self.ignore_index)

        self.softmax = nn.Softmax(dim=1)


    def time_feat_size(self, x) -> List[int]:
        _, time_feat_size = torch.unique(x[:, -1], return_counts=True)
        return time_feat_size.tolist()

    def batch_feat_size(self, x) -> List[int]:
        _, batch_feat_size = torch.unique(x[:, 0], return_counts=True)
        return batch_feat_size.tolist()

    def batch_tolist(self, x: TensorType, seq: List[int]) -> List[TensorType]:
        x = list(torch.split(x, seq))
        return x

    def forward(self, list_batch_dict, Model_mode):
        if Model_mode == 'train':
            loss = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)
            train_loss_dict = []


        elif Model_mode == 'eval':
            val_loss = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)

        # elif Model_mode == 'test':

        gt_seg_label_list = []
        preb_seg_label_list = []
        gt_mos_label_list = []
        preb_mos_label_list = []
        gt_raw_label_list = []
        preb_raw_label_list = []

        for i in range(0, len(list_batch_dict)):
            batch_dict = list_batch_dict[i]


            # # divide by time
            # past_point_clouds = batch_dict["past_point_clouds"]
            # past_batch_size = self.time_feat_size(past_point_clouds)
            # past_un = self.batch_tolist(past_point_clouds[:, 0:3], past_batch_size)
            #
            # # point-wise featrue
            # y_list = [past for past in past_un]
            # y_feat = self.local_feature(torch.stack(y_list).unsqueeze(1))
            # past_un_f = [y_feat]
            #
            # pre-processing
            past_point_clouds = [batch_dict["past_point_clouds"]]
            quantization_mos = self.quantization_mos.type_as(past_point_clouds[0])

            # mosnet
            x_mos_c = [
                torch.div(point_cloud, quantization_mos) for point_cloud in past_point_clouds
            ]

            # default
            x_mos_f = [
                0.5 * torch.ones(len(point_cloud), 1).type_as(point_cloud)
                for point_cloud in past_point_clouds
            ]

            # x_mos_f = [
            #     f
            #     for f in past_un_f
            # ]

            coords, features = ME.utils.sparse_collate(x_mos_c, x_mos_f)
            x_mos_tf = ME.TensorField(features=features, coordinates=coords.type_as(features))

            # backbone
            x_mos_sparse = x_mos_tf.sparse()

            x_mos_out = self.MinkUNet(x_mos_sparse)

            mos_pred = x_mos_out.slice(x_mos_tf).F

            # micro preprocessing
            keypoint_mask = batch_dict["past_point_clouds"][:, -1] == 0
            keypoint = batch_dict["past_point_clouds"][keypoint_mask]

            # N = len(keypoint_mos_labels)
            # out_tensor = torch.zeros((N, 3), dtype=torch.int32)
            # rows = torch.arange(N)
            # out_tensor[rows, keypoint_mos_labels] = 1

            raw_point_clouds = batch_dict["past_raw_point_clouds"]
            past_point_clouds = [torch.cat((keypoint, raw_point_clouds), dim=0)]
            quantization_mos = self.quantization_mos.type_as(past_point_clouds[0])

            # micro-mosnet
            x_micro_c = [
                torch.div(point_cloud, quantization_mos) for point_cloud in past_point_clouds
            ]

            x_micro_f = torch.hstack([mos_pred[keypoint_mask], keypoint[:, :3]])
            raw_micro_f = torch.hstack([torch.zeros(len(raw_point_clouds), 3).type_as(x_micro_f),
                                        raw_point_clouds[:, :3]])
            x_micro_f = [torch.cat((x_micro_f, raw_micro_f), dim=0)]

            coords, features = ME.utils.sparse_collate(x_micro_c, x_micro_f)
            # x_micro_tf = ME.TensorField(features=features, coordinates=coords.type_as(features),
            #                           quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE)
            x_micro_tf = ME.TensorField(features=features, coordinates=coords.type_as(features))

            x_micro_sparse = x_micro_tf.sparse()

            # # new canvas prepared for visualizing data
            # canvas = SceneCanvas(keys='interactive', show=True)
            # vis = VoxelLaserScanVis(canvas=canvas)
            # vis.run(new_xyz=x_micro_tf.F[:keypoint.shape[0], 3:], xyz=x_micro_tf.F[keypoint.shape[0]:, 3:])

            # for x-y, keep z
            new_xy = torch.div(x_micro_sparse.F[:, 3:5], quantization_mos[:2]) - x_micro_sparse.C[:, 1:3]
            x_micro_sparse.F[:, 3:5] = torch.mul(new_xy, quantization_mos[:2])

            # minkloc-mosnet
            x_micro_out, x_micro_out_seg = self.MinkFine(x_micro_sparse)

            raw_pred = x_micro_out.slice(x_micro_tf).F
            raw_pred_seg = x_micro_out_seg.slice(x_micro_tf).F

            keypoint_pred_seg = raw_pred_seg[:keypoint.shape[0], :]
            raw_pred_seg = raw_pred_seg[keypoint.shape[0]:, :]

            keypoint_pred = raw_pred[:keypoint.shape[0], :]
            raw_pred = raw_pred[keypoint.shape[0]:, :]

            if Model_mode in ('train', 'eval'):
                gt_mos_labels = batch_dict["past_mos_labels"][:, 0]
                keypoint_mos_labels = gt_mos_labels[keypoint_mask]

                # loss_mos_encoder = self.MosLoss.compute_loss(mos_pred[keypoint_mask], gt_mos_labels[keypoint_mask])
                loss_mos_encoder = self.MosLoss.compute_loss(mos_pred, gt_mos_labels)

                loss_seg_encoder = self.SegLoss.compute_loss(keypoint_pred_seg, batch_dict["past_seg_labels"][:, 0][keypoint_mask])
                loss_seg_encoder += self.SegLoss.compute_loss(raw_pred_seg, batch_dict["past_raw_labels_seg"][:, 0])
                # loss_seg_encoder *= 0.1
                seg_pred = keypoint_pred_seg
                gt_seg_labels = batch_dict["past_seg_labels"][:, 0][keypoint_mask]

                # seg_pred = mos_pred[keypoint_mask]
                # gt_seg_labels = gt_mos_labels[keypoint_mask]
                # loss_seg_encoder = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)

                # loss_sim_encoder = self.MSELoss.compute_loss(mos_pred[keypoint_mask], keypoint_pred)
                # loss_sim_encoder = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)

                mos_pred = keypoint_pred
                gt_mos_labels = keypoint_mos_labels
                loss_sim_encoder = self.MosLoss.compute_loss(keypoint_pred, keypoint_mos_labels)

                raw_mos_labels = batch_dict["past_raw_labels"][:, 0]
                loss_raw_encoder = self.MosLoss.compute_loss(raw_pred, raw_mos_labels)

                # seg_pred = mos_pred
                # gt_seg_labels = gt_mos_labels
                # raw_pred = mos_pred
                # raw_mos_labels = gt_mos_labels
                # loss_raw_encoder = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)

                # visual_pc(batch_dict["past_point_clouds"][keypoint_mask].squeeze(0).squeeze(0), batch_dict["past_seg_labels"][:, 0][keypoint_mask])


            if Model_mode == 'train':


                loss = (loss + loss_mos_encoder +
                        (loss_raw_encoder + loss_seg_encoder + loss_sim_encoder))


                tb_dict = {
                    'loss': loss.item(),
                    'mos_loss':loss_mos_encoder.item(),
                    'seg_loss':loss_seg_encoder.item(),
                    'sim_loss': loss_sim_encoder.item(),
                    'raw_loss':loss_raw_encoder.item(),
                }
                train_loss_dict.append(tb_dict)  # loss results
                gt_seg_label_list.append(gt_seg_labels)  # true seg labels
                preb_seg_label_list.append(seg_pred)  # preb seg labels

                gt_mos_label_list.append(gt_mos_labels)  # true mos labels
                preb_mos_label_list.append(mos_pred)  # preb mos labels

                gt_raw_label_list.append(raw_mos_labels)  # true raw labels
                preb_raw_label_list.append(raw_pred)  # preb raw labels

            elif Model_mode == 'eval':
                val_loss = (val_loss
                            + loss_mos_encoder.item() +
                            (loss_raw_encoder.item() + loss_seg_encoder.item()
                            + loss_sim_encoder.item())
                            )

                gt_seg_label_list.append(gt_seg_labels)  # true seg labels
                preb_seg_label_list.append(seg_pred)  # preb seg labels

                gt_mos_label_list.append(gt_mos_labels)  # true mos labels
                preb_mos_label_list.append(mos_pred)  # preb mos labels

                gt_raw_label_list.append(raw_mos_labels)  # true raw labels
                preb_raw_label_list.append(raw_pred)  # preb raw labels

            elif Model_mode == 'test':
                preb_mos_label_list.append(keypoint_pred)  # preb mos labels
                preb_raw_label_list.append(raw_pred)  # preb raw labels

            elif Model_mode == 'test_raw':
                preb_mos_label_list.append(keypoint_pred)  # preb mos labels
                preb_raw_label_list.append(raw_pred)  # preb raw labels
                preb_seg_label_list.append(raw_pred_seg)


        if Model_mode == 'train':
            loss = loss / len(list_batch_dict)
            return (loss, train_loss_dict,
                    gt_seg_label_list, preb_seg_label_list,
                    gt_mos_label_list, preb_mos_label_list,
                    gt_raw_label_list, preb_raw_label_list)

        elif Model_mode == 'eval':
            val_loss = val_loss / len(list_batch_dict)
            return (gt_seg_label_list, preb_seg_label_list,
                    gt_mos_label_list, preb_mos_label_list,
                    gt_raw_label_list, preb_raw_label_list,
                    val_loss.item())

        elif Model_mode == 'test':
            return preb_mos_label_list, preb_raw_label_list

        elif Model_mode == 'test_raw':
            return preb_mos_label_list, preb_raw_label_list, preb_seg_label_list
