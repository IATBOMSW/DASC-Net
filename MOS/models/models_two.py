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
from models.backbones_3d.classnet import ClassNet
import matplotlib.pyplot as plt
from models.backbones_3d.vfe.voxel_generate import VoxelGenerate
from models.backbones_3d.vfe.mean_vfe import MeanVFE
from models.MinkowskiEngine.customminkunet import CustomMinkUNet
from models.MicroMink.microminkunet import MicroMinkUNet
from models.MinkLoc.minkfpn import MinkFPNDense
import MinkowskiEngine as ME
from models.backbones_3d.sa import SA
from typing import List
from torchtyping import TensorType
from models.transformer.local_feature import LocalFeature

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
        raw_loss = 0.0
        for i in range(0, len(train_loss_dict)):
            mos_loss = mos_loss + train_loss_dict[i]["mos_loss"]
            raw_loss = raw_loss + train_loss_dict[i]["raw_loss"]
        mos_loss = mos_loss / len(train_loss_dict)
        raw_loss = raw_loss / len(train_loss_dict)

        self.log("train_loss", loss.item(), on_step=True, on_epoch=True, batch_size=self.batch_size)
        self.log("mos_loss", mos_loss, on_step=True, batch_size=self.batch_size)
        self.log("raw_loss", raw_loss, on_step=True, batch_size=self.batch_size)

        if self.train_iou:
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

        if self.train_iou:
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

        batch_seg_label = torch.cat(gt_seg_label_list, dim=0)
        batch_seg_preb = torch.cat(preb_seg_label_list, dim=0)

        batch_mos_label = torch.cat(gt_mos_label_list, dim=0)
        batch_mos_preb = torch.cat(preb_mos_label_list, dim=0)

        # if 1:
        #     batch_seg_preb, batch_mos_preb = self.MulMetrics.compute_mul_matrix(batch_seg_preb, batch_mos_preb)

        batch_raw_label = torch.cat(gt_raw_label_list, dim=0)
        batch_raw_preb = torch.cat(preb_raw_label_list, dim=0)

        seg_matrix = (
            self.get_step_seg_matrix(batch_seg_preb, batch_seg_label).detach().cpu()
        )

        mos_matrix = (
            self.get_step_mos_matrix(batch_mos_preb, batch_mos_label).detach().cpu()
        )

        raw_matrix = (
            self.get_step_raw_matrix(batch_raw_preb, batch_raw_label).detach().cpu()
        )

        self.log("val_loss", val_loss, on_step=True, on_epoch=True, batch_size=self.batch_size)

        torch.cuda.empty_cache()

        if self.save_preb:
            # log test
            seg_iou_step = self.SegmentMetrics.getIoU(seg_matrix)
            mos_iou_step = self.MosMetrics.getIoU(mos_matrix)
            raw_iou_step = self.RawMetrics.getIoU(raw_matrix)

            seg_string = "seg:{:.2f}".format(seg_iou_step[2].item())
            mos_string = "mos:{:.2f}".format(mos_iou_step[2].item())
            raw_string = "raw:{:.2f}".format(raw_iou_step[2].item())

            combine_string = f"{seg_string}, {mos_string}, {raw_string}"

            # compare keypoint and raw
            with open("preb_out/output.txt", "a") as file:
                file.write(str(batch[0]['meta'][1]) + ' ' + combine_string + ' ')
                file.write(str(1) if mos_iou_step[2].item() >= raw_iou_step[2].item() else str(0))
                file.write('\n')

            # check dir
            sparse_velodyne = 'preb_out/sparse/velodyne'
            sparse_preb = 'preb_out/sparse/preb'
            raw_velodyne = 'preb_out/raw/velodyne'
            raw_preb = 'preb_out/raw/preb'
            raw_gt = 'preb_out/raw/gt'
            paths = [sparse_velodyne, sparse_preb, raw_velodyne, raw_preb, raw_gt]
            for path in paths:
                if not os.path.exists(path):
                    os.makedirs(path)

            # get idx
            idx = batch[0]['meta'][1]

            # save scan and preb
            keypoint_mask = batch[0]["past_point_clouds"][:, -1] == 0
            keypoint = batch[0]["past_point_clouds"][:, 0:3][keypoint_mask].to(torch.float32)
            keypoint_preb = batch_mos_preb
            keypoint_preb = F.softmax(keypoint_preb, dim=1)
            keypoint_preb = torch.argmax(keypoint_preb, axis=1).to(torch.float32)
            assert keypoint.shape[0] == keypoint_preb.shape[0]
            keypoint.cpu().numpy().tofile(sparse_velodyne + '/' + f'{idx:06d}.bin')
            keypoint_preb.cpu().numpy().tofile(sparse_preb + '/' + f'{idx:06d}.bin')

            rawpoint = batch[0]["past_point_clouds"][:, 0:3].to(torch.float32)
            rawpoint_preb = batch_raw_preb
            rawpoint_preb = F.softmax(rawpoint_preb, dim=1)
            rawpoint_preb = torch.argmax(rawpoint_preb, axis=1).to(torch.float32)
            assert rawpoint.shape[0] == rawpoint_preb.shape[0]
            rawpoint.cpu().numpy().tofile(raw_velodyne + '/' + f'{idx:06d}.bin')
            rawpoint_preb.cpu().numpy().tofile(raw_preb + '/' + f'{idx:06d}.bin')

            rawpoint_gt = batch[0]["past_mos_labels"].reshape(-1).to(torch.float32)
            assert rawpoint.shape[0] == rawpoint_gt.shape[0]
            rawpoint_gt.cpu().numpy().tofile(raw_gt + '/' + f'{idx:06d}.bin')

        return {"seg_matrix": seg_matrix, "mos_matrix": mos_matrix, "raw_matrix": raw_matrix}

    def validation_epoch_end(self, validation_step_outputs):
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
        self.point_cloud_range = np.array(hparams["DATA"]["POINT_CLOUD_RANGE"])
        self.voxel_size = hparams["DATA"]['VOXEL_SIZE']
        x_ds = self.voxel_size[0]
        y_ds = self.voxel_size[1]
        z_ds = self.voxel_size[2]
        self.quantization_mos = torch.Tensor([x_ds, y_ds, z_ds, self.dt_prediction])

        self.voxel_seg_size = hparams["DATA"]['VOXEL_SEG_SIZE']
        xs_ds = self.voxel_seg_size[0]
        ys_ds = self.voxel_seg_size[1]
        zs_ds = self.voxel_seg_size[2]
        self.quantization_seg = torch.Tensor([xs_ds, ys_ds, zs_ds])

        self.semantic_config = yaml.safe_load(open(hparams["DATA"]["SEMANTIC_CONFIG_FILE"]))

        self.n_past_step = hparams["MODEL"]["N_PAST_STEPS"]
        self.n_seg_classes = hparams["MODEL"]["SEG_CLASS"]
        self.n_mos_classes = hparams["MODEL"]["MOS_CLASS"]
        self.num_points = hparams["MODEL"]["POINT_WISE"]["num_points"]

        self.ignore_index = [
            key for key, ignore in self.semantic_config["learning_ignore"].items() if ignore
        ]


        self.sector = hparams["MODEL"]["POINT_WISE"]["sector"]
        self.npoint = hparams["MODEL"]["POINT_WISE"]["npoint"]
        self.k = hparams["MODEL"]["POINT_WISE"]["knn"]
        self.d = hparams["MODEL"]["POINT_WISE"]["divice"]
        self.num_points = hparams["MODEL"]["POINT_WISE"]["num_points"]
        self.out_channels = hparams["MODEL"]["SEG_CLASS"]

        self.m_out = 32
        self.dimension = 3
        self.mos_feat = 32
        self.seg_feat = 32

        # self.local_feature = LocalFeature(sectors=self.sector, npoint=self.npoint,
        #                                   k=self.k, d=self.d, num_points=self.npoint*self.d,
        #                                   mos_feat=self.mos_feat, seg_feat=self.seg_feat)
        # self.global_feature = GlobalFeature(sectors=self.sector, npoint=self.npoint,
        #                                     num_points=self.num_points, out_channels=self.seg_feat)


        self.MinkUNet = CustomMinkUNet(in_channels=1, out_channels=self.n_mos_classes, D=4)

        # self.MicroMinkUNet = MicroMinkUNet(in_channels=3, out_channels=self.n_mos_classes, D=4)

        self.MinkFine = MinkFPNDense(in_channels=3, out_channels=256, num_classes=3, num_top_down=1,
                                     conv0_kernel_size=5, layers=(1, 1, 1), planes=(32, 64, 64), planes2=(32, 32), D=4)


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


            # # point-wise featrue
            # y_seg_c = torch.stack([past for past in past_un[-1]]).unsqueeze(0)
            # # y_seg_f = self.pointnet_seg(y_seg_c.unsqueeze(1))
            # y_mos_feat, y_seg_feat = self.local_feature(y_seg_c.unsqueeze(1))
            # # # y_seg_feat = self.global_feature(y_seg_feat)
            # # past_un_f = [y_seg_feat]
            #
            # batch_dict.update(
            #     {
            #         'point_features': y_seg_feat,
            #     }
            # )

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



            coords, features = ME.utils.sparse_collate(x_mos_c, x_mos_f)
            x_mos_tf = ME.TensorField(features=features, coordinates=coords.type_as(features))

            # backbone
            x_mos_sparse = x_mos_tf.sparse()
            x_mos_out, x_seg_out = self.MinkUNet(x_mos_sparse)

            mos_pred = x_mos_out.slice(x_mos_tf).F
            seg_pred = x_seg_out.slice(x_mos_tf).F

            # micro preprocessing
            keypoint_mask = batch_dict["past_point_clouds"][:, -1] == 0
            keypoint = batch_dict["past_point_clouds"][keypoint_mask]

            # keypoint_mask = torch.ones(batch_dict["past_point_clouds"].shape[0], dtype=torch.bool)
            # keypoint = batch_dict["past_point_clouds"][keypoint_mask]
            # keypoint[:, -1] = 0

            raw_point_clouds = batch_dict["past_raw_point_clouds"]
            past_point_clouds = [torch.cat((keypoint, raw_point_clouds), dim=0)]
            quantization_mos = self.quantization_mos.type_as(past_point_clouds[0])

            # micro-mosnet
            x_micro_c = [
                torch.div(point_cloud, quantization_mos) for point_cloud in past_point_clouds
            ]

            x_micro_f = self.softmax(mos_pred[keypoint_mask])
            raw_micro_f = 0.333 * torch.ones(len(raw_point_clouds), 3).type_as(x_micro_f)
            x_micro_f = [torch.cat((x_micro_f, raw_micro_f), dim=0)]

            coords, features = ME.utils.sparse_collate(x_micro_c, x_micro_f)
            x_micro_tf = ME.TensorField(features=features, coordinates=coords.type_as(features),
                                      quantization_mode=ME.SparseTensorQuantizationMode.UNWEIGHTED_AVERAGE)

            x_micro_sparse = x_micro_tf.sparse()

            # # micro-mosnet
            # (x_micro_out,
            #  x_micro_p1_s, x_micro_b1p2_s, x_micro_b2p4_s, x_micro_b3p8_s) = self.MicroMinkUNet(x_micro_sparse)
            # raw_pred = x_micro_out.slice(x_micro_tf).F
            # keypoint_pred = raw_pred[:keypoint.shape[0], :]
            # raw_pred = raw_pred[keypoint.shape[0]:, :]

            # minkloc-mosnet
            x_micro_out = self.MinkFine(x_micro_sparse)
            raw_pred = x_micro_out.slice(x_micro_tf).F
            keypoint_pred = raw_pred[:keypoint.shape[0], :]
            raw_pred = raw_pred[keypoint.shape[0]:, :]

            # batch_dict.update(
            #     {
            #     'multi_scale_3d_features': {
            #         'x_conv1': x_micro_p1_s,
            #         'x_conv2': x_micro_b1p2_s,
            #         'x_conv3': x_micro_b2p4_s,
            #         'x_conv4': x_micro_b3p8_s,
            #         'x_final': x_micro_out,
            #     }
            # })

            # batch_dict.update(
            #     {
            #         'keypoint': keypoint,
            # })

            # # use mlp
            # keypoint_pred = self.sa_module(batch_dict)

            if Model_mode != 'test':
                # past point cloud
                gt_mos_labels = batch_dict["past_mos_labels"][:, 0]
                gt_seg_labels = batch_dict["past_seg_labels"][:, 0]
                keypoint_mos_labels = gt_mos_labels[keypoint_mask]
                raw_mos_labels = batch_dict["past_raw_labels"][:, 0]

                # visual_pc(batch_dict["past_point_clouds"][keypoint_mask].squeeze(0).squeeze(0), gt_mos_labels)

                loss_mos_encoder = self.MosLoss.compute_loss(mos_pred, gt_mos_labels)
                # loss_seg_encoder = self.SegLoss.compute_loss(seg_pred, gt_seg_labels)
                # loss_mos_encoder = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)

                loss_mos_encoder += self.MosLoss.compute_loss(keypoint_pred, keypoint_mos_labels)

                # loss_sim_encoder = self.MSELoss.compute_loss(mos_pred[keypoint_mask], keypoint_pred)


                mos_pred = keypoint_pred
                gt_mos_labels = keypoint_mos_labels
                # loss_keypoint_encoder = torch.tensor([0.], device=list_batch_dict[0]["past_point_clouds"][-1].device)
                loss_raw_encoder = self.MosLoss.compute_loss(raw_pred, raw_mos_labels)


            if Model_mode == 'train':


                loss = loss + loss_mos_encoder + loss_raw_encoder


                tb_dict = {
                    'loss': loss.item(),
                    'mos_loss':loss_mos_encoder.item(),
                    'raw_loss':loss_raw_encoder.item()
                }
                train_loss_dict.append(tb_dict)  # loss results
                gt_seg_label_list.append(gt_seg_labels)  # true seg labels
                preb_seg_label_list.append(seg_pred)  # preb seg labels

                gt_mos_label_list.append(gt_mos_labels)  # true mos labels
                preb_mos_label_list.append(mos_pred)  # preb mos labels

                gt_raw_label_list.append(raw_mos_labels)  # true raw labels
                preb_raw_label_list.append(raw_pred)  # preb raw labels

            elif Model_mode == 'eval':
                val_loss = val_loss + loss_mos_encoder.item() + loss_raw_encoder.item()

                gt_seg_label_list.append(gt_seg_labels)  # true seg labels
                preb_seg_label_list.append(seg_pred)  # preb seg labels

                gt_mos_label_list.append(gt_mos_labels)  # true mos labels
                preb_mos_label_list.append(mos_pred)  # preb mos labels

                gt_raw_label_list.append(raw_mos_labels)  # true raw labels
                preb_raw_label_list.append(raw_pred)  # preb raw labels

            elif Model_mode == 'test':
                preb_mos_label_list.append(mos_pred)  # preb mos labels
                gt_mos_label_list.append(gt_mos_labels)
                preb_raw_label_list.append(raw_pred)  # preb raw labels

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
            return preb_mos_label_list, preb_raw_label_list, gt_mos_label_list