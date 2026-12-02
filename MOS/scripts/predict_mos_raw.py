#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.
import time

from pytorch_lightning import Trainer
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import os
import sys

sys.path.append('.')

import copy
import numpy as np
from pathlib import Path
import argparse

import yaml

import models.models as models
from dataloader.utils import load_poses, load_calib, load_files
from models.metrics import MOSMetrics


class DemoDataset(Dataset):
    """Dataset class for point cloud prediction"""

    def __init__(self, cfg, split):
        """Read parameters and scan data

        Args:
            cfg (dict): Config parameters
            split (str): Data split

        Raises:
            Exception: [description]
        """
        self.cfg = cfg
        # self.root_dir = os.environ.get("DATA")

        # Pose information
        self.transform = self.cfg["DATA"]["TRANSFORM"]
        self.poses = {}
        self.filename_poses = self.cfg["DATA"]["POSES"]

        self.scan_dir = self.cfg["DATA"]["SCAN_PATH"]
        self.scan_dir2 = self.cfg["DATA"].get("SCAN_PATH2", self.scan_dir)
        self.scan_raw = self.cfg["DATA"]["SCAN_RAW"]

        self.height = self.cfg["DATA"]["VOXEL_HEIGHT"]

        # Semantic information
        self.semantic_config = yaml.safe_load(open(cfg["DATA"]["SEMANTIC_CONFIG_FILE"]))

        self.n_past_steps = self.cfg["MODEL"]["N_PAST_STEPS"]

        self.split = split
        if self.split == "train":
            self.training = True
            self.sequences = self.cfg["DATA"]["SPLIT"]["TRAIN"]
        elif self.split == "val":
            self.training = False
            self.sequences = self.cfg["DATA"]["SPLIT"]["VAL"]
        elif self.split == "test":
            self.training = False
            self.sequences = self.cfg["DATA"]["SPLIT"]["TEST"]
        else:
            raise Exception("Split must be train/val/test")


        self.point_cloud_range = np.array(self.cfg["DATA"]["POINT_CLOUD_RANGE"],dtype=np.float32)

        # Check if data and prediction frequency matches
        self.dt_pred = self.cfg["MODEL"]["DELTA_T_PREDICTION"]
        self.dt_data = self.cfg["DATA"]["DELTA_T_DATA"]
        assert (
            self.dt_pred >= self.dt_data
        ), "DELTA_T_PREDICTION needs to be larger than DELTA_T_DATA!"
        assert np.isclose(
            self.dt_pred / self.dt_data, round(self.dt_pred / self.dt_data), atol=1e-5
        ), "DELTA_T_PREDICTION needs to be a multiple of DELTA_T_DATA!"
        self.skip = round(self.dt_pred / self.dt_data)

        self.augment = self.cfg["TRAIN"]["AUGMENTATION"] and split == "train"

        # Create a dict filenames that maps from a sequence number to a list of files in the dataset
        self.filenames = {}
        self.filenames2 = {}
        self.filenames_raw = {}

        # Create a dict idx_mapper that maps from a dataset idx to a sequence number and the index of the current scan
        self.dataset_size = 0
        self.idx_mapper = {}
        idx = 0
        for seq in self.sequences:
            seqstr = "{0:02d}".format(int(seq))
            path_to_seq = os.path.join(self.scan_dir, seqstr)
            path2_to_seq = os.path.join(self.scan_dir2, seqstr)
            raw_to_seq = os.path.join(self.scan_raw, seqstr)

            sparse_path = os.path.join(path_to_seq, "velodyne")
            sparse_path2 = os.path.join(path2_to_seq, "velodyne")
            raw_path = os.path.join(raw_to_seq, "velodyne")

            self.filenames[seq] = load_files(sparse_path)
            self.filenames2[seq] = load_files(sparse_path2)
            self.filenames_raw[seq] = load_files(raw_path)

            if self.transform:
                self.poses[seq] = self.read_poses(path_to_seq)
                assert len(self.poses[seq]) == len(self.filenames[seq])
            else:
                self.poses[seq] = []

            # Get number of sequences based on number of past steps
            n_samples_sequence = max(
                0, len(self.filenames[seq]) - self.skip * (self.n_past_steps - 1)
            )

            # Add to idx mapping
            for sample_idx in range(n_samples_sequence):
                scan_idx = self.skip * (self.n_past_steps - 1) + sample_idx
                self.idx_mapper[idx] = (seq, scan_idx)
                idx += 1
            self.dataset_size += n_samples_sequence



    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        """Load point clouds and get sequence

        Args:
            idx (int): Sample index

        Returns:
            item: Dataset dictionary item
        """
        seq, scan_idx = self.idx_mapper[idx]

        # Load past point clouds
        from_idx = scan_idx - self.skip * (self.n_past_steps - 1)
        to_idx = scan_idx + 1
        past_indices = list(range(from_idx, to_idx, self.skip))
        past_files = self.filenames[seq][from_idx : to_idx : self.skip]
        past_files2 = self.filenames2[seq][from_idx: to_idx: self.skip]

        list_past_point_clouds = []
        list_past_seg_labels = []
        list_past_mos_labels = []
        for i, (file, file2) in enumerate(zip(past_files, past_files2)):
            data_array = self.read_point_cloud(file, file2)
            list_past_point_clouds.append(data_array[0])
            list_past_seg_labels.append(data_array[1])
            list_past_mos_labels.append(data_array[2])


        for i, pcd in enumerate(list_past_point_clouds):
            # Transform to current viewpoint
            if self.transform:
                from_pose = self.poses[seq][past_indices[i]]
                to_pose = self.poses[seq][past_indices[-1]]
                pcd = self.transform_point_cloud(pcd, from_pose, to_pose)

            time_index = i - self.n_past_steps + 1
            timestamp = round(time_index * self.dt_pred, 3)
            list_past_point_clouds[i] = self.timestamp_tensor(torch.tensor(pcd, dtype=torch.float32), timestamp)

        past_point_clouds = torch.cat(list_past_point_clouds, dim=0)
        past_seg_labels = torch.cat(list_past_seg_labels, dim=0)
        past_mos_labels = torch.cat(list_past_mos_labels, dim=0)

        # Load past raw point clouds
        past_raw_files = self.filenames_raw[seq][past_indices[-1]]
        list_past_raw_point_clouds = [self.read_raw_point_cloud(past_raw_files)]
        for i, pcd in enumerate(list_past_raw_point_clouds):
            time_index = self.cfg["DATA"].get("RAW_TIME_INDEX", 1)
            timestamp = round(time_index * self.dt_pred, 3)
            list_past_raw_point_clouds[i] = self.timestamp_tensor(torch.tensor(pcd, dtype=torch.float32), timestamp)

        past_raw_point_clouds = torch.cat(list_past_raw_point_clouds, dim=0)

        # Load past raw labels
        label_raw_files = os.path.join(self.scan_raw, str(seq).zfill(2), "labels", str(past_indices[-1]).zfill(6) + ".label")

        list_past_raw_labels = [self.read_raw_labels(label_raw_files)]
        past_raw_labels = torch.cat(list_past_raw_labels, dim=0)

        list_past_raw_labels_seg = [self.read_raw_labels_seg(label_raw_files)]
        past_raw_labels_seg = torch.cat(list_past_raw_labels_seg, dim=0)


        assert past_point_clouds.shape[0] == past_seg_labels.shape[0]
        assert past_point_clouds.shape[0] == past_mos_labels.shape[0]
        assert past_raw_point_clouds.shape[0] == past_raw_labels.shape[0]
        assert past_raw_point_clouds.shape[0] == past_raw_labels_seg.shape[0]


        meta = (seq,scan_idx,past_files)
        data_dict = {
            "meta":meta,
            "past_point_clouds":past_point_clouds,
            "past_raw_point_clouds": past_raw_point_clouds,
            "past_seg_labels":past_seg_labels,
            "past_mos_labels":past_mos_labels,
            "past_raw_labels": past_raw_labels,
            "past_raw_labels_seg": past_raw_labels_seg,
            "batch_size_npast":self.n_past_steps,
        }

        return data_dict

    def transform_point_cloud(self, past_point_clouds, from_pose, to_pose):
        transformation = np.linalg.inv(to_pose) @ from_pose
        NP = past_point_clouds.shape[0]
        xyz1 = np.hstack([past_point_clouds, np.ones((NP, 1))]).T
        past_point_clouds = (transformation @ xyz1).T[:, :3]
        return past_point_clouds

    def read_point_cloud(self, filename, filename2):
        """Load point clouds from .bin file"""
        #################### for filename
        point_cloud = np.fromfile(filename, dtype=np.float32)
        point_cloud = point_cloud.reshape((-1, 4))
        labels = point_cloud[:, -1]
        point_cloud = point_cloud[:, :3]

        map_seg_labels = copy.deepcopy(labels)
        for k, v in self.semantic_config["segment_map"].items():
            map_seg_labels[labels == k] = v
        seg_labels = torch.Tensor(map_seg_labels.astype(np.float32)).long()
        seg_labels = seg_labels.reshape((-1, 1))


        map_mos_labels = copy.deepcopy(labels)
        for k, v in self.semantic_config["learning_map"].items():
            map_mos_labels[labels == k] = v
        mos_labels = torch.Tensor(map_mos_labels.astype(np.float32)).long()
        mos_labels = mos_labels.reshape((-1, 1))

        # #################### for filename2
        # point_cloud2 = np.fromfile(filename2, dtype=np.float32)
        # point_cloud2 = point_cloud2.reshape((-1, 4))
        # labels2 = point_cloud2[:, -1]
        # point_cloud2 = point_cloud2[:, :3]
        #
        # map_seg_labels2 = copy.deepcopy(labels2)
        # for k, v in self.semantic_config["segment_map"].items():
        #     map_seg_labels2[labels2 == k] = v
        # seg_labels2 = torch.Tensor(map_seg_labels2.astype(np.float32)).long()
        # seg_labels2 = seg_labels2.reshape((-1, 1))
        #
        #
        # map_mos_labels2 = copy.deepcopy(labels2)
        # for k, v in self.semantic_config["learning_map"].items():
        #     map_mos_labels2[labels2 == k] = v
        # mos_labels2 = torch.Tensor(map_mos_labels2.astype(np.float32)).long()
        # mos_labels2 = mos_labels2.reshape((-1, 1))
        #
        # ############## combine
        # point_cloud = np.concatenate((point_cloud, point_cloud2), axis=0)
        # seg_labels = torch.cat((seg_labels, seg_labels2), dim=0)
        # mos_labels = torch.cat((mos_labels, mos_labels2), dim=0)

        # add height
        point_cloud[:, -1] += self.height

        return [point_cloud, seg_labels, mos_labels]

    def read_raw_point_cloud(self, filename):
        """Load point clouds from .bin file"""
        point_cloud = np.fromfile(filename, dtype=np.float32)
        # point_cloud = torch.tensor(point_cloud.reshape((-1, 4)))
        point_cloud = point_cloud.reshape((-1, 4))
        point_cloud = point_cloud[:, :3]
        return point_cloud

    def read_raw_labels(self, filename):
        """Load moving object labels from .label file"""
        if os.path.isfile(filename):
            labels = np.fromfile(filename, dtype=np.uint32)
            labels = labels.reshape((-1))
            labels = labels & 0xFFFF  # Mask semantics in lower half
            mapped_labels = copy.deepcopy(labels)
            for k, v in self.semantic_config["learning_map"].items():
                mapped_labels[labels == k] = v
            selected_labels = torch.Tensor(mapped_labels.astype(np.float32)).long()
            selected_labels = selected_labels.reshape((-1, 1))
            return selected_labels
        else:
            return torch.Tensor(1, 1).long()

    def read_raw_labels_seg(self, filename):
        """Load moving object labels from .label file"""
        if os.path.isfile(filename):
            labels = np.fromfile(filename, dtype=np.uint32)
            labels = labels.reshape((-1))
            labels = labels & 0xFFFF  # Mask semantics in lower half
            mapped_labels = copy.deepcopy(labels)
            for k, v in self.semantic_config["segment_map"].items():
                mapped_labels[labels == k] = v
            selected_labels = torch.Tensor(mapped_labels.astype(np.float32)).long()
            selected_labels = selected_labels.reshape((-1, 1))
            return selected_labels
        else:
            return torch.Tensor(1, 1).long()

    @staticmethod
    def timestamp_tensor(tensor, time):
        """Add time as additional column to tensor"""
        n_points = tensor.shape[0]
        time = time * torch.ones((n_points, 1))
        timestamped_tensor = torch.hstack([tensor, time])
        return timestamped_tensor

    def read_poses(self, path_to_seq):
        pose_file = os.path.join(path_to_seq, self.filename_poses)
        calib_file = os.path.join(path_to_seq, "calib.txt")
        poses = np.array(load_poses(pose_file))
        inv_frame0 = np.linalg.inv(poses[0])

        # load calibrations
        T_cam_velo = load_calib(calib_file)
        T_cam_velo = np.asarray(T_cam_velo).reshape((4, 4))
        T_velo_cam = np.linalg.inv(T_cam_velo)

        # convert kitti poses from camera coord to LiDAR coord
        new_poses = []
        for pose in poses:
            new_poses.append(T_velo_cam.dot(inv_frame0).dot(pose).dot(T_cam_velo))
        poses = np.array(new_poses)
        return poses

    @staticmethod
    def collate_batch_test(batch):
        list_data_dict = [item for item in batch]
        return list_data_dict

def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                        help='specify the config for demo')
    parser.add_argument('--weights', type=str,
                        default='weights/dasc_mos.ckpt',
                        help='specify the pretrained model')
    parser.add_argument('--split', choices=('valid', 'test'), default='valid')
    parser.add_argument('--ext', type=str, default='.bin', help='specify the extension of your point cloud data file')
    args = parser.parse_args()

    return args


def to_original_labels(labels, semantic_config):
    original_labels = copy.deepcopy(labels)
    for k, v in semantic_config["learning_map_inv"].items():
        original_labels[labels == k] = v
    return original_labels



def get_step_confusion_matrix(out, past_labels, ClassificationMetrics):
    confusion_matrix = ClassificationMetrics.compute_confusion_matrix(
        out, past_labels
    )
    return confusion_matrix


def main():
    args = parse_config()
    cfg = yaml.safe_load(open(args.config))
    split = args.split

    cfg["TRAIN"]["BATCH_SIZE"] = 1

    sequences = cfg["DATA"]["SPLIT"]["VAL" if split == "valid" else "TEST"]

    id = cfg["EXPERIMENT"]["ID"]

    n_past_origin = cfg["MODEL"]["N_PAST_STEPS"]
    n_delta_prediction = cfg["MODEL"]["DELTA_T_PREDICTION"]

    semantic_config = yaml.safe_load(open(cfg["DATA"]["SEMANTIC_CONFIG_FILE"]))
    n_mos_classes = len(semantic_config["learning_map_inv"])
    ignore_index = [
        key for key, ignore in semantic_config["learning_ignore"].items() if ignore
    ]
    Metrics = MOSMetrics(n_mos_classes, ignore_index)
    agg_confusion_matrix = torch.zeros(n_mos_classes, n_mos_classes)

    model = models.SegMOSNet(cfg)
    # print('Load weights {}.'.format(weights))
    # #------------------------------------------------------#
    # #   根据预训练权重的Key和模型的Key进行加载
    # #------------------------------------------------------#
    model_dict = model.state_dict()
    pretrained_dict = torch.load(args.weights, map_location='cpu')['state_dict']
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

    start_time = time.time()
    for seq_idx in sequences:
        print("-----------Sequences ", seq_idx, "  ----------")
        cfg["DATA"]["SPLIT"]["TEST"] = [seq_idx]
        print("-----------Predict the first ", cfg["MODEL"]["N_PAST_STEPS"], " point clouds----------")
        for i in tqdm(range(0, int(cfg["MODEL"]["N_PAST_STEPS"] * cfg["MODEL"][
            "DELTA_T_PREDICTION"] * 10))):  # infer the N first scans of the sequences
            cfg["MODEL"]["N_PAST_STEPS"] = i + 1
            cfg["MODEL"]["DELTA_T_PREDICTION"] = 0.1
            demo_dataset = DemoDataset(cfg, split="test")
            demo_loader = DataLoader(
                dataset=demo_dataset,
                batch_size=cfg["TRAIN"]["BATCH_SIZE"],
                collate_fn=demo_dataset.collate_batch_test,
                shuffle=False,
                num_workers=cfg["DATA"]["NUM_WORKER"],
                pin_memory=True,
                drop_last=False,
                timeout=0,
            )
            semantic_config = yaml.safe_load(open(cfg["DATA"]["SEMANTIC_CONFIG_FILE"]))
            ignore_index = [
                key for key, ignore in semantic_config["learning_ignore"].items() if ignore
            ]
            model.cuda()
            model.eval()
            with ((torch.no_grad())):
                Model_mode = 'test_raw'
                for batch_idx, data_dict in enumerate(demo_loader):
                    path_list = []
                    for data in data_dict:
                        seq, idx, past_files = data['meta']
                        path_list.append(past_files[-1])
                        if data.get('past_point_clouds') != None:
                            data["past_point_clouds"] = data["past_point_clouds"].cuda()
                        if data.get('past_mos_labels') != None:
                            data["past_mos_labels"] = data["past_mos_labels"].cuda()
                        if data.get('past_seg_labels') != None:
                            data["past_seg_labels"] = data["past_seg_labels"].cuda()
                        if data.get('past_raw_point_clouds') != None:
                            data["past_raw_point_clouds"] = data["past_raw_point_clouds"].cuda()
                        if data.get('past_raw_labels') != None:
                            data["past_raw_labels"] = data["past_raw_labels"].cuda()
                        if data.get('past_raw_labels_seg') != None:
                            data["past_raw_labels_seg"] = data["past_raw_labels_seg"].cuda()

                    path_mos = os.path.join("preb_out_raw", id, "mos_preb", "sequences", str(seq).zfill(2), "predictions")
                    path_mos_confidence = os.path.join("preb_out_raw", id, "confidence", "sequences", str(seq).zfill(2),
                                                       "predictions")
                    path_seg = os.path.join("preb_out_raw", id, "seg_preb", "sequences", str(seq).zfill(2), "predictions")

                    os.makedirs(path_mos, exist_ok=True)
                    os.makedirs(path_mos_confidence, exist_ok=True)
                    os.makedirs(path_seg, exist_ok=True)

                    # 前向推理
                    _, preb_mos_label_list, preb_seg_label_list = model.forward(data_dict, Model_mode)

                    for file_idx in range(len(path_list)):
                        file_name_mos = os.path.join(path_mos, str(path_list[file_idx])[-10:-4] + ".label")
                        file_name_seg = os.path.join(path_seg, str(path_list[file_idx])[-10:-4] + ".label")
                        file_name_moving = os.path.join(path_mos_confidence, str(path_list[file_idx])[-10:-4] + ".npy")

                        mos_label = preb_mos_label_list[file_idx].cpu().numpy()
                        mos_label[:, ignore_index] = -float("inf")

                        seg_label = preb_seg_label_list[file_idx].cpu().numpy()
                        seg_label[:, ignore_index] = -float("inf")

                        mos_label_tensor = torch.from_numpy(mos_label)
                        pred_softmax = F.softmax(mos_label_tensor, dim=1)

                        seg_label_tensor = torch.from_numpy(seg_label)
                        seg_softmax = F.softmax(seg_label_tensor, dim=1)

                        # =========================================
                        pred_softmax_cpu = pred_softmax.detach().cpu().numpy()
                        moving_confidence = pred_softmax_cpu[:, 1:]
                        moving_confidence_label = moving_confidence
                        np.save(file_name_moving, moving_confidence_label)
                        # =======================================
                        pred_labels = torch.argmax(pred_softmax, axis=1).long()  #
                        preb_mos_label = pred_labels.cpu().numpy()
                        preb_mos_label = to_original_labels(preb_mos_label, semantic_config)
                        preb_mos_label = preb_mos_label.reshape((-1)).astype(np.int32)

                        seg_labels = torch.argmax(seg_softmax, axis=1).long()  #
                        preb_seg_label = seg_labels.cpu().numpy()
                        preb_seg_label = preb_seg_label.reshape((-1)).astype(np.int32)

                        preb_mos_label.tofile(file_name_mos)
                        preb_seg_label.tofile(file_name_seg)

                    torch.cuda.empty_cache()
                    break


        # except the N first scans
        cfg["MODEL"]["N_PAST_STEPS"] = n_past_origin
        cfg["MODEL"]["DELTA_T_PREDICTION"] = n_delta_prediction
        demo_dataset = DemoDataset(cfg, split="test")
        demo_loader = DataLoader(
            dataset=demo_dataset,
            batch_size=cfg["TRAIN"]["BATCH_SIZE"],
            collate_fn=demo_dataset.collate_batch_test,
            shuffle=False,
            num_workers=cfg["DATA"]["NUM_WORKER"],
            pin_memory=True,
            drop_last=False,
            timeout=0,
        )
        # logger.info(f'Total number of samples: \t{len(demo_dataset)}')

        semantic_config = yaml.safe_load(open(cfg["DATA"]["SEMANTIC_CONFIG_FILE"]))
        ignore_index = [
            key for key, ignore in semantic_config["learning_ignore"].items() if ignore
        ]
        model.cuda()
        model.eval()
        with torch.no_grad():
            Model_mode = 'test_raw'
            for batch_idx, data_dict in enumerate(tqdm(demo_loader)):
                path_list = []
                for data in data_dict:
                    seq, idx, past_files = data['meta']
                    path_list.append(past_files[-1])
                    if data.get('past_point_clouds') != None:
                        data["past_point_clouds"] = data["past_point_clouds"].cuda()
                    if data.get('past_mos_labels') != None:
                        data["past_mos_labels"] = data["past_mos_labels"].cuda()
                    if data.get('past_seg_labels') != None:
                        data["past_seg_labels"] = data["past_seg_labels"].cuda()
                    if data.get('past_raw_point_clouds') != None:
                        data["past_raw_point_clouds"] = data["past_raw_point_clouds"].cuda()
                    if data.get('past_raw_labels') != None:
                        data["past_raw_labels"] = data["past_raw_labels"].cuda()
                    if data.get('past_raw_labels_seg') != None:
                        data["past_raw_labels_seg"] = data["past_raw_labels_seg"].cuda()

                path_mos = os.path.join("preb_out_raw", id, "mos_preb", "sequences", str(seq).zfill(2), "predictions")
                path_mos_confidence = os.path.join("preb_out_raw", id, "confidence", "sequences", str(seq).zfill(2),
                                                   "predictions")
                path_seg = os.path.join("preb_out_raw", id, "seg_preb", "sequences", str(seq).zfill(2), "predictions")

                os.makedirs(path_mos, exist_ok=True)
                os.makedirs(path_mos_confidence, exist_ok=True)
                os.makedirs(path_seg, exist_ok=True)

                # 前向推理
                _, preb_mos_label_list, preb_seg_label_list = model.forward(data_dict, Model_mode)

                for file_idx in range(len(path_list)):
                    file_name_mos = os.path.join(path_mos, str(path_list[file_idx])[-10:-4] + ".label")
                    file_name_seg = os.path.join(path_seg, str(path_list[file_idx])[-10:-4] + ".label")
                    file_name_moving = os.path.join(path_mos_confidence, str(path_list[file_idx])[-10:-4] + ".npy")

                    mos_label = preb_mos_label_list[file_idx].cpu().numpy()
                    mos_label[:, ignore_index] = -float("inf")

                    seg_label = preb_seg_label_list[file_idx].cpu().numpy()
                    seg_label[:, ignore_index] = -float("inf")

                    mos_label_tensor = torch.from_numpy(mos_label)
                    pred_softmax = F.softmax(mos_label_tensor, dim=1)

                    seg_label_tensor = torch.from_numpy(seg_label)
                    seg_softmax = F.softmax(seg_label_tensor, dim=1)

                    # =========================================
                    pred_softmax_cpu = pred_softmax.detach().cpu().numpy()
                    moving_confidence = pred_softmax_cpu[:, 1:]
                    moving_confidence_label = moving_confidence
                    np.save(file_name_moving, moving_confidence_label)
                    # =======================================
                    pred_labels = torch.argmax(pred_softmax, axis=1).long()  #
                    preb_mos_label = pred_labels.cpu().numpy()
                    preb_mos_label = to_original_labels(preb_mos_label, semantic_config)
                    preb_mos_label = preb_mos_label.reshape((-1)).astype(np.int32)

                    seg_labels = torch.argmax(seg_softmax, axis=1).long()  #
                    preb_seg_label = seg_labels.cpu().numpy()
                    preb_seg_label = preb_seg_label.reshape((-1)).astype(np.int32)

                    preb_mos_label.tofile(file_name_mos)
                    preb_seg_label.tofile(file_name_seg)

                torch.cuda.empty_cache()

    end_time = time.time()
    print(f"Total infer time: {end_time - start_time}")

if __name__ == "__main__":
    main()
