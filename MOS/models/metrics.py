#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.


import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentMetrics(nn.Module):
    def __init__(self, n_classes, ignore_index):
        super().__init__()
        self.n_classes = n_classes
        self.ignore_index = ignore_index

    def compute_confusion_matrix(self, pred_logits: torch.Tensor, gt_labels: torch.Tensor):
        # Set ignored classes to -inf to not influence softmax
        pred_logits[:, self.ignore_index] = -float("inf")

        pred_softmax = F.softmax(pred_logits, dim=1)
        pred_labels = torch.argmax(pred_softmax, axis=1).long()
        gt_labels = gt_labels.long()

        idxs = torch.stack([pred_labels, gt_labels], dim=0)
        ones = torch.ones((idxs.shape[-1])).type_as(gt_labels)
        confusion_matrix = torch.zeros(self.n_classes, self.n_classes).type_as(gt_labels)
        confusion_matrix = confusion_matrix.index_put_(tuple(idxs), ones, accumulate=True)
        return confusion_matrix

    def getStats(self, confusion_matrix):
        ignore_mask = torch.Tensor(self.ignore_index).long()
        confusion_matrix[:, ignore_mask] = 0

        tp = confusion_matrix.diag()
        fp = confusion_matrix.sum(dim=1) - tp
        fn = confusion_matrix.sum(dim=0) - tp
        return tp, fp, fn

    def getIoU(self, confusion_matrix):
        tp, fp, fn = self.getStats(confusion_matrix)
        intersection = tp
        union = tp + fp + fn + 1e-15
        iou = intersection / union
        return iou

    def getacc(self, confusion_matrix):
        tp, fp, fn = self.getStats(confusion_matrix)
        total_tp = tp.sum()
        total = tp.sum() + fp.sum() + 1e-15
        acc_mean = total_tp / total
        return acc_mean


class MOSMetrics(nn.Module):
    def __init__(self, n_classes, ignore_index):
        super().__init__()
        self.n_classes = n_classes
        self.ignore_index = ignore_index

    def compute_confusion_matrix(self, pred_logits: torch.Tensor, gt_labels: torch.Tensor):
        # Set ignored classes to -inf to not influence softmax
        pred_logits[:, self.ignore_index] = -float("inf")

        pred_softmax = F.softmax(pred_logits, dim=1)
        pred_labels = torch.argmax(pred_softmax, axis=1).long()
        gt_labels = gt_labels.long()

        idxs = torch.stack([pred_labels, gt_labels], dim=0)
        ones = torch.ones((idxs.shape[-1])).type_as(gt_labels)
        confusion_matrix = torch.zeros(self.n_classes, self.n_classes).type_as(gt_labels)
        confusion_matrix = confusion_matrix.index_put_(tuple(idxs), ones, accumulate=True)
        return confusion_matrix

    def getStats(self, confusion_matrix):
        ignore_mask = torch.Tensor(self.ignore_index).long()
        confusion_matrix[:, ignore_mask] = 0

        tp = confusion_matrix.diag()
        fp = confusion_matrix.sum(dim=1) - tp
        fn = confusion_matrix.sum(dim=0) - tp
        return tp, fp, fn

    def getIoU(self, confusion_matrix):
        tp, fp, fn = self.getStats(confusion_matrix)
        intersection = tp
        union = tp + fp + fn + 1e-15
        iou = intersection / union
        return iou

    def getacc(self, confusion_matrix):
        tp, fp, fn = self.getStats(confusion_matrix)
        total_tp = tp.sum()
        total = tp.sum() + fp.sum() + 1e-15
        acc_mean = total_tp / total
        return acc_mean



class MulMetrics:
    def __init__(self):
        super().__init__()

    def compute_mul_matrix(self, segTensor, mosTensor):
        device = mosTensor.device

        # compute segTensor max idx
        max_indices = torch.argmax(segTensor, dim=1)

        # create weight matrix
        mulTensor = torch.ones_like(mosTensor, device=device)
        weight = torch.tensor([[0.5, 0.5], [0.3, 0.7], [0.1, 0.9], [0.2, 0.8]], device=device)
        mulTensor[:, 1] = weight[max_indices, 0]
        mulTensor[:, 2] = weight[max_indices, 1]

        # mul mosTensor
        newTensor = mosTensor.clone()
        newTensor = mulTensor * newTensor
        mosTensor[:, 1] = torch.min(newTensor[:, 1], mosTensor[:, 1])
        mosTensor[:, 2] = torch.max(newTensor[:, 2], mosTensor[:, 2])

        return segTensor, mosTensor