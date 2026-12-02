#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import torch
import torch.nn as nn
from geomloss import SamplesLoss
import numpy as np

# class FocalLoss(nn.Module):
#     """
#     参考 https://github.com/lonePatient/TorchBlocks
#     """
#
#     def __init__(self, gamma=2.0, alpha=1, epsilon=1.e-9, ignore_index=None):
#         super(FocalLoss, self).__init__()
#         self.gamma = gamma
#         self.alpha = alpha
#         self.epsilon = epsilon
#         self.ignore_index = ignore_index
#
#     def forward(self, input, target):
#         """
#         Args:
#             input: model's output, shape of [batch_size, num_cls]
#             target: ground truth labels, shape of [batch_size]
#         Returns:
#             shape of [batch_size]
#         """
#
#         num_labels = input.size(-1)
#         idx = target.view(-1, 1).long()
#         one_hot_key = torch.zeros(idx.size(0), num_labels, dtype=torch.float32, device=idx.device)
#         one_hot_key = one_hot_key.scatter_(1, idx, 1)
#         if self.ignore_index is not None:
#             one_hot_key[:, 0] = 0  # ignore 0 index.
#         logits = torch.softmax(input, dim=-1)
#         if isinstance(self.alpha, list):
#             self.alpha = torch.Tensor(self.alpha, device=idx.device)
#         else:
#             self.alpha = self.alpha
#         loss = -self.alpha * one_hot_key * torch.pow((1 - logits), self.gamma) * (logits + self.epsilon).log()
#         loss = loss.sum(1)
#         return loss.mean()


class FocalLoss(nn.Module):
    """
    参考 https://github.com/lonePatient/TorchBlocks
    """

    def __init__(self, gamma=2.0, alpha=1.0, epsilon=1.e-9, ignore_index=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.beta = [2.0, 5.0, 3.0, 1.0]
        self.ignore_index = ignore_index

    def forward(self, input, target):
        """
        Args:
            input: model's output, shape of [batch_size, num_cls]
            target: ground truth labels, shape of [batch_size]
        Returns:
            shape of [batch_size]
        """

        num_labels = input.size(-1)
        idx = target.view(-1, 1).long()
        one_hot_key = torch.zeros(idx.size(0), num_labels, dtype=torch.float32, device=idx.device)
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if self.ignore_index is not None:
            one_hot_key[:, 0] = 0  # ignore 0 index.
        logits = torch.softmax(input, dim=-1)
        if isinstance(self.alpha, list):
            self.alpha = torch.Tensor(self.alpha, device=idx.device)
        else:
            self.alpha = self.alpha
            # self.beta = torch.Tensor(self.beta).to(idx.device)
        loss = -self.alpha * one_hot_key * torch.pow((1 - logits), self.gamma) * (logits + self.epsilon).log()
        # loss = -self.alpha * torch.softmax(self.beta * input, dim=-1) * (logits + self.epsilon).log()
        loss = loss.sum(1)
        return loss.mean()



class SegLoss(nn.Module):
    def __init__(self, n_classes, ignore_index):
        super().__init__()
        self.n_classes = n_classes
        self.softmax = nn.Softmax(dim=1)
        self.ignore_index = ignore_index
        self.loss = nn.NLLLoss()

        weight = [0.0 if i in ignore_index else 1.0 for i in range(n_classes)]
        weight = torch.Tensor([w / sum(weight) for w in weight])
        self.loss = nn.NLLLoss(weight=weight)

        # logits = F.log_softmax(logits.view(-1,2),dim=1)#torch.Size([32768, 2])
        # mask_label = mask_label.view(-1).long()#torch.Size([32768])
        # mask_loss = F.nll_loss(logits, mask_label)#tensor(0.6361, grad_fn=<NllLossBackward>)

    def compute_loss(self, out, past_labels):
        # Get raw point wise scores
        logits = out.clone()

        # Set ignored classes to -inf to not influence softmax
        logits[:, self.ignore_index] = -float("inf")

        softmax = self.softmax(logits)
        log_softmax = torch.log(softmax.clamp(min=1e-8))

        # Prepare ground truth labels
        gt_labels = past_labels.clone()

        loss = self.loss(log_softmax, gt_labels.long())
        return loss




class MOSLoss(nn.Module):
    def __init__(self, n_classes, ignore_index):
        super().__init__()
        self.n_classes = n_classes
        self.ignore_index = ignore_index
        self.softmax = nn.Softmax(dim=1)
        weight = [0.0 if i in ignore_index else 1.0 for i in range(n_classes)]
        # weight = [0.0, 2, 8]
        weight = torch.Tensor([w / sum(weight) for w in weight])
        self.loss = nn.NLLLoss(weight=weight)

    def compute_loss(self, out, past_labels):
        # Get raw point wise scores
        logits = out.clone()

        # Set ignored classes to -inf to not influence softmax
        logits[:, self.ignore_index] = -float("inf")

        softmax = self.softmax(logits)
        log_softmax = torch.log(softmax.clamp(min=1e-8))

        # Prepare ground truth labels
        gt_labels = past_labels.clone()

        loss = self.loss(log_softmax, gt_labels.long())
        return loss


class CosDiceLoss(nn.Module):
    def __init__(self, n_classes, ignore_index):
        super().__init__()
        self.n_classes = n_classes
        self.softmax = nn.Softmax(dim=1)
        self.ignore_index = ignore_index

    def compute_loss(self, out, past_labels):
        # Get raw point wise scores
        logits = out
        softmax = self.softmax(logits)

        # Prepare ground truth labels
        N = past_labels.shape[0]
        mask = past_labels != 0
        gt_labels = torch.zeros(N, self.n_classes, device=softmax.device)
        gt_labels[mask, past_labels[mask]] = 1

        # Clone softmax to avoid inplace operation
        softmax = softmax.clone()
        softmax[:, self.ignore_index] = 0.0

        # Compute loss components
        inner = torch.sum(softmax[mask] * gt_labels[mask]) + 1e-8
        L1 = torch.sum(softmax[mask]) + torch.sum(gt_labels[mask])

        # Compute final loss
        loss = 1 - 2 * inner / (L1 + 1e-8)
        return loss



class MSELoss(nn.Module):
    def __init__(self, n_classes, ignore_index):
        super().__init__()
        self.n_classes = n_classes
        self.ignore_index = ignore_index
        self.softmax = nn.Softmax(dim=1)
        self.loss = nn.MSELoss()

    def compute_loss(self, past_preb, keypoint_preb):

        # Get raw point wise scores
        past_logits = past_preb.clone()
        keypoint_logits = keypoint_preb.clone()

        # Set ignored classes to -inf to not influence softmax
        past_logits[:, self.ignore_index] = -float("inf")
        keypoint_logits[:, self.ignore_index] = -float("inf")

        loss = self.loss(past_logits[:, -2:], keypoint_logits[:, -2:])

        return loss

        #
        # past = self.softmax(past_logits)
        # keypoint = self.softmax(keypoint_logits)
        #
        # # past = torch.log(self.softmax(past_logits).clamp(min=1e-8))
        # # keypoint = torch.log(self.softmax(keypoint_logits).clamp(min=1e-8))
        #
        # loss = self.loss(past[:, -1], keypoint[:, -1])
        #
        # return loss

if __name__ == "__main__":
    n_classes = 4
    ignore_index = 0

    focal_loss = FocalLoss()

    past_labels = torch.tensor([0, 1, 2, 3, 1, 0, 2])
    out = torch.rand(7, 4)
    loss = focal_loss(out, past_labels)