import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torch.nn as nn
import wfdb
from . import signal_processing as sproc
from . import signal_reading as sread
import torch.nn.functional as F
import pynvml
import torch.optim as optim
import time
import random
import logging

logger = logging.getLogger("root")


class SegmentTransform(object):
    def __call__(self, signal_segment):
        t_signal = signal_segment.astype(np.single)
        t_signal = torch.tensor(t_signal).unsqueeze(1)  # shape: (1024, 1)
        return t_signal  # Make sure I am a PyTorch Tensor


class PPGtoECGDataset(Dataset):

    def __init__(self, ppg_segments, ii_segments, times_segments):
        super().__init__()  # When using a subclass, remember to inherit its properties.
        self.transform = SegmentTransform()

        self.ppg_segments = ppg_segments
        self.ii_segments = ii_segments

    def __getitem__(self, index):
        ppg_seg = self.transform(self.ppg_segments[index])
        ii_seg = self.transform(self.ii_segments[index])
        return ppg_seg, ii_seg

    def __len__(self):
        return len(self.ppg_segments)  # database size


def train_test_split(
    dataset, train_ratio=0.8, batch_size=32, shuffle=False, num_workers=0
):
    dataset_length = len(dataset)
    train_size = int(round(train_ratio * dataset_length))

    if shuffle:
        shuffled_indices = torch.randperm(dataset_length)
        train_indices = shuffled_indices[:train_size]
        test_indices = shuffled_indices[train_size:]
    else:
        train_indices = range(train_size)  # First 80% (or specified ratio)
        test_indices = range(train_size, dataset_length)  # Remaining 20%

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(train_indices),
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(test_indices),
        num_workers=num_workers,
    )

    return train_loader, test_loader


class CombinedSignalLoss(nn.Module):
    def __init__(self, mae_weight=1.0, mse_weight=1.0, pcc_weight=1.0, eps=1e-8):
        super().__init__()
        self.mae_weight = mae_weight
        self.mse_weight = mse_weight
        self.pcc_weight = pcc_weight
        self.eps = eps  # Small value to avoid division by zero

    def pearson_correlation(self, x, y):
        vx = x - torch.mean(x)
        vy = y - torch.mean(y)

        # cost = torch.sum(vx*vy) / (torch.norm(vx) * torch.norm(vy))

        cost = torch.sum(vx * vy) / (
            torch.sqrt(torch.sum(vx**2) + self.eps)
            * torch.sqrt(torch.sum(vy**2) + self.eps)
        )
        return cost

    def forward(self, predictions, targets):
        # Ensure inputs are flattened for 1D signals
        pred = predictions.reshape(-1)
        targ = targets.reshape(-1)

        # Calculate individual loss components
        mae_loss = F.l1_loss(pred, targ)
        mse_loss = F.mse_loss(pred, targ)
        pcc_loss = 1 - self.pearson_correlation(
            pred, targ
        )  # We subtract from 1 since we want to maximize correlation

        # Combine losses with weights
        total_loss = (
            self.mae_weight * mae_loss
            + self.mse_weight * mse_loss
            + self.pcc_weight * pcc_loss
        )

        return total_loss


def reset_weights(model):
    for layer in model.modules():
        if hasattr(layer, "reset_parameters"):
            layer.reset_parameters()


def get_least_used_gpu():
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    use_rates = []

    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        use_rates.append((i, util))

    # Sort by free memory descending
    best_gpu = sorted(use_rates, key=lambda x: x[1])[0][0]
    pynvml.nvmlShutdown()
    return best_gpu
