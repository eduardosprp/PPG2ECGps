import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torch.nn as nn
import wfdb
import wfdb_funcs as wf
import torch.nn.functional as F
import pynvml
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import time
import random


class SegmentTransform(object):
    def __call__(self, signal_segment):
        t_signal = signal_segment.astype(np.single)
        t_signal = torch.tensor(t_signal).unsqueeze(1)      # shape: (1024, 1)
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


def train_test_split(dataset, train_ratio=0.8, batch_size=32, shuffle=False, num_workers=0):
    """
    Splits a PyTorch dataset into training and test DataLoaders **without shuffling**.
    The first `train_ratio`% of data is used for training, and the rest for testing.

    Args:
        dataset: PyTorch dataset to split.
        train_ratio: Proportion of data to use for training (e.g., 0.8 = 80% train, 20% test).
        batch_size: Batch size for both DataLoaders.
        num_workers: Number of workers for data loading.

    Returns:
        train_loader: DataLoader for training data (first `train_ratio`% of dataset)
        test_loader: DataLoader for test data (remaining data)
    """
    dataset_length = len(dataset)
    train_size = int(round(train_ratio * dataset_length))

    if shuffle:
        shuffled_indices = torch.randperm(dataset_length)
        train_indices = shuffled_indices[:train_size]
        test_indices = shuffled_indices[train_size:]
    else:
        train_indices = range(train_size)          # First 80% (or specified ratio)
        test_indices = range(train_size, dataset_length)  # Remaining 20%
    
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(train_indices),
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=SubsetRandomSampler(test_indices),
        num_workers=num_workers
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

        cost = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2) + self.eps) * torch.sqrt(torch.sum(vy ** 2) + self.eps))
        return cost
    
    def forward(self, predictions, targets):
        # Ensure inputs are flattened for 1D signals
        pred = predictions.reshape(-1)
        targ = targets.reshape(-1)
        
        # Calculate individual loss components
        mae_loss = F.l1_loss(pred, targ)
        mse_loss = F.mse_loss(pred, targ)
        pcc_loss = 1 - self.pearson_correlation(pred, targ)  # We subtract from 1 since we want to maximize correlation
        
        # Combine losses with weights
        total_loss = (
            self.mae_weight * mae_loss +
            self.mse_weight * mse_loss +
            self.pcc_weight * pcc_loss
        )
        
        return total_loss

def reset_weights(model):
    for layer in model.modules():
        if hasattr(layer, 'reset_parameters'):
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


def train_on_record(record_path, model_class, **kwargs):

    batchSize = kwargs.get("batch size", 128)
    trainTestRatio = kwargs.get("train_test_ratio", 0.8)
    numEpochs = kwargs.get("num_epochs", 3)
    stepSize = kwargs.get("step_size", 800)
    gamma = kwargs.get("gamma", 0.1)
    learningRate = kwargs.get("learning_rate", 0.001)
    device = kwargs.get(
        "device", torch.device(f"cuda:{get_least_used_gpu()}" if torch.cuda.is_available() else "cpu")
    )
    if kwargs.get("print_device", True):
        print(f"Using {device}")
    epoch_messages = kwargs.get("epoch_messages", 100)
    shuffle = kwargs.get("shuffle", False)
    lossArgs = kwargs.get(
        "loss_args", {
            "mae_weight": 1.0,
            "mse_weight": 1.0,
            "pcc_weight": 1.0,
            "eps": 1e-8,
        }
    )
    
    loss_func = CombinedSignalLoss(**lossArgs).to(device)
    model = model_class(in_channels=1, out_channels=1).to(device)
    reset_weights(model)
    optimizer = optim.Adam(model.parameters(), lr=learningRate)
    scheduler = StepLR(optimizer, step_size=stepSize, gamma=gamma)

    train_losses = []
    test_losses = []
    epoch_times = []

    ppg_full, ii_full, times_full = wf.read_record(record_path)
    ppg_segments = wf.segment_array(ppg_full)
    ii_segments = wf.segment_array(ii_full)
    times_segments = wf.segment_array(times_full)
    ranges_dict_ppg = kwargs.get("ranges_dict_ppg", None)
    ranges_dict_ii = kwargs.get("ranges_dict_ii", None)    
    
    valid_ppg_idxs = wf.filter_segments(
        ppg_segments,
        times_segments,
        ranges_dict_ppg,
        test_results=None,
        signal_type="ppg",
    )

    valid_ii_idxs = wf.filter_segments(
        ii_segments,
        times_segments,
        ranges_dict_ii,
        test_results=None,
        signal_type="ii",
    )
    
    valid_idxs = valid_ppg_idxs * valid_ii_idxs
    print(
        f"{np.count_nonzero(valid_idxs)} out of {len(ppg_segments)} segments are valid"
    )
    filtered_ppg = np.array(ppg_segments)[valid_idxs, :]
    filtered_ii = np.array(ii_segments)[valid_idxs, :]
    filtered_times =  np.array(times_segments)[valid_idxs, :]
    
    dataset = PPGtoECGDataset(filtered_ppg, filtered_ii, filtered_times)

    dl_train, dl_test = train_test_split(
        dataset, train_ratio=trainTestRatio, batch_size=batchSize, shuffle=shuffle
    )

    for epoch in range(numEpochs):
        start_time = time.time()
        
        # Training stage
        model.train()
        epoch_train_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(dl_train):
       
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_func(outputs, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            epoch_train_loss += loss.item()
                
        avg_train_loss = epoch_train_loss / len(dl_train)
        train_losses.append(avg_train_loss)
        
        # Testing stage
        model.eval()
        epoch_test_loss = 0.0
        
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(dl_test):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = loss_func(outputs, targets)
                epoch_test_loss += loss.item()
                    
        avg_test_loss = epoch_test_loss / len(dl_test)
        test_losses.append(avg_test_loss)
        
        epoch_time = time.time() - start_time
        epoch_times.append(epoch_time)
    
        if epoch % epoch_messages == 0:
            print(
                "".join(
                    [
                        f"Epoch {epoch+1:2d}/{numEpochs} | ",
                        f"Train: {avg_train_loss:.4f} | ",
                        f"Test: {avg_test_loss:.4f} | ",
                        f"LR: {scheduler.get_last_lr()[0]:.6f} | ",
                        f"Time: {time.time()-start_time:.1f}s"
                    ]
                )
            )
        # try:
        #     if (train_losses[-1] / train_losses[-2]) > 0.9 and (test_losses[-1] < 0.1):
        #         break
        # except IndexError:
        #     pass

    total_time = sum(epoch_times)
    print(
        f"Training completed in {total_time:.2f} seconds ({total_time/60:.2f} minutes)"
    )
    print(
        "".join(
            [
                f"Epoch {epoch+1:2d}/{numEpochs} | ",
                f"Train: {avg_train_loss:.4f} | ",
                f"Test: {avg_test_loss:.4f} | ",
                f"LR: {scheduler.get_last_lr()[0]:.6f}"
            ]
        )
    )
    print()

    return model, train_losses, test_losses

def train_on_all_bidmc(save_dir_path, model_class, **kwargs):

    records_list = sorted(wf.get_bidmc_records())
    device = kwargs.get(
        "device", torch.device(f"cuda:{get_least_used_gpu()}" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using {device}")

    for record_path in records_list:
        record_name = record_path.split('/')[-1]
        print(record_name)
        
        model, train_losses, test_losses = train_on_record(record_path, model_class, device=device, print_device=False, **kwargs)
        
        # RUNNING MODEL ON SEGMENTS AND SAVING
        model.eval()
        ppg_segs, ii_segs, times_segs = wf.read_record_as_segments(record_path)
        estimated_segments_list = wf.run_on_segment_list(
            ppg_segs, model, device
        )
        estimated_full = wf.stitch_segments(estimated_segments_list)
        np.save(f"{save_dir_path}/{record_name}.npy", estimated_full)
        np.savez(f"{save_dir_path}/{record_name}_losses.npz", train_losses=train_losses, test_losses=test_losses)


def train_on_all_mimic(save_dir_path, model_class, **kwargs):

    seed = kwargs.get("seed", None)
    if seed is not None:
        random.seed(seed)
        
    records_list = wf.get_mimic_records()
    random.shuffle(records_list)
    device = kwargs.get(
        "device", torch.device(f"cuda:{get_least_used_gpu()}" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using {device}")

    for record_path in records_list:
        record_name = record_path.split('/')[-1]
        print(record_name)
        
        model, train_losses, test_losses = train_on_record(record_path, model_class, device=device, print_device=False, **kwargs)
        
        # RUNNING MODEL ON SEGMENTS AND SAVING
        model.eval()
        ppg_segs, ii_segs, times_segs = wf.read_record_as_segments(record_path)
        estimated_segments_list = wf.run_on_segment_list(
            ppg_segs, model, device
        )
        estimated_full = wf.stitch_segments(estimated_segments_list)
        np.save(f"{save_dir_path}/{record_name}.npy", estimated_full)
        np.savez(
            f"{save_dir_path}/{record_name}_losses.npz", train_losses=train_losses, test_losses=test_losses
        )