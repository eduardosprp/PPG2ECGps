from . import model_classes as mc
from . import signal_reading as sread
from . import signal_processing as sproc
from .log_config import setup_logger
import time
from torch.optim.lr_scheduler import StepLR
import torch.optim as optim
import numpy as np
import torch
from random import shuffle
import os
import argparse
import logging

logger = logging.getLogger("root")


def prepare_for_eval(tensor):
    return tensor.view(1, 1024, 1)


def tensor_to_array(tensor):
    array = tensor.detach().cpu().numpy().squeeze()
    return array


def array_to_tensor(array):
    t_signal = array.astype(np.single)
    t_signal = torch.tensor(t_signal).unsqueeze(1)
    return t_signal


def parse_args():
    parser = argparse.ArgumentParser(description="Train model on records.")
    default_device = (
        f"cuda:{mc.get_least_used_gpu()}" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help=f"Device to use (e.g., 'cuda:0', 'cpu'). Default: {default_device}",
    )
    return parser.parse_args()


def run_on_segment(ppg_segment, model, device=None):
    ppg_segment = array_to_tensor(ppg_segment)
    ppg_segment = prepare_for_eval(ppg_segment)
    if device is not None:
        ppg_segment = ppg_segment.to(device)
    ii_segment = model(ppg_segment)
    return ii_segment


def run_on_segment_list(ppg_segments, model, device=None):
    ii_segments = []
    for i, segment in enumerate(ppg_segments):
        ii_segment = run_on_segment(segment, model, device)
        ii_segments.append(tensor_to_array(ii_segment))
    return ii_segments


def save_records_list(records_list, save_path):
    with open(save_path, "w") as f:
        for item in records_list:
            f.write(f"{item}\n")


def save_records_list(save_path, records_list):
    with open(save_path, "w") as f:
        for item in records_list:
            f.write(f"{item}\n")


def load_records_list(records_path):
    with open(records_path, "r") as f:
        loaded_list = [line.strip() for line in f.readlines()]
    return loaded_list


def prepare_data(
    record_path,
    resample=False,
    ranges_dict_ppg=None,
    ranges_dict_ii=None,
    min_segments=100,
):
    """
    Read, segment, and filter PPG and ECG (II) signals from a record.
    """
    ppg_full, ii_full, times_full = sread.read_record(record_path, resample)
    ppg_segs_list = sread.segment_array(ppg_full)
    ii_segs_list = sread.segment_array(ii_full)
    times_segs_list = sread.segment_array(times_full)

    default_ranges = {
        "skew": (0.0, 1.0),
        "power_ratio": (0.10, 1),
        "kurtosis": (0.0, 1.0),
        "flat_num": 15,
        "sat_num": 6,
        "percentiles": True,
    }

    ranges_dict_ppg = ranges_dict_ppg or default_ranges
    ranges_dict_ii = ranges_dict_ii or default_ranges

    # Test and filter PPG
    ppg_test_results = sproc.test_segments(
        ppg_segs_list,
        times_segs_list,
        sat_num=ranges_dict_ppg["sat_num"],
        flat_num=ranges_dict_ppg["flat_num"],
        signal_type="ppg",
    )
    valid_ppg_mask = sproc.filter_segments(
        ppg_segs_list,
        times_segs_list,
        ranges_dict=ranges_dict_ppg,
        test_results=ppg_test_results,
        signal_type="ppg",
    )

    # Test and filter ECG II
    ii_test_results = sproc.test_segments(
        ii_segs_list,
        times_segs_list,
        sat_num=ranges_dict_ii["sat_num"],
        flat_num=ranges_dict_ii["flat_num"],
        signal_type="ii",
    )
    valid_ii_mask = sproc.filter_segments(
        ii_segs_list,
        times_segs_list,
        ranges_dict=ranges_dict_ii,
        test_results=ii_test_results,
        signal_type="ii",
    )

    # Boolean AND (masks always same shape)
    valid_mask = valid_ppg_mask & valid_ii_mask
    valid_count = np.count_nonzero(valid_mask)
    if valid_count < min_segments:
        raise RuntimeError(
            f"Only {valid_count} valid segments (minimum required: {min_segments})"
        )

    logger.info(f"{valid_count} out of {len(valid_ppg_mask)} total segments are valid.")

    filtered_ppg = np.array(ppg_segs_list)[valid_mask, :]
    filtered_ii = np.array(ii_segs_list)[valid_mask, :]
    filtered_times = np.array(times_segs_list)[valid_mask, :]

    return filtered_ppg, filtered_ii, filtered_times, valid_mask


def setup_model(
    model_class,
    learning_rate=0.001,
    gamma=0.1,
    step_size=800,
    loss_args=None,
    device=None,
):
    """
    Initialize model, loss, optimizer, scheduler, and device.
    """
    if step_size <= 0:
        raise ValueError("step_size must be > 0")

    if device is None:
        device = torch.device(
            f"cuda:{mc.get_least_used_gpu()}" if torch.cuda.is_available() else "cpu"
        )

    logger.info(f"Using device: {device}")

    loss_args = loss_args or {
        "mae_weight": 1.0,
        "mse_weight": 1.0,
        "pcc_weight": 1.0,
        "eps": 1e-8,
    }
    loss_func = mc.CombinedSignalLoss(**loss_args).to(device)

    model = model_class(in_channels=1, out_channels=1).to(device)
    mc.reset_weights(model)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    lr_lambda = lambda step: gamma ** (step / step_size)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    return model, loss_func, optimizer, scheduler, device


def train_on_record(
    record_path,
    model_class,
    resample=False,
    ranges_dict_ppg=None,
    ranges_dict_ii=None,
    min_segments=100,
    batch_size=128,
    train_test_ratio=0.8,
    num_epochs=100,
    step_size=800,
    gamma=0.1,
    learning_rate=0.001,
    device=None,
    epoch_messages=5,
    shuffle=False,
    loss_args=None,
    max_loss_ratio=0.99,
    check_after_epoch=250,
):
    """
    Full pipeline: filter segments and train a PPG-to-ECG model.
    """
    # 1. Data preparation
    filtered_ppg, filtered_ii, filtered_times, valid_mask = prepare_data(
        record_path,
        resample=resample,
        ranges_dict_ppg=ranges_dict_ppg,
        ranges_dict_ii=ranges_dict_ii,
        min_segments=min_segments,
    )

    # 2. Model setup
    model, loss_func, optimizer, scheduler, device = setup_model(
        model_class,
        learning_rate=learning_rate,
        gamma=gamma,
        step_size=step_size,
        loss_args=loss_args,
        device=device,
    )

    # 3. Training loop
    dataset = mc.PPGtoECGDataset(filtered_ppg, filtered_ii, filtered_times)
    dl_train, dl_test = mc.train_test_split(
        dataset, train_ratio=train_test_ratio, batch_size=batch_size, shuffle=shuffle
    )

    train_losses, test_losses, epoch_times = [], [], []

    for epoch in range(num_epochs):
        start_time = time.time()

        # Training
        model.train()
        epoch_train_loss = 0.0
        for inputs, targets in dl_train:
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

        # Validation
        model.eval()
        epoch_test_loss = 0.0
        with torch.no_grad():
            for inputs, targets in dl_test:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = loss_func(outputs, targets)
                epoch_test_loss += loss.item()

        avg_test_loss = epoch_test_loss / len(dl_test)
        test_losses.append(avg_test_loss)

        # Timing
        epoch_time = time.time() - start_time
        epoch_times.append(epoch_time)

        # Logging
        if epoch % epoch_messages == 0:
            logger.info(
                f"Epoch {epoch+1:2d}/{num_epochs} | "
                f"Train: {avg_train_loss:.4f} | "
                f"Test: {avg_test_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Time: {epoch_time:.1f}s"
            )

        # Early stopping
        if len(train_losses) > 1 and epoch > check_after_epoch:
            if (
                (max_loss_ratio**-1)
                > (train_losses[-1] / train_losses[-2])
                > max_loss_ratio
            ):
                logger.info("Early stopping triggered.")
                break

    total_time = sum(epoch_times)
    logger.info(
        f"Training completed in {total_time:.2f} seconds ({total_time/60:.2f} minutes)"
    )

    return model, valid_mask, train_losses, test_losses, total_time


def train_on_all(
    records_list,
    model_class,
    dest_dir,
    device=None,
    up_to_time=np.inf,
    up_to_record=None,
    shuffle_records=False,
    overwrite=False,
    **kwargs,
):
    device_arg = device
    records_list = sorted(records_list)

    os.makedirs(dest_dir, exist_ok=True)

    if up_to_record:
        records_list = records_list[:up_to_record]

    if shuffle_records:
        shuffle(records_list)

    initial_time = time.time()

    for record_path in records_list:

        if device_arg is None:
            device = torch.device(
                f"cuda:{mc.get_least_used_gpu()}"
                if torch.cuda.is_available()
                else "cpu"
            )

        record_name = record_path.split("/")[-1]
        save_path = os.path.join(dest_dir, f"{record_name}.npz")

        # Check if file exists and handle overwrite flag
        if os.path.exists(save_path) and not overwrite:
            logger.info(f"Skipping {record_name} (already processed)")
            continue

        logger.info(f"Processing record: {record_name}")

        try:
            # Train model on the current record
            model, valid_mask, train_losses, test_losses, total_time = train_on_record(
                record_path, model_class, device=device, **kwargs
            )
        except Exception as e:
            logger.exception(e, exc_info=True)
            continue

        ppg_segs, ii_segs, times_segs = sread.read_record_as_segments(
            record_path, kwargs.get("resample", False)
        )
        non_nan_ppg_mask = sproc.find_non_nan_mask(ppg_segs)
        non_nan_ii_mask = sproc.find_non_nan_mask(ii_segs)
        non_nan_mask = non_nan_ppg_mask * non_nan_ii_mask
        non_nan_ppg_segs = np.array(ppg_segs)[non_nan_mask]
        non_nan_ii_segs = np.array(ii_segs)[non_nan_mask]
        non_nan_times_segs = np.array(times_segs)[non_nan_mask]

        # Run inference
        estimated_ii_segments = run_on_segment_list(non_nan_ppg_segs, model, device)

        # Save results (overwrite if allowed)
        np.savez_compressed(
            save_path,
            valid_mask=valid_mask,
            non_nan_mask=non_nan_mask,
            estimated_ii_segments=estimated_ii_segments,
            ppg_segments=non_nan_ppg_segs,
            ii_segments=non_nan_ii_segs,
            times_segments=non_nan_times_segs,
            train_losses=train_losses,
            test_losses=test_losses,
        )
        logger.info(f"Saved results to: {save_path}\n")

        elapsed_time = time.time() - initial_time

        if elapsed_time > up_to_time:
            break

    num_records = len(records_list)
    elapsed_seconds = int(elapsed_time)
    elapsed_hours = round(elapsed_time / (60 * 60), 2)

    logger.info(
        f"Finished training on {num_records} records in {elapsed_seconds} seconds "
        f"({elapsed_hours}) hours"
    )
