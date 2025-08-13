import numpy as np
import torch
import argparse
import os
import random
from lib import signal_reading as sread
from lib import model_funcs as mf
from model_alon import WNet1D
from lib import model_classes as mc

def parse_args():
    parser = argparse.ArgumentParser(description="Train WNet1D on BIDMC records.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use (e.g., 'cuda:0', 'cpu'). Default: 'cpu'",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    records_list = sread.get_bidmc_records()
    random.shuffle(records_list)  # Shuffle records before processing

    ranges_dict_ppg = {
        "skew": (-50, 50),
        "power_ratio": (0.35, 10),
        "kurtosis": (-50, 50),
        "flat_num": 30,
        "sat_num": 12,
        "percentiles": False,
    }
    
    ranges_dict_ii = {
        "skew": (-50, 50),
        "power_ratio": (0.10, 10),
        "kurtosis": (-50, 50),
        "flat_num": 30,
        "sat_num": 12,
        "percentiles": False,
    }

    train_params = {
        "batch_size": 128,
        "train_test_ratio": 0.8,
        "num_epochs": 500,
        "step_size": 800,
        "gamma": 0.1,
        "learning_rate": 0.001,
        "epoch_messages": 10,
        "shuffle": False,
        "lossArgs": {
            "mae_weight": 1.0,
            "mse_weight": 1.0,
            "pcc_weight": 1.0,
            "eps": 1e-8,
        },
        "ranges_dict_ii": ranges_dict_ii,
        "ranges_dict_ppg": ranges_dict_ppg,
        "device": device,
    }

    # Ensure output directory exists
    os.makedirs("TrainResults/BIDMC", exist_ok=True)

    for record_path in records_list:
        try:
            record_name = record_path.split("/")[-1]
            save_path = f"TrainResults/BIDMC/{record_name}.npz"
    
            # Skip if results already exist
            if os.path.exists(save_path):
                print(f"Skipping {record_name} (already processed)")
                continue
    
            print(f"\nProcessing record: {record_name}")

            try:
                # Train model on the current record
                model, valid_idxs, train_losses, test_losses, total_time = mf.train_on_record(
                    record_path, WNet1D, **train_params
                )
            except RuntimeError as e:
                print(e)
                continue
    
            # Load and filter segments
            ppg_segs, ii_segs, _ = sread.read_record_as_segments(record_path)
            filtered_ppg_segs = np.array(ppg_segs)[valid_idxs]
            filtered_ii_segs = np.array(ii_segs)[valid_idxs]
    
            # Run inference
            estimated_ii_segments = mf.run_on_segment_list(filtered_ppg_segs, model, device)
    
            # Save results
            np.savez(
                save_path,
                valid_idxs=valid_idxs,
                estimated_ii_segments=estimated_ii_segments,
                train_losses=train_losses,
                test_losses=test_losses,
            )
            print(f"Saved results to: {save_path}")
        except ZeroDivisionError:
            continue

if __name__ == "__main__":
    main()