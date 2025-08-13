from lib import model_funcs as mf
from lib import signal_reading as sread
from model_alon import WNet1D as model

bidmc_records_list = sread.get_bidmc_records()
dest_dir = "TrainResults/BIDMC_filtered"

args = mf.parse_args()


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
    "step_size": 1000,
    "gamma": 0.1,
    "learning_rate": 0.003,
    "epoch_messages": 10,
    "shuffle": False,
    "loss_args": {
        "mae_weight": 1.0,
        "mse_weight": 1.0,
        "pcc_weight": 1.0,
        "eps": 1e-8,
    },
    "ranges_dict_ii": ranges_dict_ii,
    "ranges_dict_ppg": ranges_dict_ppg,
}


mf.train_on_all(
    bidmc_records_list,
    model,
    dest_dir,
    device=args.device,
    overwrite=True,
    shuffle_records=True,
    **train_params,
)