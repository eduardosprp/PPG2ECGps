from lib import model_funcs as mf
from lib import signal_reading as sread
from lib import log_config as lc
from model_alon import WNet1D as model

bidmc_records_list = sread.get_bidmc_records()
dest_dir = "TrainResults/BIDMC_filter_025"

logger = lc.setup_logger(
    "lib/logging_config.toml", f"{dest_dir}/log.log", "file_and_stdout", "INFO"
)

args = mf.parse_args()


ranges_dict_ppg = {
    "skew": (-50, 50),
    "power_ratio": (0.25, 10),
    "kurtosis": (-50, 50),
    "flat_num": 15,
    "sat_num": 6,
    "percentiles": False,
}

ranges_dict_ii = {
    "skew": (-50, 50),
    "power_ratio": (0.25, 10),
    "kurtosis": (-50, 50),
    "flat_num": 30,
    "sat_num": 12,
    "percentiles": False,
}

train_params = {
    "resample": False,
    "batch_size": 128,
    "train_test_ratio": 0.8,
    "num_epochs": 500,
    "step_size": 800,
    "gamma": 1,
    "learning_rate": 0.001,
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
    "min_segments": 100,
}


mf.train_on_all(
    bidmc_records_list,
    model,
    dest_dir,
    device=args.device,
    overwrite=True,
    shuffle_records=False,
    up_to_record=53,
    **train_params,
)