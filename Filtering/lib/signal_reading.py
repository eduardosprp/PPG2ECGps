import wfdb
import numpy as np
import torch
from scipy import signal
import logging

logger = logging.getLogger("root")


def get_ppg_bidmc(segment):
    ppg_idx = segment.sig_name.index("PLETH,")
    return segment.p_signal[:, ppg_idx]


def get_ii_bidmc(segment):
    ii_idx = segment.sig_name.index("II,")
    return segment.p_signal[:, ii_idx]


def get_ppg_mimic(segment):
    ppg_idx = segment.sig_name.index("Pleth")
    return segment.p_signal[:, ppg_idx]


def get_ii_mimic(segment):
    ii_idx = segment.sig_name.index("II")
    return segment.p_signal[:, ii_idx]


def get_ppg(segment):
    try:
        return get_ppg_mimic(segment)
    except ValueError:
        return get_ppg_bidmc(segment)


def get_ii(segment):
    try:
        return get_ii_mimic(segment)
    except ValueError:
        return get_ii_bidmc(segment)


def get_times(segment):
    return np.arange(0, (segment.p_signal.shape[0] / segment.fs), 1.0 / segment.fs)


def resample_fft(data, s1, s2):
    up = int(s2)
    down = int(s1)
    gcd_val = np.gcd(up, down)
    up = up // gcd_val
    down = down // gcd_val
    return signal.resample_poly(data, up, down)


def resample_linear(data, s1, s2):
    original_length = len(data)
    new_length = int(original_length * s2 / s1)
    x_original = np.linspace(0, 1, original_length)
    x_new = np.linspace(0, 1, new_length)
    return np.interp(x_new, x_original, data)


def read_record(record_path, resample=False):
    record = wfdb.rdrecord(record_path)
    fs = record.fs
    ppg = get_ppg(record)
    ii = get_ii(record)
    times = get_times(record)
    logger.debug(f"Initial fs: {fs}")
    if fs != 125 and resample:
        ppg = resample_linear(ppg, fs, 125)
        ii = resample_linear(ii, fs, 125)
        times = resample_linear(times, fs, 125)
    logger.debug(f"Final fs: {(times[1] - times[0]) ** -1}")
    return ppg, ii, times


def segment_array(array, stride=256, n_strides=4):
    # Segment the signal into overlapping windows
    # 4 strides of 256 for a 1024 channel signal
    signal_segments = []
    for i in range(int(len(array) / stride) - n_strides):
        if stride * i + n_strides >= len(array):
            break
        signal_segments.append(array[stride * i : stride * (i + n_strides)])
    return signal_segments


def array_to_tensor(array):
    t_signal = array.astype(np.single)
    t_signal = torch.tensor(t_signal).unsqueeze(1)
    return t_signal


def tensor_to_array(tensor):
    array = tensor.detach().cpu().numpy().squeeze()
    return array


def read_record_as_segments(record_path, resample=False):
    ppg, ii, times = read_record(record_path, resample)
    ppg_segments, ii_segments, times_segments = (
        segment_array(ppg),
        segment_array(ii),
        segment_array(times),
    )
    return ppg_segments, ii_segments, times_segments


def prepare_for_eval(tensor):
    return tensor.view(1, 1024, 1)


def get_bidmc_records():
    database_path = "/home/stu7/bidmc"
    records_file_path = f"{database_path}/RECORDS"
    valid_records_list = []

    with open(records_file_path, "r") as file:
        records_list = sorted(file.readlines())

    total_records = len(records_list)

    for record in records_list:
        record_path = f"{database_path}/{record.strip()}"
        record_header = wfdb.rdheader(record_path, rd_segments=True)
        valid_length = False
        valid_freq = False
        valid_names = False
        if "PLETH," in record_header.sig_name and "II," in record_header.sig_name:
            valid_names = True
        if record_header.fs == 125:
            # filter only records with sampling fraquancy of 125
            valid_freq = True
        if record_header.sig_len / (record_header.fs * 60) >= 8:
            # filter only records that are at least 8 minitues long
            valid_length = True
        if valid_length and valid_names and valid_freq:
            valid_records_list.append(record_path)

    return valid_records_list


def get_mimic_records():
    mimic_path = "/home/stu7/mimic4wdb"
    valid_segments_path = f"{mimic_path}/VALID_SEGMENTS"
    valid_records_list = load_records_list(valid_segments_path)
    return valid_records_list


def stitch_segments(segment_list):
    stitched = [*segment_list[0]]
    for i in range(1, len(segment_list)):
        stitched += list(segment_list[i][3 * 256 :])
    stitched = np.array(stitched)
    return stitched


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


def save_test_results(path, test_results):
    clean_skew_arr, clean_power_ratio_arr, clean_kurtosis_arr = test_results[0]
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]

    np.savez(
        path,
        clean_skew_arr=clean_skew_arr,
        clean_power_ratio_arr=clean_power_ratio_arr,
        clean_kurtosis_arr=clean_kurtosis_arr,
        dirty_skew_arr=dirty_skew_arr,
        dirty_power_ratio_arr=dirty_power_ratio_arr,
        dirty_kurtosis_arr=dirty_kurtosis_arr,
    )


def load_test_results(path):
    with np.load(path, "r") as arq:
        clean_arrs = [
            arq["clean_skew_arr"],
            arq["clean_power_ratio_arr"],
            arq["clean_kurtosis_arr"],
        ]
        dirty_arrs = [
            arq["dirty_skew_arr"],
            arq["dirty_power_ratio_arr"],
            arq["dirty_kurtosis_arr"],
        ]
    test_results = [clean_arrs, dirty_arrs]
    return test_results
