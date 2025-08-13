import wfdb
import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.stats import skew as calc_skew
from scipy.stats import pearsonr
from scipy.stats import kurtosis as calc_kurtosis
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt
from scipy.signal import welch
from scipy.signal import periodogram
from scipy.integrate import simpson as calc_integral
import dtw
from warnings import catch_warnings, filterwarnings
import logging
from . import signal_reading as sread

logger = logging.getLogger("root")


def calc_fft(signal, fs):
    signal_fft = fft(signal)
    fft_freq = fftfreq(len(signal), 1 / fs)
    pos_freq = fft_freq > 0
    return fft_freq[pos_freq], signal_fft[pos_freq]


calc_psd = welch
calc_periodogram = periodogram

POWER_RATIO_METRIC_DICT = {"psd": calc_psd, "ft": calc_fft, "period": calc_periodogram}
POWER_RATIO_METRIC = "period"
power_metric = POWER_RATIO_METRIC_DICT[POWER_RATIO_METRIC]


def normalize_signal(signal):
    return (signal - np.mean(signal)) / np.std(signal)


def minmax_normalize(signal):
    signal_max = signal.max()
    signal_min = signal.min()
    if signal_max == signal_min:
        return np.zeros_like(signal)
    return (signal - signal_min) / (signal_max - signal_min)


def calc_power_ratio(signal, time_seg, freq_lims):
    fs = 1 / (time_seg[1] - time_seg[0])
    signal = normalize_signal(signal)
    freqs, signal_transform = power_metric(signal, fs=fs)
    signal_freqs = (freqs > freq_lims[0]) * (freqs < freq_lims[1])
    total_freqs = (freqs > 0) * (freqs < 30)
    signal_transform = np.abs(signal_transform)
    signal_power = calc_integral(signal_transform[signal_freqs], freqs[signal_freqs])
    total_power = calc_integral(signal_transform[total_freqs], freqs[total_freqs])
    return signal_power / total_power


def calc_power_ratio_dict(signal, time_seg, freq_lims, metric):
    fs = 1 / (time_seg[1] - time_seg[0])
    signal = normalize_signal(signal)
    freqs, signal_transform = POWER_RATIO_METRIC_DICT[metric](signal, fs=fs)
    signal_freqs = (freqs > freq_lims[0]) * (freqs < freq_lims[1])
    total_freqs = freqs < 30
    signal_transform = np.abs(signal_transform)
    signal_power = calc_integral(signal_transform[signal_freqs], freqs[signal_freqs])
    total_power = calc_integral(signal_transform[total_freqs], freqs[total_freqs])
    return signal_power / total_power


def calc_power_ratio_ppg(signal, time_seg):
    return calc_power_ratio(signal, time_seg, freq_lims=(1, 10))


def calc_power_ratio_ii(signal, time_seg):
    return calc_power_ratio(signal, time_seg, freq_lims=(5, 15))


def rmse_and_pearson(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Validation checks
    if y_true.shape != y_pred.shape:
        raise ValueError("Input arrays must have the same shape")
    if len(y_true) < 2:
        raise ValueError("At least 2 samples are required")
    if np.all(y_true == y_true[0]) or np.all(y_pred == y_pred[0]):
        raise ValueError("All values are identical in at least one array")

    # Calculate RMSE
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)

    # Calculate Pearson correlation
    r, p_value = pearsonr(y_true, y_pred)

    return rmse, r


def calc_fastdtw(signal1, signal2, dtw_slice=None):
    if len(signal1) > len(signal2):
        signal1 = signal1[: len(signal2)]
    else:
        signal2 = signal2[: len(signal1)]

    if dtw_slice is not None:
        signal1 = signal1[dtw_slice]
        signal2 = signal2[dtw_slice]

    signal1 = np.column_stack((signal1, signal1))
    signal2 = np.column_stack((signal2, signal2))

    distance, _ = fastdtw(signal2, signal1, dist=euclidean)

    return distance / (2 * len(signal1))


def calc_dtw(signal1, signal2, dtw_slice=None):
    if len(signal1) > len(signal2):
        signal1 = signal1[: len(signal2)]
    else:
        signal2 = signal2[: len(signal1)]

    if dtw_slice is not None:
        signal1 = signal1[dtw_slice]
        signal2 = signal2[dtw_slice]

    alignment = dtw.dtw(signal1, signal2, keep_internals=True)
    alignment.distance = alignment.distance / (2 * len(signal1))

    return alignment


def slice_record_fraction(record_path, from_fraction=0.0, to_fraction=1.0):
    ppg, ii, times = read_record(record_path)
    ppg_slice = slice_signal(ppg, from_fraction, to_fraction)
    ii_slice = slice_signal(ii, from_fraction, to_fraction)
    times_slice = slice_signal(times, from_fraction, to_fraction)
    return ppg_slice, ii_slice, times_slice


def slice_record_times(signal, times, from_time, to_time):
    from_idx = np.where(times >= from_time)[0][0]
    to_idx = np.where(times >= to_time)[0][0]
    return times[from_idx:to_idx], signal[from_idx:to_idx]


def slice_signal(signal, from_fraction=0.0, to_fraction=1.0):
    return signal[int(from_fraction * len(signal)) : int(to_fraction * len(signal))]


def fft_filter(signal, cutoff_freq, fs=62.4725, filter_type="low", order=5):
    # Normalize the cutoff frequency(ies) by the Nyquist frequency
    nyquist = 0.5 * fs
    if isinstance(cutoff_freq, (list, tuple)):
        normalized_cutoff = [f / nyquist for f in cutoff_freq]
    else:
        normalized_cutoff = cutoff_freq / nyquist

    original_mean = np.mean(signal)
    zero_mean_signal = signal - original_mean

    # Design the filter
    b, a = butter(order, normalized_cutoff, btype=filter_type, analog=False)

    # Apply the filter
    filtered_signal = filtfilt(b, a, zero_mean_signal)

    return filtered_signal + original_mean


def calc_derivative(signal, time_seg):
    return np.gradient(signal, time_seg)


def closest_index(arr, value):
    return np.nanargmin(np.abs(arr - value))


def check_saturation(signal, sat_num=6, flat_num=15):
    # Compute differences between consecutive samples
    diffs = np.diff(signal)
    signal = minmax_normalize(signal)
    # Find where consecutive differences are zero (equal values)
    equal_mask = diffs == 0

    mask_zeros = (
        np.convolve(signal == 0, np.ones(sat_num, dtype=int), "valid") >= sat_num
    )
    mask_ones = (
        np.convolve(signal == 1, np.ones(sat_num, dtype=int), "valid") >= sat_num
    )
    mask_consecutive = (
        np.convolve(equal_mask, np.ones(flat_num - 1, dtype=int), mode="valid")
        == flat_num - 1
    )
    return np.any(mask_zeros) or np.any(mask_ones) or np.any(mask_consecutive)


def check_saturation_segments(signal_segments, sat_num=6, flat_num=15):
    n_segments = len(signal_segments)
    valid_idxs = np.zeros(n_segments)
    for i, segment in enumerate(signal_segments):
        valid_idxs[i] = not check_saturation(segment, sat_num, flat_num)
    return valid_idxs


def test_segments(
    signal_segments, times_segments, sat_num=6, flat_num=15, signal_type="ppg"
):
    clean_skew_list = []
    clean_power_ratio_list = []
    clean_kurtosis_list = []
    dirty_skew_list = []
    dirty_power_ratio_list = []
    dirty_kurtosis_list = []

    if signal_type == "ppg":
        calc_power_ratio = calc_power_ratio_ppg
    elif signal_type == "ii":
        calc_power_ratio = calc_power_ratio_ii
    else:
        raise ValueError("Invalid value for signal_type")

    for i, (signal_seg, time_seg) in enumerate(zip(signal_segments, times_segments)):

        if np.any(np.isnan(signal_seg)):
            skew = np.nan
            power_ratio = np.nan
            kurtosis = np.nan

        try:
            if check_saturation(signal_seg, sat_num, flat_num):
                # print(f"SATURATED")
                raise RuntimeError("Found saturation")
            with catch_warnings():
                filterwarnings("error", category=RuntimeWarning)
                skew = calc_skew(signal_seg)
                power_ratio = calc_power_ratio(signal_seg, time_seg)
                kurtosis = calc_kurtosis(signal_seg)
            if np.any(np.isnan([skew, power_ratio, kurtosis])):
                raise RuntimeError("Found nan")
            clean_skew_list.append(skew)
            clean_power_ratio_list.append(power_ratio)
            clean_kurtosis_list.append(kurtosis)
        except RuntimeWarning as e:
            # print(f"Caught a runtime warning: {e}")
            skew = np.nan
            power_ratio = np.nan
            kurtosis = np.nan
        except Exception as e:
            # print(f"Caught an unexpected exception: {e}")
            skew = np.nan
            power_ratio = np.nan
            kurtosis = np.nan

        dirty_skew_list.append(skew)
        dirty_power_ratio_list.append(power_ratio)
        dirty_kurtosis_list.append(kurtosis)

    logger.debug(
        f"{np.isnan(dirty_skew_list).sum()} out of {len(dirty_skew_list)} segments resulted in nan"
    )

    return (
        (
            np.array(clean_skew_list),
            np.array(clean_power_ratio_list),
            np.array(clean_kurtosis_list),
        ),
        (
            np.array(dirty_skew_list),
            np.array(dirty_power_ratio_list),
            np.array(dirty_kurtosis_list),
        ),
    )


def filter_segments(
    signal_segments,
    times_segments,
    ranges_dict=None,
    test_results=None,
    signal_type="ppg",
    remove_saturated=True,
):
    if ranges_dict is None:
        ranges_dict = {
            "skew": (0.0, 1.0),
            "power_ratio": (0.0, 1),
            "kurtosis": (0.0, 1.0),
            "sat_num": 6,
            "flat_num": 15,
            "percentiles": True,
        }

    if test_results is None:
        sat_num = ranges_dict["sat_num"]
        flat_num = ranges_dict["flat_num"]
        test_results = test_segments(
            signal_segments,
            times_segments,
            signal_type,
            sat_num=sat_num,
            flat_num=flat_num,
        )

    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]

    if ranges_dict.get("percentiles", False):
        skew_min, skew_max = np.nanquantile(
            dirty_skew_arr, ranges_dict["skew"], method="nearest"
        )
        power_ratio_min, power_ratio_max = np.nanquantile(
            dirty_power_ratio_arr, ranges_dict["power_ratio"], method="nearest"
        )
        kurtosis_min, kurtosis_max = np.nanquantile(
            dirty_kurtosis_arr, ranges_dict["kurtosis"], method="nearest"
        )
    else:
        skew_min, skew_max = ranges_dict["skew"]
        power_ratio_min, power_ratio_max = ranges_dict["power_ratio"]
        kurtosis_min, kurtosis_max = ranges_dict["kurtosis"]

    valid_skew_idxs = (dirty_skew_arr >= skew_min) * (dirty_skew_arr <= skew_max)
    valid_power_ratio_idxs = (dirty_power_ratio_arr >= power_ratio_min) * (
        dirty_power_ratio_arr <= power_ratio_max
    )
    valid_kurtosis_idxs = (dirty_kurtosis_arr >= kurtosis_min) * (
        dirty_kurtosis_arr <= kurtosis_max
    )
    valid_idxs = valid_skew_idxs * valid_power_ratio_idxs * valid_kurtosis_idxs

    logger.info(
        f"{np.count_nonzero(valid_idxs)} out of {len(signal_segments)} {signal_type.upper()} are valid"
    )

    return valid_idxs


def calc_valid_ratios(test_results, ranges_dict):
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]
    n_segs = len(dirty_skew_arr)

    if ranges_dict.get("percentiles", False):
        skew_min, skew_max = np.nanquantile(
            dirty_skew_arr, ranges_dict["skew"], method="nearest"
        )
        power_ratio_min, power_ratio_max = np.nanquantile(
            dirty_power_ratio_arr, ranges_dict["power_ratio"], method="nearest"
        )
        kurtosis_min, kurtosis_max = np.nanquantile(
            dirty_kurtosis_arr, ranges_dict["kurtosis"], method="nearest"
        )
    else:
        skew_min, skew_max = ranges_dict["skew"]
        power_ratio_min, power_ratio_max = ranges_dict["power_ratio"]
        kurtosis_min, kurtosis_max = ranges_dict["kurtosis"]

    valid_skew_idxs = (dirty_skew_arr >= skew_min) * (dirty_skew_arr <= skew_max)
    valid_power_ratio_idxs = (dirty_power_ratio_arr >= power_ratio_min) * (
        dirty_power_ratio_arr <= power_ratio_max
    )
    valid_kurtosis_idxs = (dirty_kurtosis_arr >= kurtosis_min) * (
        dirty_kurtosis_arr <= kurtosis_max
    )
    valid_idxs = valid_skew_idxs * valid_power_ratio_idxs * valid_kurtosis_idxs

    valid_skew_ratio = np.count_nonzero(valid_skew_idxs) / n_segs
    valid_power_ratio_ratio = np.count_nonzero(valid_power_ratio_idxs) / n_segs
    valid_kurtosis_ratio = np.count_nonzero(valid_kurtosis_idxs) / n_segs
    valid_total_ratio = np.count_nonzero(valid_idxs) / n_segs

    return (
        valid_skew_ratio,
        valid_power_ratio_ratio,
        valid_kurtosis_ratio,
        valid_total_ratio,
    )


def find_percentiles(test_results, ranges_dict):
    clean_skew_arr, clean_power_ratio_arr, clean_kurtosis_arr = test_results[0]
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]

    if ranges_dict.get("percentiles", False):
        q1_skew, q2_skew = np.nanquantile(
            dirty_skew_arr, ranges_dict["skew"], method="nearest"
        )
        q1_power_ratio, q2_power_ratio = np.nanquantile(
            dirty_power_ratio_arr, ranges_dict["power_ratio"], method="nearest"
        )
        q1_kurtosis, q2_kurtosis = np.nanquantile(
            dirty_kurtosis_arr, ranges_dict["kurtosis"], method="nearest"
        )
    else:
        q1_skew, q2_skew = ranges_dict["skew"]
        q1_power_ratio, q2_power_ratio = ranges_dict["power_ratio"]
        q1_kurtosis, q2_kurtosis = ranges_dict["kurtosis"]

    median_skew = np.quantile(clean_skew_arr, 0.5, method="nearest")
    median_power_ratio = np.quantile(clean_power_ratio_arr, 0.5, method="nearest")
    median_kurtosis = np.quantile(clean_kurtosis_arr, 0.5, method="nearest")

    skew_quantiles = [q1_skew, median_skew, q2_skew]
    power_ratio_quantiles = [q1_power_ratio, median_power_ratio, q2_power_ratio]
    kurtosis_quantiles = [q1_kurtosis, median_kurtosis, q2_kurtosis]

    return (skew_quantiles, power_ratio_quantiles, kurtosis_quantiles)


def find_percentiles_idx(test_results, percentiles):
    # Returns the indices in the DIRTY arrays
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]

    skew_quantiles, power_ratio_quantiles, kurtosis_quantiles = percentiles
    q1_skew, median_skew, q2_skew = skew_quantiles
    q1_power_ratio, median_power_ratio, q2_power_ratio = power_ratio_quantiles
    q1_kurtosis, median_kurtosis, q2_kurtosis = kurtosis_quantiles

    q1_skew_idx = closest_index(dirty_skew_arr, q1_skew)
    q2_skew_idx = closest_index(dirty_skew_arr, q2_skew)
    median_skew_idx = closest_index(dirty_skew_arr, median_skew)
    q1_power_ratio_idx = closest_index(dirty_power_ratio_arr, q1_power_ratio)
    q2_power_ratio_idx = closest_index(dirty_power_ratio_arr, q2_power_ratio)
    median_power_ratio_idx = closest_index(dirty_power_ratio_arr, median_power_ratio)
    q1_kurtosis_idx = closest_index(dirty_kurtosis_arr, q1_kurtosis)
    q2_kurtosis_idx = closest_index(dirty_kurtosis_arr, q2_kurtosis)
    median_kurtosis_idx = closest_index(dirty_kurtosis_arr, median_kurtosis)

    skew_idxs = (q1_skew_idx, median_skew_idx, q2_skew_idx)
    power_ratio_idxs = (q1_power_ratio_idx, median_power_ratio_idx, q2_power_ratio_idx)
    kurtosis_idxs = (q1_kurtosis_idx, median_kurtosis_idx, q2_kurtosis_idx)

    return (skew_idxs, power_ratio_idxs, kurtosis_idxs)


def percentile_rank(arr, value):
    arr_clean = arr[~np.isnan(arr)]
    if len(arr_clean) == 0:
        return np.nan
    return np.mean(arr_clean <= value)


def find_n_consecutive(arr, N):
    if len(arr) < N:
        return np.array([])

    # Create a mask where True indicates N consecutive equal elements
    mask = np.convolve(arr == arr[0], np.ones(N, dtype=int), mode="valid") >= N
    for val in np.unique(arr):
        mask |= np.convolve(arr == val, np.ones(N, dtype=int), mode="valid") >= N

    # Get starting indices of N consecutive elements
    indices = np.where(mask)[0]
    return indices


def find_saturation(arr, N):
    arr_min = arr.min()
    arr_max = arr.max()
    if arr_min != 0 or arr_max != 1:
        arr = (arr - arr_min) / (arr_max - arr_min)

    mask_zeros = np.convolve(arr == 0, np.ones(M, dtype=int), "valid") >= N
    mask_ones = np.convolve(arr == 1, np.ones(M, dtype=int), "valid") >= N
    binary_mask = mask_zeros | mask_ones

    # Get starting indices of N consecutive elements
    indices = np.where(binary_mask)[0]
    return indices


def find_non_nan_mask(segments_list):
    segments_arr = np.array(segments_list)
    return np.logical_not(np.any(np.isnan(segments_arr), axis=1))


def find_largest_equal_sequence(arr):
    if len(arr) == 0:
        return (None, 0, None)

    max_length = 1
    current_length = 1
    start_index = 0
    current_start = 0
    value = arr[0] if len(arr) > 0 else None

    for i in range(1, len(arr)):
        if arr[i] == arr[i - 1]:
            current_length += 1
            # Update max if current sequence is longer
            if current_length > max_length:
                max_length = current_length
                start_index = current_start
                value = arr[i]
        else:
            current_length = 1
            current_start = i

    return (start_index, max_length, value)

def calc_dtw_samples(segs_arr1, segs_arr2, n_samples=20, dtw_method="fast"):
    if dtw_method == "fast":
        dtw_func = calc_fastdtw
    elif dtw_method == "true":
        dtw_func = lambda x, y: sproc.calc_dtw(x, y).distance
    else:
        raise ValueError("Invalid dtw_method")
    
    if n_samples >= len(segs_arr1):
        n_samples = len(segs_arr1)

    idx_samples = np.random.choice(
        np.arange(len(segs_arr1)),
        size=n_samples,
        replace=False
    )

    samples_1 = segs_arr1[idx_samples]
    samples_2 = segs_arr2[idx_samples]
    samples_1_full = sread.stitch_segments(samples_1)
    samples_2_full = sread.stitch_segments(samples_2)
    return dtw_func(samples_1_full, samples_2_full)
    

def find_highest_and_lowest_signals(signal_names_list, metric_list, results_path):
    highest_metric_idx = metric_list.argmax()
    highest_metric = metric_list[highest_metric_idx]
    highest_metric_name = signal_names_list[highest_metric_idx]

    lowest_metric_idx = metric_list.argmin()
    lowest_metric = metric_list[lowest_metric_idx]
    lowest_metric_name = signal_names_list[lowest_metric_idx]
    
    highest_metric_arq = np.load(f"{results_path}/{highest_metric_name}.npz")
    lowest_metric_arq = np.load(f"{results_path}/{lowest_metric_name}.npz")

    return highest_metric_arq, lowest_metric_arq

def calc_metrics_segments(ii_segments, estimated_ii_segments, dtw_type="fast"):
    estimated_ii_full = sread.stitch_segments(estimated_ii_segments)
    ii_full = sread.stitch_segments(ii_segments)
    rmse, p = rmse_and_pearson(ii_full, estimated_ii_full)

    n_segs = len(estimated_ii_segments)
    if dtw_type == "fast" or (dtw_type == "auto" and n_segs <= 200):
        dtw = calc_fastdtw(estimated_ii_full, ii_full)
    elif dtw_type == "samples" or (dtw_type == "auto" and n_segs > 200):
        dtw = calc_dtw_samples(
            estimated_ii_segments, ii_segments, n_samples=200, dtw_method="fast"
        )
    elif dtw_type == "true":
        dtw = calc_dtw(estimated_ii_full, ii_full).distance
    else:
        dtw = 0

    return rmse, p, dtw