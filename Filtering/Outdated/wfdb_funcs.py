import wfdb
import numpy as np
import torch
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.stats import skew as calc_skew
from scipy.stats import pearsonr
from scipy.stats import kurtosis as calc_kurtosis
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt
from scipy.signal import welch as calc_psd
from scipy.integrate import simpson as calc_integral
import dtw
from matplotlib import pyplot as plt
from warnings import catch_warnings, filterwarnings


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


def read_record(record_path):
    record = wfdb.rdrecord(record_path)
    ppg = get_ppg(record)
    ii = get_ii(record)
    times = get_times(record)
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


def read_record_as_segments(record_path):
    ppg, ii, times = read_record(record_path)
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
        # print(f"{i} segment out of {len(ppg_segments)}")
    return ii_segments


def rmse_and_pearson(x, y):
    y_len = len(y)
    x_len = len(x)
    if y_len > x_len:
        y = y[: len(x)]
    elif y_len < x_len:
        x = x[: len(y)]
    rmse = np.sqrt(np.mean((x - y) ** 2))
    pearson_corr, _ = pearsonr(x, y)
    return rmse, pearson_corr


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


def plot_ii_ppg(ppg_seg, ii_seg, time_seg, long=False):
    if not long:
        fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 6), layout="tight")
        [[ax1, ax2], [ax3, ax4]] = axes
    else:
        fig, axes = plt.subplots(nrows=4, figsize=(14, 10), layout="tight")
        [ax1, ax2, ax3, ax4] = axes

    # Time domain plots
    ax1.plot(time_seg, ppg_seg, lw=1, color="blue")
    ax1.margins(x=0)
    ax2.plot(time_seg, ii_seg, lw=1, color="red")
    ax2.margins(x=0)
    ax1.set_ylabel("PPG signal")
    ax1.set_xlabel("Time [s]")
    ax2.set_ylabel("II signal")
    ax2.set_xlabel("Time [s]")

    # Get sampling frequency (assuming uniform sampling)
    fs = 1 / (time_seg[1] - time_seg[0])
    n = len(ppg_seg)

    def time_to_strides(time):
        return (time * fs) / 256

    def strides_to_time(samples):
        return (samples / fs) * 256

    secax1 = ax1.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    secax2 = ax2.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))

    # Compute FFT
    ppg_fft = fft(ppg_seg)
    ii_fft = fft(ii_seg)
    freq = fftfreq(n, 1 / fs)

    # Plot only positive frequencies
    pos_freq = freq > 0
    ax3.plot(freq[pos_freq], np.abs(ppg_fft[pos_freq]), lw=1, color="blue")
    ax3.set_ylabel("PPG Magnitude")
    ax3.set_xlabel("Frequency [Hz]")
    ax3.margins(x=0)

    ax4.plot(freq[pos_freq], np.abs(ii_fft[pos_freq]), lw=1, color="red")
    ax4.set_ylabel("II Magnitude")
    ax4.set_xlabel("Frequency [Hz]")
    ax4.margins(x=0)

    return fig, axes


def plot_ii_ppg_from_record(record_path, segment_n):
    ppg_segs, ii_segs, time_segs = read_record_as_segments(record_path)

    ppg_seg = ppg_segs[segment_n]
    ii_seg = ii_segs[segment_n]
    time_seg = time_segs[segment_n]

    fig, axes = plot_ii_ppg(ppg_seg, ii_seg, time_seg)
    fig.suptitle(f"Segment {segment_n}/{len(ppg_segs)}")


def plot_ii_ppg_long_from_record(record_path, from_fraction=0.0, to_fraction=1.0):
    ppg_slice, ii_slice, times_slice = slice_record_fraction(
        record_path, from_fraction, to_fraction
    )
    fig, axes = plot_ii_ppg(ppg_slice, ii_slice, times_slice, long=True)
    fig.suptitle(f"PPG and II from {from_fraction} to {to_fraction}")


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


def plot_signal_hist(signal, time_seg):
    fig, axes = plt.subplots(nrows=2, figsize=(6, 6), layout="tight")
    ax1, ax2 = axes

    # Time domain plots
    ax1.plot(time_seg, signal, lw=1, color="black")
    ax1.margins(x=0)
    ax1.set_ylabel("PPG signal")
    ax1.set_xlabel("Time [s]")

    # Get sampling frequency (assuming uniform sampling)
    fs = 1 / (time_seg[1] - time_seg[0])
    n = len(time_seg)

    def time_to_strides(time):
        return (time * fs) / 256

    def strides_to_time(samples):
        return (samples / fs) * 256

    secax1 = ax1.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))

    hist, bin_edges = np.histogram(signal, 2**8, density=True, range=[0, 1])

    ax2.step(bin_edges[:-1], hist, lw=1, color="green")
    ax2.margins(x=0)
    ax2.set_ylabel("Frequency")
    ax2.set_xlabel("PPG signal")

    return fig, axes


def calc_derivative(signal, time_seg):
    return np.gradient(signal, time_seg)


def plot_derivative(signal, time_seg):
    fig, axes = plt.subplots(nrows=2, figsize=(6, 6), layout="tight")
    ax1, ax2 = axes

    # Time domain plots
    ax1.plot(time_seg, signal, lw=1, color="black")
    ax1.margins(x=0)
    ax1.set_ylabel("PPG signal")
    ax1.set_xlabel("Time [s]")

    # Get sampling frequency (assuming uniform sampling)
    fs = 1 / (time_seg[1] - time_seg[0])
    n = len(time_seg)

    def time_to_strides(time):
        return (time * fs) / 256

    def strides_to_time(samples):
        return (samples / fs) * 256

    secax1 = ax1.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))

    derivative = calc_derivative(signal, time_seg)

    ax2.plot(time_seg, derivative, lw=1, color="red")
    ax2.margins(x=0)
    ax2.set_ylabel("Derivative of PPG")
    ax2.set_xlabel("Time [s]")

    return fig, axes


def plot_psd(signal, time_seg):
    fig, axes = plt.subplots(nrows=2, figsize=(6, 6), layout="tight")
    ax1, ax2 = axes

    # Time domain plots
    ax1.plot(time_seg, signal, lw=1, color="black")
    ax1.margins(x=0)
    ax1.set_ylabel("PPG signal")
    ax1.set_xlabel("Time [s]")

    fs = 1 / (time_seg[1] - time_seg[0])
    freqs, psd = calc_psd(signal, fs=fs)

    ax2.plot(freqs, psd, lw=1, color="blue")
    ax2.margins(x=0)
    ax2.set_ylabel("PSD")
    ax2.set_xlabel("Time [s]")


def calc_rel_power_ppg(signal, time_seg):
    fs = 1 / (time_seg[1] - time_seg[0])
    freqs, psd = calc_psd(signal, fs=fs)
    signal_freqs = (freqs > 1) * (freqs < 10)
    total_freqs = freqs < 30
    signal_power = calc_integral(psd[signal_freqs], freqs[signal_freqs])
    total_power = calc_integral(psd[total_freqs], freqs[total_freqs])
    return signal_power / total_power


def calc_rel_power_ii(signal, time_seg):
    fs = 1 / (time_seg[1] - time_seg[0])
    freqs, psd = calc_psd(signal, fs=fs)
    signal_freqs = (freqs > 5) * (freqs < 15)
    total_freqs = freqs < 30
    signal_power = calc_integral(psd[signal_freqs], freqs[signal_freqs])
    total_power = calc_integral(psd[total_freqs], freqs[total_freqs])
    return signal_power / total_power


def plot_signal_analysis(signal, time_seg, plot_spd=False, signal_type="ppg", title=""):
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 7), layout="tight")
    [[ax1, ax2], [ax3, ax4]] = axes

    ax1.set_title("Signal")
    ax1.plot(time_seg, signal, lw=1, color="black")
    ax1.margins(x=0)
    ax1.set_ylabel("Signal magnitude")
    ax1.set_xlabel("Time [s]")

    # Get sampling frequency (assuming uniform sampling)
    fs = 1 / (time_seg[1] - time_seg[0])
    n = len(time_seg)

    def time_to_strides(time):
        return (time * fs) / 256

    def strides_to_time(samples):
        return (samples / fs) * 256

    secax1 = ax1.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))

    derivative = calc_derivative(signal, time_seg)
    ax2.set_title("Derivative")
    ax2.plot(time_seg, derivative, lw=1, color="magenta")
    ax2.margins(x=0)
    ax2.set_ylabel("Derivative of signal")
    ax2.set_xlabel("Time [s]")

    hist, bin_edges = np.histogram(signal, 2**5, density=True)
    ax3.step(bin_edges[:-1], hist, lw=1, color="green")
    ax3.margins(x=0)
    ax3.set_ylabel("Frequency")
    ax3.set_xlabel("Signal")

    # Compute FFT
    # signal_fft = fft(signal)
    # freq = fftfreq(n, 1/fs)
    freq, psd = calc_psd(signal, fs=fs)

    # Plot only positive frequencies
    pos_freq = freq > 0
    ax4.plot(freq[pos_freq], np.abs(psd[pos_freq]), lw=1, color="blue")
    ax4.set_ylabel("Signal magnitude")
    ax4.set_xlabel("Frequency [Hz]")
    ax4.margins(x=0)

    relevant_freqs = (5, 15) if signal_type == "ii" else (1, 10)
    ax4.axvline(
        relevant_freqs[0], color="red", ls="--", label=f"{relevant_freqs[0]} Hz"
    )
    ax4.axvline(
        relevant_freqs[1], color="red", ls="--", label=f"{relevant_freqs[1]} Hz"
    )

    skew = calc_skew(signal)
    kurtosis = calc_kurtosis(signal)
    if signal_type == "ppg":
        rel_power = calc_rel_power_ppg(signal, time_seg)
    else:
        rel_power = calc_rel_power_ii(signal, time_seg)

    fig.suptitle(title)
    ax3.set_title(f"Signal Histogram; Skewness: {skew:.5f}, Kurtosis: {kurtosis:.5f}")
    ax4.set_title(f"PSD; Relative power: {rel_power:.5f}")


def test_segments(signal_segments, times_segments, signal_type="ppg"):
    clean_skew_list = []
    clean_rel_power_list = []
    clean_kurtosis_list = []
    dirty_skew_list = []
    dirty_rel_power_list = []
    dirty_kurtosis_list = []

    if signal_type == "ppg":
        calc_rel_power = calc_rel_power_ppg
    elif signal_type == "ii":
        calc_rel_power = calc_rel_power_ii
    else:
        raise ValueError("Invalid value for signal_type")

    for i, (signal_seg, time_seg) in enumerate(zip(signal_segments, times_segments)):
        if np.any(np.isnan(signal_seg)):
            skew = np.nan
            rel_power = np.nan
            kurtosis = np.nan

        try:
            with catch_warnings():
                filterwarnings("error", category=RuntimeWarning)
                skew = calc_skew(signal_seg)
                rel_power = calc_rel_power(signal_seg, time_seg)
                kurtosis = calc_kurtosis(signal_seg)
            if np.any(np.isnan([skew, rel_power, kurtosis])):
                raise RuntimeError("Found nan")
            clean_skew_list.append(skew)
            clean_rel_power_list.append(rel_power)
            clean_kurtosis_list.append(kurtosis)
        except RuntimeWarning as e:
            # print(f"Caught a runtime warning: {e}")
            skew = np.nan
            rel_power = np.nan
            kurtosis = np.nan
        except Exception as e:
            # print(f"Caught an unexpected exception: {e}")
            skew = np.nan
            rel_power = np.nan
            kurtosis = np.nan

        dirty_skew_list.append(skew)
        dirty_rel_power_list.append(rel_power)
        dirty_kurtosis_list.append(kurtosis)

    return (
        (
            np.array(clean_skew_list),
            np.array(clean_rel_power_list),
            np.array(clean_kurtosis_list),
        ),
        (
            np.array(dirty_skew_list),
            np.array(dirty_rel_power_list),
            np.array(dirty_kurtosis_list),
        ),
    )


def plot_histograms(skew_arr, rel_power_arr, kurtosis_arr, percentiles=None, title=""):
    if percentiles is None:
        percentiles = [0.10, 0.50, 0.90]

    skew_hist, skew_bin_edges = np.histogram(skew_arr, "auto", density=True)
    rel_power_hist, rel_power_bin_edges = np.histogram(
        rel_power_arr, "auto", density=True
    )
    kurtosis_hist, kurtosis_bin_edges = np.histogram(kurtosis_arr, "auto", density=True)

    q1_skew, median_skew, q2_skew = np.quantile(skew_arr, percentiles, method="nearest")

    fig, axes = plt.subplots(ncols=3, figsize=(15, 4), layout="tight")
    ax1, ax2, ax3 = axes
    ax1.step(skew_bin_edges[:-1], skew_hist, lw=2, color="green")
    ax1.margins(x=0)
    ax1.set_xlabel("Skew")
    ax1.set_ylabel("Frequency density")
    ax1.axvline(median_skew, color="black", ls="--", label=f"Median: {median_skew:.3f}")
    ax1.axvline(
        q1_skew,
        color="slategray",
        ls="--",
        label=f"Q1 ({percentiles[0]}): {q1_skew:.3f}",
    )
    ax1.axvline(
        q2_skew,
        color="slategray",
        ls="--",
        label=f"Q2 ({percentiles[2]}): {q2_skew:.3f}",
    )
    ax1.legend(loc="upper right")
    ax1.set_title("Skew")

    q1_rel_power, median_rel_power, q2_rel_power = np.quantile(
        rel_power_arr, percentiles, method="nearest"
    )

    ax2.step(rel_power_bin_edges[:-1], rel_power_hist, lw=2, color="red")
    ax2.margins(x=0)
    ax2.set_xlabel("Relative signal power")
    ax2.set_ylabel("Frequency density")
    ax2.axvline(
        median_rel_power,
        color="black",
        ls="--",
        label=f"Median: {median_rel_power:.3f}",
    )
    ax2.axvline(
        q1_rel_power,
        color="slategray",
        ls="--",
        label=f"Q1 ({percentiles[0]}): {q1_rel_power:.3f}",
    )
    ax2.axvline(
        q2_rel_power,
        color="slategray",
        ls="--",
        label=f"Q2 ({percentiles[2]}): {q2_rel_power:.3f}",
    )
    ax2.legend(loc="upper right")
    ax2.set_title("Relative power")

    q1_kurtosis, median_kurtosis, q2_kurtosis = np.quantile(
        kurtosis_arr, percentiles, method="nearest"
    )

    ax3.step(kurtosis_bin_edges[:-1], kurtosis_hist, lw=2, color="blue")
    ax3.margins(x=0)
    ax3.set_xlabel("Kurtosis")
    ax3.set_ylabel("Frequency density")
    ax3.axvline(
        median_kurtosis, color="black", ls="--", label=f"Median: {median_kurtosis:.3f}"
    )
    ax3.axvline(
        q1_kurtosis,
        color="slategray",
        ls="--",
        label=f"Q1 ({percentiles[0]}): {q1_kurtosis:.3f}",
    )
    ax3.axvline(
        q2_kurtosis,
        color="slategray",
        ls="--",
        label=f"Q2 ({percentiles[2]}): {q2_kurtosis:.3f}",
    )
    ax3.legend(loc="upper right")
    ax3.set_title("Kurtosis")

    fig.suptitle(title + f" Valid: {np.count_nonzero(~np.isnan(skew_arr))}")


def plot_statistics(skew_arr, rel_power_arr, kurtosis_arr, percentiles=None, title=""):
    if percentiles is None:
        percentiles = [0.10, 0.50, 0.90]

    fig, axes = plt.subplots(nrows=3, figsize=(10, 6), layout="tight")
    ax1, ax2, ax3 = axes

    q1_skew, median_skew, q2_skew = np.nanquantile(
        skew_arr, percentiles, method="nearest"
    )
    q1_skew_idx = closest_index(skew_arr, q1_skew)
    median_skew_idx = closest_index(skew_arr, median_skew)
    q2_skew_idx = closest_index(skew_arr, q2_skew)

    ax1.plot(skew_arr, lw=1, color="green")
    ax1.margins(x=0)
    ax1.set_xlabel("Segment N.")
    ax1.set_ylabel("Skew")
    ax1.axhline(
        y=q1_skew,
        color="slategray",
        ls="--",
        label=f"Q1 ({percentiles[0]}): {q1_skew:.3f} seg {q1_skew_idx}",
    )
    ax1.axhline(
        y=median_skew,
        color="black",
        ls="--",
        label=f"Median: {median_skew:.3f} seg {median_skew_idx}",
    )
    ax1.axhline(
        y=q2_skew,
        color="slategray",
        ls="--",
        label=f"Q2 ({percentiles[2]}): {q2_skew:.3f} segm {q2_skew_idx}",
    )
    ax1.legend(loc="lower left")

    q1_rel_power, median_rel_power, q2_rel_power = np.nanquantile(
        rel_power_arr, percentiles, method="nearest"
    )
    q1_rel_power_idx = closest_index(rel_power_arr, q1_rel_power)
    median_rel_power_idx = closest_index(rel_power_arr, median_rel_power)
    q2_rel_power_idx = closest_index(rel_power_arr, q2_rel_power)

    ax2.plot(rel_power_arr, lw=1, color="red")
    ax2.margins(x=0)
    # ax2.set_xlabel("Segment N.")
    ax2.set_ylabel("Relative power")
    ax2.axhline(
        y=q1_rel_power,
        color="slategray",
        ls="--",
        label=f"Q1 ({percentiles[0]}): {q1_rel_power:.3f} seg {q1_rel_power_idx}",
    )
    ax2.axhline(
        y=median_rel_power,
        color="black",
        ls="--",
        label=f"Median: {median_rel_power:.3f} seg {median_rel_power_idx}",
    )
    ax2.axhline(
        y=q2_rel_power,
        color="slategray",
        ls="--",
        label=f"Q2 ({percentiles[2]}): {q2_rel_power:.3f} seg {q2_rel_power_idx}",
    )
    ax2.legend(loc="lower left")

    q1_kurtosis, median_kurtosis, q2_kurtosis = np.nanquantile(
        kurtosis_arr, percentiles, method="nearest"
    )
    q1_kurtosis_idx = closest_index(kurtosis_arr, q1_kurtosis)
    median_kurtosis_idx = closest_index(kurtosis_arr, median_kurtosis)
    q2_kurtosis_idx = closest_index(kurtosis_arr, q2_kurtosis)

    ax3.plot(kurtosis_arr, lw=1, color="blue")
    ax3.margins(x=0)
    # ax3.set_xlabel("Segment N.")
    ax3.set_ylabel("Kurtosis")
    ax3.axhline(
        y=q1_kurtosis,
        color="slategray",
        ls="--",
        label=f"Q1 ({percentiles[0]}): {q1_kurtosis:.3f} seg {q1_kurtosis_idx}",
    )
    ax3.axhline(
        y=median_kurtosis,
        color="black",
        ls="--",
        label=f"Median: {median_kurtosis:.3f} seg {median_kurtosis_idx}",
    )
    ax3.axhline(
        y=q2_kurtosis,
        color="slategray",
        ls="--",
        label=f"Q2 ({percentiles[2]}): {q2_kurtosis:.3f} seg {q2_kurtosis_idx}",
    )
    ax3.legend(loc="lower left")

    fig.supxlabel("Segment N.")
    valid_num = np.count_nonzero(~np.isnan(skew_arr))
    valid_ratio = valid_num / len(skew_arr)
    fig.suptitle(
        title + f" Total: {len(skew_arr)} Valid: {valid_num} ({valid_ratio*100:.1f}%)"
    )


def closest_index(arr, value):
    return np.nanargmin(np.abs(arr - value))


def plot_percentiles(
    signal_segments,
    times_segments,
    clean_arr,
    dirty_arr,
    percentiles=None,
    signal_type="ppg",
    title="",
):
    if percentiles is None:
        percentiles = [0.10, 0.50, 0.90]

    if signal_type == "ppg":
        calc_rel_power = calc_rel_power_ppg
    elif signal_type == "ii":
        calc_rel_power = calc_rel_power_ii
    else:
        raise ValueError("Invalid value for signal_type")

    q1, median, q2 = np.quantile(clean_arr, percentiles, method="nearest")
    q1_idx = closest_index(dirty_arr, q1)
    median_idx = closest_index(dirty_arr, median)
    q2_idx = closest_index(dirty_arr, q2)

    q1_arr = signal_segments[q1_idx]
    q1_times = times_segments[q1_idx]
    q1_arr_skew = calc_skew(q1_arr)
    q1_arr_rel_power = calc_rel_power(q1_arr, q1_times)
    q1_arr_kurtosis = calc_kurtosis(q1_arr)

    median_arr = signal_segments[median_idx]
    median_times = times_segments[median_idx]
    median_arr_skew = calc_skew(median_arr)
    median_arr_rel_power = calc_rel_power(median_arr, median_times)
    median_arr_kurtosis = calc_kurtosis(median_arr)

    q2_arr = signal_segments[q2_idx]
    q2_times = times_segments[q2_idx]
    q2_arr_skew = calc_skew(q2_arr)
    q2_arr_rel_power = calc_rel_power(q2_arr, q2_times)
    q2_arr_kurtosis = calc_kurtosis(q2_arr)

    fig, axes = plt.subplots(nrows=3, figsize=(10, 7), layout="tight")
    ax1, ax2, ax3 = axes

    def time_to_strides(time):
        return (time * fs) / 256

    def strides_to_time(samples):
        return (samples / fs) * 256

    fs = 1 / (q1_times[1] - q1_times[0])

    ax1_label = "".join(
        [
            f"Q1 ({percentiles[0]}): ",
            f"Skew: {q1_arr_skew:.5f} ",
            f"Rel Power: {q1_arr_rel_power:.5f} ",
            f"Kurtosis: {q1_arr_kurtosis:.5f} ",
        ]
    )
    ax1.plot(q1_times, q1_arr, lw=1, color="green", label=ax1_label)
    secax1 = ax1.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    ax1.margins(x=0)
    ax1.legend(loc="upper left")

    ax2_label = "".join(
        [
            f"Median ({percentiles[1]}): ",
            f"Skew: {median_arr_skew:.5f} ",
            f"Rel Power: {median_arr_rel_power:.5f} ",
            f"Kurtosis: {median_arr_kurtosis:.5f} ",
        ]
    )
    ax2.plot(median_times, median_arr, lw=1, color="red", label=ax2_label)
    secax2 = ax2.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    ax2.margins(x=0)
    ax2.legend(loc="upper left")

    ax3_label = "".join(
        [
            f"Q2 ({percentiles[2]}): ",
            f"Skew: {q2_arr_skew:.5f} ",
            f"Rel Power: {q2_arr_rel_power:.5f} ",
            f"Kurtosis: {q2_arr_kurtosis:.5f} ",
        ]
    )
    ax3.plot(q2_times, q2_arr, lw=1, color="blue", label=ax3_label)
    secax3 = ax3.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    ax3.margins(x=0)
    ax3.legend(loc="upper left")

    fig.supylabel("Signal")
    fig.supxlabel("Time")
    fig.suptitle(title)


def filter_segments(
    signal_segments,
    times_segments,
    ranges_dict=None,
    test_results=None,
    signal_type="ppg",
):
    if test_results is None:
        test_results = test_segments(signal_segments, times_segments, signal_type)

    dirty_skew_arr, dirty_rel_power_arr, dirty_kurtosis_arr = test_results[1]

    if ranges_dict is None:
        ranges_dict = {
            "skew": (0.0, 1.0),
            "rel_power": (0.0, 1),
            "kurtosis": (0.0, 1.0),
            "percentiles": True,
        }

    if ranges_dict.get("percentiles", False):
        skew_min, skew_max = np.nanquantile(
            dirty_skew_arr, ranges_dict["skew"], method="nearest"
        )
        rel_power_min, rel_power_max = np.nanquantile(
            dirty_rel_power_arr, ranges_dict["rel_power"], method="nearest"
        )
        kurtosis_min, kurtosis_max = np.nanquantile(
            dirty_kurtosis_arr, ranges_dict["kurtosis"], method="nearest"
        )
    else:
        skew_min, skew_max = ranges_dict["skew"]
        rel_power_min, rel_power_max = ranges_dict["rel_power"]
        kurtosis_min, kurtosis_max = ranges_dict["kurtosis"]

    valid_skew_idxs = (dirty_skew_arr >= skew_min) * (dirty_skew_arr <= skew_max)
    valid_rel_power_idxs = (dirty_rel_power_arr >= rel_power_min) * (
        dirty_rel_power_arr <= rel_power_max
    )
    valid_kurtosis_idxs = (dirty_kurtosis_arr >= kurtosis_min) * (
        dirty_kurtosis_arr <= kurtosis_max
    )
    valid_idxs = valid_skew_idxs * valid_rel_power_idxs * valid_kurtosis_idxs
    print(
        f"{np.count_nonzero(valid_idxs)} out of {len(signal_segments)} {signal_type.upper()} are valid"
    )

    return valid_idxs
