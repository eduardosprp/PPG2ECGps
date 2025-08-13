from matplotlib import pyplot as plt
from . import signal_processing as sproc
from . import signal_reading as sread
import numpy as np
from warnings import catch_warnings, filterwarnings
import logging
from random import randint

logger = logging.getLogger("root")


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

    # Compute FT
    freq, ppg_fft = sproc.sproc.calc_fft(ppg_seg, fs)
    _, ii_fft = sproc.sproc.calc_fft(ii_seg, fs)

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
    ppg_segs, ii_segs, time_segs = sread.read_record_as_segments(record_path)

    ppg_seg = ppg_segs[segment_n]
    ii_seg = ii_segs[segment_n]
    time_seg = time_segs[segment_n]

    fig, axes = plot_ii_ppg(ppg_seg, ii_seg, time_seg)
    fig.suptitle(f"Segment {segment_n}/{len(ppg_segs)}")


def plot_ii_ppg_long_from_record(record_path, from_fraction=0.0, to_fraction=1.0):
    ppg_slice, ii_slice, times_slice = sproc.slice_record_fraction(
        record_path, from_fraction, to_fraction
    )
    fig, axes = plot_ii_ppg(ppg_slice, ii_slice, times_slice, long=True)
    fig.suptitle(f"PPG and II from {from_fraction} to {to_fraction}")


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


def plot_power_metric(signal, time_seg):
    fig, axes = plt.subplots(nrows=2, figsize=(6, 6), layout="tight")
    ax1, ax2 = axes

    # Time domain plots
    ax1.plot(time_seg, signal, lw=1, color="black")
    ax1.margins(x=0)
    ax1.set_ylabel("PPG signal")
    ax1.set_xlabel("Time [s]")

    fs = 1 / (time_seg[1] - time_seg[0])
    freqs, pr = sproc.power_metric(signal, fs=fs)

    ax2.plot(freqs, pr, lw=1, color="blue")
    ax2.margins(x=0)
    ax2.set_ylabel("pr")
    ax2.set_xlabel("Time [s]")


def plot_signal_analysis(signal, time_seg, plot_spd=False, signal_type="ppg", title=""):
    # Create figure with custom layout using gridspec
    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])

    # Create axes - top spans both columns
    ax1 = fig.add_subplot(gs[0, :])  # Top row, spans all columns
    ax3 = fig.add_subplot(gs[1, 0])  # Bottom left
    ax4 = fig.add_subplot(gs[1, 1])  # Bottom right

    # Plot signal on top axes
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

    # Plot histogram on bottom left
    hist, bin_edges = np.histogram(signal, 2**5, density=True)
    ax3.step(bin_edges[:-1], hist, lw=1, color="green")
    ax3.margins(x=0)
    ax3.set_ylabel("Frequency")
    ax3.set_xlabel("Signal")

    # Compute and plot power ratio on bottom right
    freq, power_ratio = sproc.power_metric(signal, fs=fs)
    pos_freq = freq > 0
    ax4.plot(freq[pos_freq], np.abs(power_ratio[pos_freq]), lw=1, color="blue")
    ax4.set_ylabel(f"{sproc.POWER_RATIO_METRIC.upper()}")
    ax4.set_xlabel("Frequency [Hz]")
    ax4.margins(x=0)

    relevant_freqs = (5, 15) if signal_type == "ii" else (1, 10)
    ax4.axvline(
        relevant_freqs[0], color="red", ls="--", label=f"{relevant_freqs[0]} Hz"
    )
    ax4.axvline(
        relevant_freqs[1], color="red", ls="--", label=f"{relevant_freqs[1]} Hz"
    )

    # Calculate and display statistics
    skew = sproc.calc_skew(signal)
    kurtosis = sproc.calc_kurtosis(signal)
    if signal_type == "ppg":
        power_ratio = sproc.calc_power_ratio_ppg(signal, time_seg)
    else:
        power_ratio = sproc.calc_power_ratio_ii(signal, time_seg)

    fig.suptitle(title)
    ax3.set_title(f"Signal Histogram; Skewness: {skew:.5f}, Kurtosis: {kurtosis:.5f}")
    ax4.set_title(
        f"{sproc.POWER_RATIO_METRIC.upper()}; Relative power: {power_ratio:.5f}"
    )

    plt.tight_layout()


def plot_histograms(test_results, ranges_dict, title=""):
    clean_skew_arr, clean_power_ratio_arr, clean_kurtosis_arr = test_results[0]
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]

    skew_quantiles, power_ratio_quantiles, kurtosis_quantiles = sproc.find_percentiles(
        test_results, ranges_dict
    )
    q1_skew, median_skew, q2_skew = skew_quantiles
    q1_power_ratio, median_power_ratio, q2_power_ratio = power_ratio_quantiles
    q1_kurtosis, median_kurtosis, q2_kurtosis = kurtosis_quantiles

    kurtosis_99 = np.quantile(clean_kurtosis_arr, 0.99, method="nearest")

    skew_hist, skew_bin_edges = np.histogram(clean_skew_arr, "auto", density=True)
    power_ratio_hist, power_ratio_bin_edges = np.histogram(
        clean_power_ratio_arr, "auto", density=True
    )
    kurtosis_hist, kurtosis_bin_edges = np.histogram(
        clean_kurtosis_arr[clean_kurtosis_arr < kurtosis_99], "auto", density=True
    )

    valid_ratios = sproc.calc_valid_ratios(test_results, ranges_dict)
    n_segs = len(dirty_skew_arr)
    (
        valid_skew_ratio,
        valid_power_ratio_ratio,
        valid_kurtosis_ratio,
        valid_total_ratio,
    ) = valid_ratios
    valid_skew_n, valid_power_ratio_n, valid_kurtosis_n, valid_total_n = (
        n_segs * np.array(valid_ratios).astype(np.uint)
    )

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
        label=f"Q1 ({ranges_dict['skew'][0]}): {q1_skew:.3f}",
    )
    ax1.axvline(
        q2_skew,
        color="slategray",
        ls="--",
        label=f"Q2 ({ranges_dict['skew'][1]}): {q2_skew:.3f}",
    )
    ax1.legend(loc="upper right")
    ax1.set_title(f"Skew {valid_skew_n}/{n_segs} ({100*valid_skew_ratio:.1f}%)")

    ax2.step(power_ratio_bin_edges[:-1], power_ratio_hist, lw=2, color="red")
    ax2.margins(x=0)
    ax2.set_xlabel("Relative signal power")
    ax2.set_ylabel("Frequency density")
    ax2.axvline(
        median_power_ratio,
        color="black",
        ls="--",
        label=f"Median: {median_power_ratio:.3f}",
    )
    ax2.axvline(
        q1_power_ratio,
        color="slategray",
        ls="--",
        label=f"Q1 ({ranges_dict['power_ratio'][0]}): {q1_power_ratio:.3f}",
    )
    ax2.axvline(
        q2_power_ratio,
        color="slategray",
        ls="--",
        label=f"Q2 ({ranges_dict['power_ratio'][1]}): {q2_power_ratio:.3f}",
    )
    ax2.legend(loc="upper right")
    ax2.set_title(
        f"Power ratio {valid_power_ratio_n}/{n_segs} ({100*valid_power_ratio_ratio:.1f}%)"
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
        label=f"Q1 ({ranges_dict['kurtosis'][0]}): {q1_kurtosis:.3f}",
    )
    # ax3.axvline(
    #     q2_kurtosis,
    #     color="slategray",
    #     ls="--",
    #     label=f"Q2 ({ranges_dict['kurtosis'][1]}): {q2_kurtosis:.3f}",
    # )
    ax3.legend(loc="upper right")
    ax3.set_title(
        f"Kurtosis {valid_kurtosis_n}/{n_segs} ({100*valid_kurtosis_ratio:.1f}%)"
    )

    fig.suptitle(
        title + f" Valid: {valid_total_n}/{n_segs} ({100*valid_total_ratio:.1f}%)"
    )


def plot_statistics(test_results, ranges_dict, title="", margin_factor=0.5):
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]

    percentiles = sproc.find_percentiles(test_results, ranges_dict)

    skew_quantiles, power_ratio_quantiles, kurtosis_quantiles = percentiles
    q1_skew, median_skew, q2_skew = skew_quantiles
    q1_power_ratio, median_power_ratio, q2_power_ratio = power_ratio_quantiles
    q1_kurtosis, median_kurtosis, q2_kurtosis = kurtosis_quantiles

    skew_idxs, power_ratio_idxs, kurtosis_idxs = sproc.find_percentiles_idx(
        test_results, percentiles
    )
    q1_skew_idx, median_skew_idx, q2_skew_idx = skew_idxs
    q1_power_ratio_idx, median_power_ratio_idx, q2_power_ratio_idx = power_ratio_idxs
    q1_kurtosis_idx, median_kurtosis_idx, q2_kurtosis_idx = kurtosis_idxs

    n_segs = len(dirty_skew_arr)
    _, _, _, valid_ratio = sproc.calc_valid_ratios(test_results, ranges_dict)
    valid_num = np.uint(valid_ratio * n_segs)

    skew_mask = np.logical_not(
        (dirty_skew_arr >= q1_skew) * (dirty_skew_arr <= q2_skew)
    )
    power_mask = np.logical_not(
        (dirty_power_ratio_arr >= q1_power_ratio)
        * (dirty_power_ratio_arr <= q2_power_ratio)
    )
    kurtosis_mask = np.logical_not(
        (dirty_kurtosis_arr >= q1_kurtosis) * (dirty_kurtosis_arr <= q2_kurtosis)
    )

    clean_skew_arr = dirty_skew_arr.copy()
    clean_power_ratio_arr = dirty_power_ratio_arr.copy()
    clean_kurtosis_arr = dirty_kurtosis_arr.copy()

    clean_skew_arr[skew_mask] = np.nan
    clean_power_ratio_arr[power_mask] = np.nan
    clean_kurtosis_arr[kurtosis_mask] = np.nan

    fig, axes = plt.subplots(nrows=3, figsize=(10, 6), layout="tight")
    ax1, ax2, ax3 = axes

    skew_margins = margin_factor * (
        np.nanmax(clean_skew_arr) - np.nanmin(clean_skew_arr)
    )
    ax1.plot(dirty_skew_arr, lw=1, color="green", alpha=0.5)
    ax1.plot(clean_skew_arr, lw=1, color="green")
    ax1.set_ylim(
        np.nanmin(clean_skew_arr) - skew_margins,
        np.nanmax(clean_skew_arr) + skew_margins,
    )
    ax1.margins(x=0)
    ax1.set_ylabel("Skew")
    ax1.axhline(
        y=q1_skew,
        color="slategray",
        ls="--",
        label=f"Q1 ({ranges_dict['skew'][0]}): {q1_skew:.3f} seg {q1_skew_idx}",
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
        label=f"Q2 ({ranges_dict['skew'][1]}): {q2_skew:.3f} segm {q2_skew_idx}",
    )
    ax1.legend(loc="lower left")

    power_ratio_margins = margin_factor * (
        np.nanmax(clean_power_ratio_arr) - np.nanmin(clean_power_ratio_arr)
    )
    ax2.plot(dirty_power_ratio_arr, lw=1, color="red", alpha=0.3)
    ax2.plot(clean_power_ratio_arr, lw=1, color="red")
    ax2.set_ylim(
        np.nanmin(clean_power_ratio_arr) - power_ratio_margins,
        np.nanmax(clean_power_ratio_arr) + power_ratio_margins,
    )
    ax2.margins(x=0)
    ax2.set_ylabel("Relative power")
    ax2.axhline(
        y=q1_power_ratio,
        color="slategray",
        ls="--",
        label=f"Q1 ({ranges_dict['power_ratio'][0]}): {q1_power_ratio:.3f} seg {q1_power_ratio_idx}",
    )
    ax2.axhline(
        y=median_power_ratio,
        color="black",
        ls="--",
        label=f"Median: {median_power_ratio:.3f} seg {median_power_ratio_idx}",
    )
    ax2.axhline(
        y=q2_power_ratio,
        color="slategray",
        ls="--",
        label=f"Q2 ({ranges_dict['power_ratio'][1]}): {q2_power_ratio:.3f} seg {q2_power_ratio_idx}",
    )
    ax2.legend(loc="lower left")

    kurtosis_margins = margin_factor * (
        np.nanmax(clean_kurtosis_arr) - np.nanmin(clean_kurtosis_arr)
    )
    ax3.plot(dirty_kurtosis_arr, lw=1, color="blue", alpha=0.3)
    ax3.plot(clean_kurtosis_arr, lw=1, color="blue")
    ax3.set_ylim(
        np.nanmin(clean_kurtosis_arr) - kurtosis_margins,
        np.nanmax(clean_kurtosis_arr) + kurtosis_margins,
    )
    ax3.margins(x=0)
    ax3.set_ylabel("Kurtosis")
    ax3.axhline(
        y=q1_kurtosis,
        color="slategray",
        ls="--",
        label=f"Q1 ({ranges_dict['kurtosis'][0]}): {q1_kurtosis:.3f} seg {q1_kurtosis_idx}",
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
        label=f"Q2 ({ranges_dict['kurtosis'][1]}): {q2_kurtosis:.3f} seg {q2_kurtosis_idx}",
    )
    ax3.legend(loc="lower left")

    fig.supxlabel("Segment N.")

    fig.suptitle(
        title + f" Total: {n_segs} Valid: {valid_num} ({valid_ratio*100:.1f}%)"
    )


def plot_percentiles(
    signal_segments,
    times_segments,
    test_results,
    ranges_dict,
    metric,
):
    dirty_skew_arr, dirty_power_ratio_arr, dirty_kurtosis_arr = test_results[1]
    metrics_dict = {"skew": 0, "power_ratio": 1, "kurtosis": 2}
    percentiles = sproc.find_percentiles(test_results, ranges_dict)
    percentiles_idxs = sproc.find_percentiles_idx(test_results, percentiles)

    q1_idx, median_idx, q2_idx = percentiles_idxs[metrics_dict[metric]]
    q1_arr, median_arr, q2_arr = (
        signal_segments[q1_idx],
        signal_segments[median_idx],
        signal_segments[q2_idx],
    )
    q1_times, median_times, q2_times = (
        times_segments[q1_idx],
        times_segments[median_idx],
        times_segments[q2_idx],
    )
    q1_skew, median_skew, q2_skew = (
        dirty_skew_arr[q1_idx],
        dirty_skew_arr[median_idx],
        dirty_skew_arr[q2_idx],
    )
    q1_power_ratio, median_power_ratio, q2_power_ratio = (
        dirty_power_ratio_arr[q1_idx],
        dirty_power_ratio_arr[median_idx],
        dirty_power_ratio_arr[q2_idx],
    )
    q1_kurtosis, median_kurtosis, q2_kurtosis = (
        dirty_kurtosis_arr[q1_idx],
        dirty_kurtosis_arr[median_idx],
        dirty_kurtosis_arr[q2_idx],
    )

    # Calculate percentile ranks (ignoring NaNs)
    q1_skew_rank = sproc.percentile_rank(dirty_skew_arr, q1_skew)
    q1_power_rank = sproc.percentile_rank(dirty_power_ratio_arr, q1_power_ratio)
    q1_kurtosis_rank = sproc.percentile_rank(dirty_kurtosis_arr, q1_kurtosis)

    median_skew_rank = sproc.percentile_rank(dirty_skew_arr, median_skew)
    median_power_rank = sproc.percentile_rank(dirty_power_ratio_arr, median_power_ratio)
    median_kurtosis_rank = sproc.percentile_rank(dirty_kurtosis_arr, median_kurtosis)

    q2_skew_rank = sproc.percentile_rank(dirty_skew_arr, q2_skew)
    q2_power_rank = sproc.percentile_rank(dirty_power_ratio_arr, q2_power_ratio)
    q2_kurtosis_rank = sproc.percentile_rank(dirty_kurtosis_arr, q2_kurtosis)

    fig, axes = plt.subplots(nrows=3, figsize=(12, 7), layout="constrained")
    ax1, ax2, ax3 = axes

    def time_to_strides(time):
        return (time * fs) / 256

    def strides_to_time(samples):
        return (samples / fs) * 256

    fs = 1 / (q1_times[1] - q1_times[0])

    # Define labels with percentile ranks
    ax1_label = (
        f"Seg {q1_idx} Q1 ({ranges_dict[metric][0]})\n"
        f"Skew: {q1_skew:.5f} ({q1_skew_rank:.3f})\n"
        f"Rel Power: {q1_power_ratio:.5f} ({q1_power_rank:.3f})\n"
        f"Kurtosis: {q1_kurtosis:.5f} ({q1_kurtosis_rank:.3f})"
    )
    ax2_label = (
        f"Seg {median_idx} Median\n"
        f"Skew: {median_skew:.5f} ({median_skew_rank:.3f})\n"
        f"Rel Power: {median_power_ratio:.5f} ({median_power_rank:.3f})\n"
        f"Kurtosis: {median_kurtosis:.5f} ({median_kurtosis_rank:.3f})"
    )
    ax3_label = (
        f"Seg {q2_idx} Q2 ({ranges_dict[metric][1]})\n"
        f"Skew: {q2_skew:.5f} ({q2_skew_rank:.3f})\n"
        f"Rel Power: {q2_power_ratio:.5f} ({q2_power_rank:.3f})\n"
        f"Kurtosis: {q2_kurtosis:.5f} ({q2_kurtosis_rank:.3f})"
    )

    # Plot signals
    ax1.plot(q1_times, q1_arr, lw=1, color="green")
    secax1 = ax1.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    ax1.margins(x=0)

    ax2.plot(median_times, median_arr, lw=1, color="red")
    secax2 = ax2.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    ax2.margins(x=0)

    ax3.plot(q2_times, q2_arr, lw=1, color="blue")
    secax3 = ax3.secondary_xaxis("top", functions=(time_to_strides, strides_to_time))
    ax3.margins(x=0)

    # Add labels to the right (with bbox for better readability)
    fig.text(
        0.95,
        0.80,
        ax1_label,
        ha="left",
        va="center",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.7),
    )
    fig.text(
        0.95,
        0.50,
        ax2_label,
        ha="left",
        va="center",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.7),
    )
    fig.text(
        0.95,
        0.20,
        ax3_label,
        ha="left",
        va="center",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.7),
    )

    fig.supylabel("Signal")
    fig.supxlabel("Time")
    fig.suptitle(f"{metric} percentiles")
    plt.show()


def plot_accepted(test_results, ranges_dict, title="", margin_factor=0.5):
    skew_arr, power_ratio_arr, kurtosis_arr = test_results[1]

    percentiles = sproc.find_percentiles(test_results, ranges_dict)

    skew_quantiles, power_ratio_quantiles, kurtosis_quantiles = percentiles
    q1_skew, median_skew, q2_skew = skew_quantiles
    q1_power_ratio, median_power_ratio, q2_power_ratio = power_ratio_quantiles
    q1_kurtosis, median_kurtosis, q2_kurtosis = kurtosis_quantiles

    skew_idxs, power_ratio_idxs, kurtosis_idxs = sproc.find_percentiles_idx(
        test_results, percentiles
    )
    q1_skew_idx, median_skew_idx, q2_skew_idx = skew_idxs
    q1_power_ratio_idx, median_power_ratio_idx, q2_power_ratio_idx = power_ratio_idxs
    q1_kurtosis_idx, median_kurtosis_idx, q2_kurtosis_idx = kurtosis_idxs

    n_segs = len(skew_arr)
    _, _, _, valid_ratio = sproc.calc_valid_ratios(test_results, ranges_dict)
    valid_num = np.uint(valid_ratio * n_segs)

    skew_arr = (skew_arr >= q1_skew) * (skew_arr <= q2_skew)
    power_ratio_arr = (power_ratio_arr >= q1_power_ratio) * (
        power_ratio_arr <= q2_power_ratio
    )
    kurtosis_arr = (kurtosis_arr >= q1_kurtosis) * (kurtosis_arr <= q2_kurtosis)

    fig, axes = plt.subplots(nrows=4, figsize=(12, 8), layout="tight")
    ax1, ax2, ax3, ax4 = axes

    # Plot Skew
    ax1.plot(skew_arr, lw=0.2, color="green")
    ax1.margins(x=0, y=0.5)
    ax1.tick_params(left=False, labelleft=False)

    # Plot Relative Power
    ax2.plot(power_ratio_arr, lw=0.2, color="red")
    ax2.margins(x=0, y=0.5)
    ax2.tick_params(left=False, labelleft=False)

    # Plot Kurtosis
    ax3.plot(kurtosis_arr, lw=0.2, color="blue")
    ax3.margins(x=0, y=0.5)
    ax3.tick_params(left=False, labelleft=False)

    # Plot Combined (All)
    ax4.plot(kurtosis_arr * power_ratio_arr * skew_arr, lw=0.2, color="black")
    ax4.margins(x=0, y=0.5)
    ax4.tick_params(left=False, labelleft=False)

    fig.supxlabel("Segment N.")
    fig.suptitle(
        title + f" Total: {n_segs} Valid: {valid_num} ({valid_ratio*100:.1f}%)"
    )


def saturation_analysis(sig_seg, time_seg, sig_type, title=""):
    fig, (ax1, ax2) = plt.subplots(nrows=2, layout="tight")
    try:
        with catch_warnings():
            filterwarnings("error", category=RuntimeWarning)
            skew = sproc.calc_skew(sig_seg)
            kurtosis = sproc.calc_kurtosis(sig_seg)
    except Exception as e:
        skew = 0
        kurtosis = 0
    zero_sequence_idx, sequence_length, _ = sproc.find_largest_equal_sequence(sig_seg)
    ax1.plot(time_seg, sig_seg, color="black")
    ax1.set_title(f"Skew: {skew:.5f} Kurtosis: {kurtosis:.5f}")
    ax1.axvline(
        time_seg[zero_sequence_idx],
        color="red",
        ls="--",
        label=f"{sequence_length} zeros",
    )
    ax1.margins(0, 0)
    ax1.legend(loc="upper right")

    sig_ft = sproc.normalize_signal(sig_seg)
    fs = 1 / (time_seg[1] - time_seg[0])
    freq, sig_ft = sproc.calc_fft(sig_ft, fs)
    sig_ft = np.abs(sig_ft)
    relevant_freqs = (5, 15) if sig_type == "ii" else (1, 10)
    psd = sproc.calc_power_ratio_dict(sig_seg, time_seg, relevant_freqs, "psd")
    ft_ratio = sproc.calc_power_ratio_dict(sig_seg, time_seg, relevant_freqs, "ft")
    period_ratio = sproc.calc_power_ratio_dict(
        sig_seg, time_seg, relevant_freqs, "period"
    )

    ax2.plot(freq, sig_ft, color="blue")
    ax2.axvline(
        relevant_freqs[0], color="red", ls="--", label=f"{relevant_freqs[0]} Hz"
    )
    ax2.axvline(
        relevant_freqs[1], color="red", ls="--", label=f"{relevant_freqs[1]} Hz"
    )
    ax2.legend(loc="upper right")
    ax2.set_title(f"PSD: {psd:.4f} FT: {ft_ratio:.4f} Period: {period_ratio:.4f}")

    fig.suptitle(title)
    return fig, (ax1, ax2)


def plot_metrics(rmse_list, p_list, dtw_list, title=""):
    # Create figure with three subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5), layout="tight")

    # Calculate statistics for each metric
    stats = {
        "rmse": {"mean": np.mean(rmse_list), "std": np.std(rmse_list)},
        "pearson": {"mean": np.mean(p_list), "std": np.std(p_list)},
        "dtw": {"mean": np.mean(dtw_list), "std": np.std(dtw_list)},
    }

    # ----- RMSE Plot -----
    ax1.hist(rmse_list, color="skyblue", edgecolor="black", alpha=0.7, density=True)
    # Mean line (solid red)
    ax1.axvline(
        stats["rmse"]["mean"],
        color="red",
        linestyle="-",
        linewidth=2,
        label=f'Mean: {stats["rmse"]["mean"]:.4f}',
    )
    # ±1 SD lines (dashed black)
    ax1.axvline(
        stats["rmse"]["mean"] + stats["rmse"]["std"],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f'±1 SD: {stats["rmse"]["std"]:.4f}',
    )
    ax1.axvline(
        stats["rmse"]["mean"] - stats["rmse"]["std"],
        color="black",
        linestyle="--",
        linewidth=1.5,
    )
    ax1.set_title("RMSE Distribution", fontsize=12, pad=10)
    ax1.set_xlabel("RMSE Value")
    ax1.set_ylabel("Density")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.2)

    # ----- Pearson Correlation Plot -----
    ax2.hist(p_list, color="salmon", edgecolor="black", alpha=0.7, density=True)
    # Mean line (solid blue)
    ax2.axvline(
        stats["pearson"]["mean"],
        color="blue",
        linestyle="-",
        linewidth=2,
        label=f'Mean: {stats["pearson"]["mean"]:.4f}',
    )
    # ±1 SD lines (dashed black)
    ax2.axvline(
        stats["pearson"]["mean"] + stats["pearson"]["std"],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f'±1 SD: {stats["pearson"]["std"]:.4f}',
    )
    ax2.axvline(
        stats["pearson"]["mean"] - stats["pearson"]["std"],
        color="black",
        linestyle="--",
        linewidth=1.5,
    )
    ax2.set_title("Pearson Correlation", fontsize=12, pad=10)
    ax2.set_xlabel("Correlation Coefficient")
    ax2.set_ylabel("Density")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, alpha=0.2)

    # ----- DTW Distance Plot -----
    ax3.hist(
        dtw_list,
        color="lightgreen",
        edgecolor="black",
        alpha=0.7,
        density=True,
    )
    # Mean line (solid purple)
    ax3.axvline(
        stats["dtw"]["mean"],
        color="purple",
        linestyle="-",
        linewidth=2,
        label=f'Mean: {stats["dtw"]["mean"]:.4f}',
    )
    # ±1 SD lines (dashed black)
    ax3.axvline(
        stats["dtw"]["mean"] + stats["dtw"]["std"],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f'±1 SD: {stats["dtw"]["std"]:.4f}',
    )
    ax3.axvline(
        stats["dtw"]["mean"] - stats["dtw"]["std"],
        color="black",
        linestyle="--",
        linewidth=1.5,
    )
    ax3.set_title("Dynamic Time Warping", fontsize=12, pad=10)
    ax3.set_xlabel("DTW Distance")
    ax3.set_ylabel("Density")
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(True, alpha=0.2)

    fig.suptitle(title, y=1.02)

def plot_signal_comparison(ecg_real, ecg_est, ppg, times=None, fs=125, title=""):
    fig, axes = plt.subplots(nrows=2, ncols=2, layout="tight", figsize=(14, 7))
    (ax1, ax2), (ax3, ax4) = axes

    n = len(ecg_real)
    if times is None:
        times = np.arange(n) / fs
    else:
        fs = 1 / (times[1] - times[0])

    freq, fft_ecg_real = sproc.power_metric(ecg_real, fs=fs)
    freq, fft_ecg_est = sproc.power_metric(ecg_est, fs=fs)
    freq, fft_ppg = sproc.power_metric(ppg, fs=fs)
    pos_freq = freq > 0
    
    ax1.plot(times, ecg_real, color="tab:blue", label="Real")
    ax1.plot(times, ecg_est, color="tab:orange", label="Estimated")
    ax1.set_xlabel("Times [s]")
    ax1.legend(loc="upper right")
    ax1.grid()
    ax1.margins(x=0)
    ax1.set_title("ECG")

    skew_ecg_real = sproc.calc_skew(ecg_real)
    power_ratio_ecg_real = sproc.calc_power_ratio_ii(ecg_real, times)
    kurtosis_ecg_real = sproc.calc_kurtosis(ecg_real)
    dtw_ecg = sproc.calc_dtw(ecg_real, ecg_est).distance

    skew_ecg_est = sproc.calc_skew(ecg_est)
    power_ratio_ecg_est = sproc.calc_power_ratio_ii(ecg_est, times)
    kurtosis_ecg_est = sproc.calc_kurtosis(ecg_est)

    ecg_real_label = "".join(
        [
            "Real\n",
            f"S: {skew_ecg_real:.3f}\n",
            f"K: {kurtosis_ecg_real:.3f}\n",
            f"PR: {power_ratio_ecg_real:.3f}\n",
            f"DTW: {dtw_ecg:.3f}\n",
        ]
    )
    ecg_est_label = "".join(
        [
            "Estimated\n",
            f"S: {skew_ecg_est:.3f}\n",
            f"K: {kurtosis_ecg_est:.3f}\n",
            f"PR: {power_ratio_ecg_est:.3f}\n",
        ]
    )
    ax2.plot(
        freq[pos_freq],
        fft_ecg_real[pos_freq],
        color="tab:blue",
        label=ecg_real_label
    )
    ax2.plot(
        freq[pos_freq],
        fft_ecg_est[pos_freq],
        color="tab:orange",
        label=ecg_est_label
    )
    ax2.axvline(
        5, color="red", ls="--", label=f"{5} Hz"
    )
    ax2.axvline(
        15, color="red", ls="--", label=f"{15} Hz"
    )
    ax2.set_xlabel("Frequencies [Hz]")
    ax2.legend(loc="upper right")
    ax2.grid()
    ax2.margins(x=0)
    ax2.set_title("Power transform of ECG")

    ax3.plot(times, ppg, color="tab:red", label="PPG")
    ax3.set_xlabel("Times [s]")
    ax3.legend(loc="upper right")
    ax3.grid()
    ax3.margins(x=0)
    ax3.set_title("PPG")

    skew_ppg = sproc.calc_skew(ppg)
    power_ratio_ppg = sproc.calc_power_ratio_ppg(ppg, times)
    kurtosis_ppg = sproc.calc_kurtosis(ppg)

    ppg_label = "".join(
        [
            "PPG\n",
            f"S: {skew_ppg:.3f}\n",
            f"K: {kurtosis_ppg:.3f}\n",
            f"PR: {power_ratio_ppg:.3f}\n",
        ]
    )
    ax4.plot(freq[pos_freq], fft_ppg[pos_freq], color="tab:red", label=ppg_label)
    ax4.axvline(
        1, color="red", ls="--", label=f"{1} Hz"
    )
    ax4.axvline(
        10, color="red", ls="--", label=f"{10} Hz"
    )
    ax4.set_xlabel("Frequencies [Hz]")
    ax4.legend(loc="upper right")
    ax4.grid()
    ax4.margins(x=0)
    ax4.set_title("Power transform of PPG")

    fig.suptitle("")

def plot_highest_and_lowest_signals(signal_names_list, metric_list, results_path, idx=-1):
    highest_metric_arq, lowest_metric_arq = sproc.find_highest_and_lowest_signals(
        signal_names_list, metric_list, results_path
    )
    
    highest_metric_ii_segs = highest_metric_arq["ii_segments"]
    highest_metric_estimated_ii_segs = highest_metric_arq["estimated_ii_segments"]
    highest_metric_ppg_segs = highest_metric_arq["ppg_segments"]

    highest_metric_rmse, highest_metric_p, highest_metric_dtw = calc_metrics_segments()
    
    lowest_metric_ii_segs = lowest_metric_arq["ii_segments"]
    lowest_metric_estimated_ii_segs = lowest_metric_arq["estimated_ii_segments"]
    lowest_metric_ppg_segs = lowest_metric_arq["ppg_segments"]

    if idx is None:
        idx = randint(0, len(highest_metric_ii_segs) - 1)
    
    highest_metric_ii_segment = highest_metric_ii_segs[idx]
    highest_metric_estimated_ii_segment = highest_metric_estimated_ii_segs[idx]
    highest_metric_ppg_segment = highest_metric_ppg_segs[idx]
    plot_signal_comparison(
        highest_metric_ii_segment, highest_metric_estimated_ii_segment, highest_metric_ppg_segment
    )

    lowest_metric_ii_segment = lowest_metric_ii_segs[idx]
    lowest_metric_estimated_ii_segment = lowest_metric_estimated_ii_segs[idx]
    lowest_metric_ppg_segment = lowest_metric_ppg_segs[idx]
    plot_signal_comparison(
        lowest_metric_ii_segment, lowest_metric_estimated_ii_segment, lowest_metric_ppg_segment
    )