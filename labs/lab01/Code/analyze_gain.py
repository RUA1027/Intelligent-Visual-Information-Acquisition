r"""
Analyze the gain sweep: exposure fixed at 12000 us, camera RGB8 output.

Input:  ..\Images\exposure=12000\gain_<g>_exposure_12000_<n>.png
Output: ..\Analysis\gain_summary.csv
        ..\Analysis\gain_ptc.csv
        ..\Analysis\figures\gain_*.png

The gain values are the camera Gain setting in dB; the linear gain factor is
taken as g = 10^(dB/20).
"""

import csv
import glob
import os
import re

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GROUP_DIR = os.path.dirname(SCRIPT_DIR)
GAIN_DIR = os.path.join(GROUP_DIR, "Images", "exposure=12000")
OUT_DIR = os.path.join(GROUP_DIR, "Analysis")
FIG_DIR = os.path.join(OUT_DIR, "figures")

FRAMES = 30
CHANNEL_NAMES = ("R", "G", "B")
CHANNEL_COLORS = {"R": "tab:red", "G": "tab:green", "B": "tab:blue"}
SAT_LEVEL = 255


def load(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def gain_series():
    series = {}
    pattern = os.path.join(GAIN_DIR, "gain_*_exposure_12000_*.png")
    for path in glob.glob(pattern):
        match = re.search(r"gain_(\d+)_exposure_12000_(\d+)\.png$",
                          os.path.basename(path))
        if match:
            series.setdefault(int(match.group(1)), []).append(path)
    return {gain: sorted(paths) for gain, paths in sorted(series.items())}


def temporal_stats(files):
    n = min(FRAMES, len(files))
    files = files[:n]
    acc = acc_sq = None
    sat = None
    for path in files:
        image = load(path).astype(np.float32)
        if acc is None:
            acc = np.zeros_like(image)
            acc_sq = np.zeros_like(image)
            sat = np.zeros(image.shape[:2], dtype=bool)
        acc += image
        acc_sq += image * image
        sat |= (image >= SAT_LEVEL).any(axis=2)
    mean = acc / n
    var = np.clip(acc_sq / n - mean * mean, 0.0, None)
    valid = [~sat & (mean[:, :, channel] < SAT_LEVEL - 0.5)
             for channel in range(3)]
    frame_means = np.empty((n, 3), dtype=np.float64)
    for index, path in enumerate(files):
        image = load(path)
        for channel in range(3):
            frame_means[index, channel] = image[:, :, channel][valid[channel]].mean()
    se = frame_means.std(axis=0) / np.sqrt(n)
    return mean, var, sat, se


def linear_fit(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    ss_res = float((residual ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return slope, intercept, 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def power_fit(x, y):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    residual = np.log(y) - (slope * np.log(x) + intercept)
    ss_res = float((residual ** 2).sum())
    ss_tot = float(((np.log(y) - np.log(y).mean()) ** 2).sum())
    return slope, float(np.exp(intercept)), 1.0 - ss_res / ss_tot


def weighted_linear_fit(x, y, weights):
    w = weights / weights.sum()
    slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(w))
    fitted = slope * x + intercept
    ss_res = float(((y - fitted) ** 2 * w).sum())
    ss_tot = float(((y - (y * w).sum()) ** 2 * w).sum())
    return slope, intercept, 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def plot_gain_examples(series, gains, n_cols=3, scale=4):
    chosen = [gains[i] for i in (0, 5, 11, 17, 20, 23)]
    fig, axes = plt.subplots(1, n_cols * 2, figsize=(15, 4))
    for index, gain in enumerate(chosen):
        image = load(series[gain][0])
        image = image[::scale, ::scale]
        axes[index].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[index].set_title("{} dB".format(gain))
        axes[index].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_examples.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    series = gain_series()
    if not series:
        print("No gain data found under", GAIN_DIR)
        return 1
    gains = sorted(series)
    print("Gains found:", gains)

    summary = []
    pooled_bins = {name: [np.zeros(64), np.zeros(64), np.zeros(64)]
                   for name in CHANNEL_NAMES}
    per_gain_ptc = {}
    for gain in gains:
        mean, var, sat, se = temporal_stats(series[gain])
        valid = ~sat
        for channel, name in enumerate(CHANNEL_NAMES):
            channel_mean = mean[:, :, channel]
            channel_var = var[:, :, channel]
            ok = valid & (channel_mean < SAT_LEVEL - 0.5)
            summary.append([gain, name,
                            float(channel_mean[ok].mean()), float(se[channel]),
                            float(np.sqrt(channel_var[ok].mean())),
                            float(channel_mean[ok].std()),
                            100.0 * float(sat.mean()), int(ok.sum())])
            index = np.clip((channel_mean[ok] / 4.0).astype(np.int32), 0, 63)
            counts, sum_mean, sum_var = pooled_bins[name]
            pooled_bins[name][0] = counts + np.bincount(index, minlength=64)
            pooled_bins[name][1] = sum_mean + np.bincount(
                index, weights=channel_mean[ok].astype(np.float64),
                minlength=64)
            pooled_bins[name][2] = sum_var + np.bincount(
                index, weights=channel_var[ok].astype(np.float64),
                minlength=64)
        ok_g = (~sat) & (mean[:, :, 1] < SAT_LEVEL - 0.5)
        index = np.clip((mean[:, :, 1][ok_g] / 4.0).astype(np.int32), 0, 63)
        per_gain_ptc[gain] = (
            np.bincount(index, minlength=64),
            np.bincount(index, weights=mean[:, :, 1][ok_g].astype(np.float64),
                        minlength=64),
            np.bincount(index, weights=var[:, :, 1][ok_g].astype(np.float64),
                        minlength=64))
        print("  gain {:>2} dB done".format(gain))

    with open(os.path.join(OUT_DIR, "gain_summary.csv"), "w", newline="",
              encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["gain_db", "channel", "mean_DN8", "mean_stderr_DN8",
                         "temporal_std_DN8", "spatial_std_DN8", "sat_pct",
                         "valid_pixels"])
        for row in summary:
            writer.writerow([row[0], row[1], "{:.2f}".format(row[2]),
                             "{:.4f}".format(row[3]),
                             "{:.3f}".format(row[4]),
                             "{:.2f}".format(row[5]),
                             "{:.2f}".format(row[6]), row[7]])

    summary_by_gain = {}
    for row in summary:
        summary_by_gain.setdefault(row[0], {})[row[1]] = row

    x_db = np.array(gains, dtype=float)
    x_factor = 10.0 ** (x_db / 20.0)
    means = {name: np.array([summary_by_gain[g][name][2] for g in gains])
             for name in CHANNEL_NAMES}
    stderrs = {name: np.array([summary_by_gain[g][name][3] for g in gains])
               for name in CHANNEL_NAMES}
    stds = {name: np.array([summary_by_gain[g][name][4] for g in gains])
            for name in CHANNEL_NAMES}
    sat_pct = np.array([summary_by_gain[g]["G"][6] for g in gains])

    linear_range = x_db <= 15.0
    print("\nLinear fit mean vs gain (dB), gains 1..15 dB:")
    for name in CHANNEL_NAMES:
        slope, intercept, r2 = linear_fit(x_db[linear_range],
                                          means[name][linear_range])
        print("  {}: mean = {:.3f}*dB + {:.2f}, R2={:.4f}".format(
            name, slope, intercept, r2))

    power_fits = {}
    print("Power fit mean vs linear factor g = 10^(dB/20), gains 1..15 dB:")
    for name in CHANNEL_NAMES:
        slope, amplitude, r2 = power_fit(x_factor[linear_range],
                                         means[name][linear_range])
        power_fits[name] = (slope, amplitude, r2)
        print("  {}: mean = {:.2f} * g^{:.3f}, R2={:.4f}".format(
            name, amplitude, slope, r2))

    onset_1pct = next((g for g in gains if sat_pct[gains.index(g)] >= 1.0),
                      None)
    onset_50pct = next((g for g in gains if sat_pct[gains.index(g)] >= 50.0),
                       None)
    print("\nSaturation: >=1% at {} dB, >=50% at {} dB".format(
        onset_1pct, onset_50pct))

    print("\nPer-gain green PTC slope (var vs mean, 20..200 DN):")
    for gain in gains:
        counts, sum_mean, sum_var = per_gain_ptc[gain]
        mask = counts >= 500
        bin_means = sum_mean[mask] / counts[mask]
        bin_vars = sum_var[mask] / counts[mask]
        fit_ok = (bin_means >= 20) & (bin_means <= 200)
        if fit_ok.sum() < 3:
            print("  gain {:>2} dB: too few bins".format(gain))
            continue
        slope, intercept, r2 = weighted_linear_fit(
            bin_means[fit_ok], bin_vars[fit_ok], counts[mask][fit_ok])
        print("  gain {:>2} dB: slope={:.4f}, intercept={:.2f}, R2={:.3f}"
              .format(gain, slope, intercept, r2))

    ptc_rows = []
    print("\nPTC (pooled over gains, bins 20..200 DN):")
    for name in CHANNEL_NAMES:
        counts, sum_mean, sum_var = pooled_bins[name]
        mask = counts >= 500
        centers = (np.arange(64) + 0.5) * 4.0
        bin_means = sum_mean[mask] / counts[mask]
        bin_vars = sum_var[mask] / counts[mask]
        fit_ok = (bin_means >= 20) & (bin_means <= 200)
        slope, intercept, r2 = weighted_linear_fit(
            bin_means[fit_ok], bin_vars[fit_ok], counts[mask][fit_ok])
        print("  {}: var = {:.4f}*mean + {:.2f}, R2={:.4f}".format(
            name, slope, intercept, r2))
        for mean_value, var_value, count in zip(bin_means, bin_vars,
                                                counts[mask]):
            ptc_rows.append([name, mean_value, var_value, int(count)])
    with open(os.path.join(OUT_DIR, "gain_ptc.csv"), "w", newline="",
              encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["channel", "mean_DN8", "variance_DN8sq", "count"])
        for row in ptc_rows:
            writer.writerow([row[0], "{:.2f}".format(row[1]),
                             "{:.2f}".format(row[2]), row[3]])

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in CHANNEL_NAMES:
        ax.errorbar(x_db, means[name], yerr=stderrs[name], fmt="o-",
                    color=CHANNEL_COLORS[name], markersize=4, capsize=2,
                    label=name)
    ax.set_xlabel("Gain [dB]")
    ax.set_ylabel("Mean pixel value [8-bit DN]")
    ax.set_title("Camera colour response vs gain (exposure 12000 us)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_mean_vs_db.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in CHANNEL_NAMES:
        ax.errorbar(x_factor, means[name], yerr=stderrs[name], fmt="o",
                    color=CHANNEL_COLORS[name], markersize=4, capsize=2)
        slope, amplitude, r2 = power_fits[name]
        fit_x = np.linspace(x_factor.min(), x_factor.max(), 100)
        ax.plot(fit_x, amplitude * fit_x ** slope, "-",
                color=CHANNEL_COLORS[name],
                label="{}: y~g^{:.3f} (R2={:.4f})".format(name, slope, r2))
    ax.plot(x_factor, means["G"][0] * x_factor, "--", color="gray",
            label="ideal linear (mean * g)")
    ax.set_xlabel("Linear gain factor g = 10^(dB/20)")
    ax.set_ylabel("Mean pixel value [8-bit DN]")
    ax.set_title("Response vs linear gain factor (camera colour output)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_mean_vs_factor.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    fit_x = np.logspace(np.log10(x_factor.min()), np.log10(x_factor.max()), 100)
    for name in CHANNEL_NAMES:
        ax.loglog(x_factor, means[name], "o", color=CHANNEL_COLORS[name],
                  markersize=4)
        slope, amplitude, r2 = power_fits[name]
        ax.loglog(fit_x, amplitude * fit_x ** slope, "-",
                  color=CHANNEL_COLORS[name],
                  label="{}: slope={:.3f}".format(name, slope))
    ideal = means["G"][0] * x_factor
    ax.loglog(x_factor, ideal, "--", color="gray", label="ideal slope = 1")
    ax.set_xlabel("Linear gain factor g = 10^(dB/20)")
    ax.set_ylabel("Mean pixel value [8-bit DN]")
    ax.set_title("Log-log response vs gain factor (slope 1 = linear)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_loglog.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in CHANNEL_NAMES:
        slope, amplitude, r2 = power_fits[name]
        residual = 100.0 * (means[name][linear_range]
                            - amplitude * x_factor[linear_range] ** slope) \
            / (amplitude * x_factor[linear_range] ** slope)
        ax.plot(x_db[linear_range], residual, "o-",
                color=CHANNEL_COLORS[name], markersize=4, label=name)
    ax.axhline(0.0, color="gray", linewidth=1)
    ax.set_xlabel("Gain [dB]")
    ax.set_ylabel("Relative residual [%]")
    ax.set_title("Residuals of the power-law gain fit (1..15 dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_fit_residuals.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in CHANNEL_NAMES:
        normalized = means[name] / means[name][0]
        ax.semilogx(x_factor, normalized, "o-",
                    color=CHANNEL_COLORS[name], markersize=4,
                    label="{} (fit exponent {:.3f})".format(
                        name, power_fits[name][0]))
    ax.semilogx(x_factor, x_factor / x_factor[0], "--", color="gray",
                label="ideal linear")
    ax.set_xlabel("Linear gain factor g = 10^(dB/20)")
    ax.set_ylabel("Mean normalised to 1 dB gain")
    ax.set_title("Channel-normalised gain response (curves collapse)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_normalized.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x_db, sat_pct, "o-", color="tab:orange")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("Gain [dB]")
    ax.set_ylabel("Saturated pixels [%]")
    ax.set_title("Saturation onset vs gain")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_saturation.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in CHANNEL_NAMES:
        ax.plot(x_db, stds[name], "o-", color=CHANNEL_COLORS[name],
                markersize=4, label=name)
    ax.set_xlabel("Gain [dB]")
    ax.set_ylabel("Temporal standard deviation [8-bit DN]")
    ax.set_title("Temporal noise vs gain")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_noise_vs_gain.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    counts, sum_mean, sum_var = pooled_bins["G"]
    mask = counts >= 500
    bin_means = sum_mean[mask] / counts[mask]
    bin_vars = sum_var[mask] / counts[mask]
    fit_ok = (bin_means >= 20) & (bin_means <= 200)
    slope, intercept, r2 = weighted_linear_fit(
        bin_means[fit_ok], bin_vars[fit_ok], counts[mask][fit_ok])
    ax.plot(bin_means, bin_vars, "o", color="tab:green", markersize=4)
    fit_x = np.linspace(0, 255, 100)
    ax.plot(fit_x, slope * fit_x + intercept, "-", color="tab:red",
            label="fit: {:.4f} x + {:.2f} (R2={:.3f})".format(
                slope, intercept, r2))
    ax.set_xlabel("Temporal mean [8-bit DN]")
    ax.set_ylabel("Temporal variance [8-bit DN^2]")
    ax.set_title("PTC in camera colour output (gain series, green)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "gain_ptc.png"), dpi=150)
    plt.close(fig)

    plot_gain_examples(series, gains)

    print("\nOutputs written to", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
