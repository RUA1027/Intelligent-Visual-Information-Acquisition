r"""
Analyze the Lab1 exposure sweep (Gain = 0 dB): linear raw BayerGB12 versus
the camera's processed RGB8 output.

Outputs (under Lab1_Group5/Analysis/):
    summary.csv             per exposure statistics for raw and colour
    ptc_raw.csv             photon transfer curve, raw data
    ptc_color.csv           photon transfer curve, colour data
    figures/*.png           all plots

Raw values are stored as 12-bit << 4; they are divided by 16 here so that all
raw numbers are in original 12-bit DN (0..4095).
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
IMAGES_ROOT = os.path.join(GROUP_DIR, "Images", "Gain=0 dB")
OUT_DIR = os.path.join(GROUP_DIR, "Analysis")
FIG_DIR = os.path.join(OUT_DIR, "figures")

REFERENCE_EXPOSURE_US = 25000
FRAMES = 30
SAT_STORED = 65520.0
RAW_BIN_WIDTH = 64.0
COLOR_BIN_WIDTH = 5.0
CHANNEL_NAMES = ("R", "G", "B")


def load(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def exposure_folders():
    result = []
    for path in glob.glob(os.path.join(IMAGES_ROOT, "Exposure_*us")):
        match = re.search(r"Exposure_(\d+)us$", os.path.basename(path))
        if match:
            result.append((int(match.group(1)), path))
    return sorted(result)


def temporal_stats(folder, band_mask=None):
    raw_files = sorted(f for f in glob.glob(os.path.join(folder, "*.png"))
                       if not f.endswith("_color.png"))
    color_files = sorted(glob.glob(os.path.join(folder, "*_color.png")))
    n = min(FRAMES, len(raw_files), len(color_files))
    raw_files, color_files = raw_files[:n], color_files[:n]

    raw_acc = raw_sq = None
    col_acc = col_sq = None
    raw_sat = None
    frame_band_means = []
    for raw_path, color_path in zip(raw_files, color_files):
        raw = load(raw_path).astype(np.float64)
        color = load(color_path).astype(np.float32)
        if raw_acc is None:
            raw_acc = np.zeros_like(raw)
            raw_sq = np.zeros_like(raw)
            col_acc = np.zeros_like(color)
            col_sq = np.zeros_like(color)
            raw_sat = np.zeros(raw.shape, dtype=bool)
        raw_acc += raw
        raw_sq += raw * raw
        raw_sat |= raw >= SAT_STORED
        col_acc += color
        col_sq += color * color
        if band_mask is not None:
            frame_band_means.append(float(raw[band_mask].mean() / 16.0))

    raw_mean = raw_acc / n / 16.0
    raw_var = (raw_sq / n - (raw_acc / n) ** 2) / 256.0
    color_mean = col_acc / n
    color_var = col_sq / n - color_mean * color_mean
    return (raw_mean, raw_var, raw_sat, color_mean,
            np.clip(color_var, 0, None), np.array(frame_band_means))


def linear_fit(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    ss_res = float((residual ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, intercept, r2


def power_fit(x, y):
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    residual = np.log(y) - (slope * np.log(x) + intercept)
    ss_res = float((residual ** 2).sum())
    ss_tot = float(((np.log(y) - np.log(y).mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, float(np.exp(intercept)), r2


def weighted_linear_fit(x, y, weights):
    w = weights / weights.sum()
    slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(w))
    fitted = slope * x + intercept
    ss_res = float(((y - fitted) ** 2 * w).sum())
    ss_tot = float(((y - (y * w).sum()) ** 2 * w).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, intercept, r2


def bin_samples(mean, var, mask, bin_width, max_value):
    n_bins = int(np.ceil(max_value / bin_width))
    index = np.clip((mean / bin_width).astype(np.int32), 0, n_bins - 1)
    index = index[mask]
    counts = np.bincount(index, minlength=n_bins)
    sum_mean = np.bincount(index, weights=mean[mask], minlength=n_bins)
    sum_var = np.bincount(index, weights=var[mask], minlength=n_bins)
    return counts, sum_mean, sum_var


def ptc_from_bins(counts, sum_mean, sum_var, bin_width, count_min=500,
                  fit_lo=150.0, fit_hi=3900.0):
    mask = counts >= count_min
    means = sum_mean[mask] / counts[mask]
    variances = sum_var[mask] / counts[mask]
    fit_mask = (means >= fit_lo) & (means <= fit_hi)
    slope, intercept, r2 = weighted_linear_fit(
        means[fit_mask], variances[fit_mask], counts[mask][fit_mask])
    return means, variances, counts[mask], slope, intercept, r2


def plot_raw_mean(exposures, mid_means, mid_errors, slope, intercept, r2):
    x = np.array(exposures, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(x, mid_means, yerr=mid_errors, fmt="o", color="tab:green",
                capsize=3, label="mean of mid-brightness region (SE)")
    fit_x = np.linspace(x.min(), x.max(), 100)
    ax.plot(fit_x, slope * fit_x + intercept, "-", color="tab:red",
            label="linear fit: {:.5f}*t + {:.1f}\nR2 = {:.4f}".format(
                slope, intercept, r2))
    ax.set_xscale("log")
    ax.set_xlabel("Exposure time [us]")
    ax.set_ylabel("Mean pixel value [12-bit DN]")
    ax.set_title("Raw (linear) response vs exposure")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "raw_mean_vs_exposure.png"), dpi=150)
    plt.close(fig)


def plot_raw_residuals(x, mid_means, slope, intercept):
    fitted = slope * x + intercept
    residual = mid_means - fitted
    relative = 100.0 * residual / fitted
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax1.axhline(0.0, color="gray", linewidth=1)
    ax1.plot(x, residual, "o-", color="tab:blue")
    ax1.set_ylabel("Residual [12-bit DN]")
    ax1.set_title("Residuals of the linear fit (raw data)")
    ax1.grid(True, which="both", alpha=0.3)
    ax2.axhline(0.0, color="gray", linewidth=1)
    ax2.semilogx(x, relative, "o-", color="tab:purple")
    ax2.set_xlabel("Exposure time [us]")
    ax2.set_ylabel("Relative residual [%]")
    ax2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "raw_linear_residuals.png"), dpi=150)
    plt.close(fig)


def plot_raw_loglog(x, mid_means, mask, exponent, r2):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(x[mask], mid_means[mask], "o", color="tab:green",
              label="linear-range points")
    fit_x = np.logspace(np.log10(x[mask].min()), np.log10(x[mask].max()), 100)
    amplitude = mid_means[mask][-1] / (x[mask][-1] ** exponent)
    ax.loglog(fit_x, amplitude * fit_x ** exponent, "-", color="tab:red",
              label="power fit: slope = {:.3f}\nR2 = {:.4f}".format(
                  exponent, r2))
    ax.set_xlabel("Exposure time [us]")
    ax.set_ylabel("Mean pixel value [12-bit DN]")
    ax.set_title("Raw response in log-log scale (slope 1 = linear)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "raw_loglog.png"), dpi=150)
    plt.close(fig)


def plot_example_images(exposures, n_cols=3, scale=4):
    chosen = [exposures[i][0] for i in (0, 4, 7, 9, -2, -1)]
    folder_by_exposure = dict(exposures)
    fig, axes = plt.subplots(2, n_cols, figsize=(13, 7))
    for index, exposure_us in enumerate(chosen):
        folder = folder_by_exposure[exposure_us]
        color_path = os.path.join(
            folder, "{:05d}us_000_color.png".format(exposure_us))
        raw_path = os.path.join(folder, "{:05d}us_000.png".format(exposure_us))
        color = load(color_path)
        raw = load(raw_path).astype(np.float64) / 16.0
        if scale > 1:
            color = color[::scale, ::scale]
            raw = raw[::scale, ::scale]
        row, col = divmod(index, n_cols)
        axes[0, col].imshow(cv2.cvtColor(color, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title("{} us colour".format(exposure_us))
        axes[1, col].imshow(raw, cmap="gray", vmin=0, vmax=4095)
        axes[1, col].set_title("{} us raw (12-bit)".format(exposure_us))
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "example_images.png"), dpi=150)
    plt.close(fig)


def plot_color_mean(exposures, color_means, power_fits):
    x = np.array(exposures, dtype=float)
    colors = {"R": "tab:red", "G": "tab:green", "B": "tab:blue"}
    fig, ax = plt.subplots(figsize=(7, 5))
    fit_x = np.linspace(x.min(), x.max(), 100)
    for index, name in enumerate(CHANNEL_NAMES):
        y = color_means[:, index]
        ax.plot(x, y, "o", color=colors[name], markersize=4)
        slope, amplitude, r2 = power_fits[name]
        ax.plot(fit_x, amplitude * fit_x ** slope, "-", color=colors[name],
                label="{}: y ~ t^{:.3f} (R2={:.4f})".format(name, slope, r2))
    ax.set_xscale("log")
    ax.set_xlabel("Exposure time [us]")
    ax.set_ylabel("Mean pixel value [8-bit DN]")
    ax.set_title("Camera colour (RGB8) response vs exposure")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "color_mean_vs_exposure.png"), dpi=150)
    plt.close(fig)


def plot_response_compare(exposures, mid_means, color_means):
    x = np.array(exposures, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, np.array(mid_means) / max(mid_means), "o-", color="tab:green",
            label="raw (12-bit, mid region)")
    ax.plot(x, color_means[:, 1] / color_means[:, 1].max(), "s-",
            color="tab:orange", label="camera colour G (8-bit)")
    ax.plot(x, x / x.max(), "--", color="gray", label="ideal linear")
    ax.set_xscale("log")
    ax.set_xlabel("Exposure time [us]")
    ax.set_ylabel("Normalised response")
    ax.set_title("Linear raw vs processed colour response")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "response_compare.png"), dpi=150)
    plt.close(fig)


def plot_ptc(means, variances, slope, intercept, r2, title, filename, color):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(means, variances, "o", color=color)
    fit_x = np.linspace(0, means.max() * 1.05, 100)
    ax.plot(fit_x, slope * fit_x + intercept, "-", color="tab:red",
            label="var = {:.4f}*mean + {:.2f}\nR2 = {:.4f}".format(
                slope, intercept, r2))
    ax.set_xlabel("Temporal mean [DN]")
    ax.set_ylabel("Temporal variance [DN^2]")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename), dpi=150)
    plt.close(fig)


def plot_noise_compare(raw_pts, color_pts):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(raw_pts[0], raw_pts[1], "o", color="tab:green", label="raw")
    ax.loglog(color_pts[0], color_pts[1], "s", color="tab:orange",
              label="colour G")
    x_ref = np.array([raw_pts[0].min(), raw_pts[0].max()])
    y_ref = np.sqrt(x_ref)
    ax.loglog(x_ref, y_ref * raw_pts[1][0] / np.sqrt(raw_pts[0][0]), "--",
              color="gray", label="shot noise (slope 1/2)")
    ax.set_xlabel("Mean [DN]")
    ax.set_ylabel("Temporal standard deviation [DN]")
    ax.set_title("Noise vs signal: raw is shot-noise limited, colour is compressed")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "noise_compare.png"), dpi=150)
    plt.close(fig)


def plot_transfer(mid_means, color_g, slope, amplitude, r2):
    x = np.array(mid_means, dtype=float)
    y = np.array(color_g, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, y, "o", color="tab:purple")
    fit_x = np.linspace(x.min(), x.max(), 100)
    ax.plot(fit_x, amplitude * fit_x ** slope, "-", color="tab:red",
            label="y ~ x^{:.3f} (R2={:.4f})".format(slope, r2))
    ax.set_xlabel("Raw value [12-bit DN]")
    ax.set_ylabel("Colour G value [8-bit DN]")
    ax.set_title("Camera colour transfer curve (same scene, same exposure)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "transfer_color_vs_raw.png"), dpi=150)
    plt.close(fig)


def plot_color_noise_prediction(x, measured, predicted):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(x, measured, "s", color="tab:orange",
            label="measured colour G std")
    ax.plot(x, predicted, "-", color="tab:red",
            label="predicted: |dy/dx| * raw noise")
    ax.set_xscale("log")
    ax.set_xlabel("Exposure time [us]")
    ax.set_ylabel("Temporal standard deviation [8-bit DN]")
    ax.set_title("Colour noise: square-root compression cancels shot-noise growth")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "color_noise_prediction.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    exposures = exposure_folders()
    if not exposures:
        print("No exposure folders found under", IMAGES_ROOT)
        return 1
    exposures.sort(key=lambda item: item[0] != REFERENCE_EXPOSURE_US)
    folder_map = dict(exposures)
    print("Analysing {} exposures".format(len(exposures)))

    reference_folder = dict(exposures)[REFERENCE_EXPOSURE_US]
    reference_raw_mean, _, reference_sat, _, _, _ = temporal_stats(
        reference_folder)
    valid = ~reference_sat
    percentile = lambda p: float(np.percentile(reference_raw_mean[valid], p))
    reference_masks = {
        "dark": (reference_raw_mean >= percentile(1))
                & (reference_raw_mean <= percentile(5)) & valid,
        "mid": (reference_raw_mean >= percentile(20))
               & (reference_raw_mean <= percentile(35)) & valid,
        "bright": (reference_raw_mean >= percentile(90))
                  & (reference_raw_mean <= percentile(97)) & valid,
    }
    n_pixels_mid = int(reference_masks["mid"].sum())
    print("Reference masks at {} us: dark={}, mid={}, bright={}".format(
        REFERENCE_EXPOSURE_US, int(reference_masks["dark"].sum()),
        n_pixels_mid, int(reference_masks["bright"].sum())))

    raw_bins = None
    color_bins = None
    rows = []
    per_exposure_bins = {}

    for exposure_us, folder in exposures:
        raw_mean, raw_var, raw_sat, color_mean, color_var, frame_band_means = \
            temporal_stats(folder, reference_masks["mid"])
        mid = reference_masks["mid"] & ~raw_sat
        dark = reference_masks["dark"] & ~raw_sat
        mid_error = float(frame_band_means.std() / np.sqrt(len(frame_band_means)))
        rows.append((
            exposure_us,
            float(raw_mean[mid].mean()),
            float(raw_mean[dark].mean()),
            [float(color_mean[:, :, i][mid].mean()) for i in range(3)],
            [float(np.sqrt(color_var[:, :, i][mid].mean())) for i in range(3)],
            100.0 * float(raw_sat.mean()),
            mid_error,
        ))

        if raw_bins is None:
            raw_bins = [None, None, None]
            color_bins = [None, None, None]
        raw_counts, raw_sum_mean, raw_sum_var = bin_samples(
            raw_mean, raw_var, ~raw_sat, RAW_BIN_WIDTH, 4096.0)
        per_exposure_bins[exposure_us] = (raw_counts, raw_sum_mean, raw_sum_var)
        if raw_bins[0] is None:
            raw_bins = [raw_counts, raw_sum_mean, raw_sum_var]
        else:
            raw_bins[0] += raw_counts
            raw_bins[1] += raw_sum_mean
            raw_bins[2] += raw_sum_var
        for channel in range(3):
            counts, sum_mean, sum_var = bin_samples(
                color_mean[:, :, channel], color_var[:, :, channel],
                color_mean[:, :, channel] < 254.5, COLOR_BIN_WIDTH, 256.0)
            if color_bins[channel] is None:
                color_bins[channel] = [counts, sum_mean, sum_var]
            else:
                color_bins[channel][0] += counts
                color_bins[channel][1] += sum_mean
                color_bins[channel][2] += sum_var
        print("  {:>8} us done".format(exposure_us))

    rows.sort(key=lambda row: row[0])
    exposures = [(row[0], folder_map[row[0]]) for row in rows]
    x = np.array([row[0] for row in rows], dtype=float)
    mid_means = np.array([row[1] for row in rows])
    dark_means = np.array([row[2] for row in rows])
    color_means = np.array([row[3] for row in rows])
    color_stds = np.array([row[4] for row in rows])
    saturation = [row[5] for row in rows]
    mid_errors = np.array([row[6] for row in rows])

    keep_raw = mid_means < 4095 * 0.98
    raw_slope, raw_intercept, raw_r2 = linear_fit(x[keep_raw], mid_means[keep_raw])
    raw_prop = float((mid_means[keep_raw] * x[keep_raw]).sum()
                     / (x[keep_raw] ** 2).sum())
    raw_prop_error = float(np.abs(
        mid_means[keep_raw] - raw_prop * x[keep_raw]).max()
        / (raw_prop * x[keep_raw]).max() * 100)
    loglog_mask = keep_raw & (mid_means > 20)
    raw_exponent, _, raw_exponent_r2 = power_fit(
        x[loglog_mask], mid_means[loglog_mask])

    power_fits = {}
    linear_color_r2 = {}
    for index, name in enumerate(CHANNEL_NAMES):
        keep_color = color_means[:, index] < 250
        slope, amplitude, r2 = power_fit(x[keep_color], color_means[keep_color, index])
        power_fits[name] = (slope, amplitude, r2)
        _, _, r2_lin = linear_fit(x[keep_color], color_means[keep_color, index])
        linear_color_r2[name] = r2_lin

    keep_transfer = mid_means < 4095 * 0.98
    transfer_slope, transfer_amplitude, transfer_r2 = power_fit(
        mid_means[keep_transfer], color_means[keep_transfer, 1])

    raw_counts, raw_sum_mean, raw_sum_var = raw_bins
    raw_mask = raw_counts >= 1000
    raw_pts_mean = raw_sum_mean[raw_mask] / raw_counts[raw_mask]
    raw_pts_var = raw_sum_var[raw_mask] / raw_counts[raw_mask]
    raw_fit_mask = (raw_pts_mean >= 100) & (raw_pts_mean <= 3000)
    raw_ptc_slope, raw_ptc_intercept, raw_ptc_r2 = weighted_linear_fit(
        raw_pts_mean[raw_fit_mask], raw_pts_var[raw_fit_mask],
        raw_counts[raw_mask][raw_fit_mask])
    floor_mask = raw_pts_mean < 50
    read_floor = float(raw_pts_var[floor_mask].min()) if floor_mask.any() \
        else float("nan")

    saturation_by_exposure = {row[0]: row[5] for row in rows}
    model_exposure = max(exposure_us for exposure_us, _ in exposures
                         if saturation_by_exposure[exposure_us] <= 0.01)
    single_means, single_vars, single_counts, single_slope, \
        single_intercept, single_r2 = ptc_from_bins(
            *per_exposure_bins[model_exposure], RAW_BIN_WIDTH)

    color_ptc = {}
    for channel, name in enumerate(CHANNEL_NAMES):
        counts, sum_mean, sum_var = color_bins[channel]
        mask = counts >= 1000
        means = sum_mean[mask] / counts[mask]
        variances = sum_var[mask] / counts[mask]
        slope, intercept, r2 = weighted_linear_fit(means, variances, counts[mask])
        color_ptc[name] = (means, variances, counts[mask],
                           slope, intercept, r2)

    print("\n--- RAW (linear, 12-bit) ---")
    print("mean(t) mid region: slope={:.6f} DN/us, intercept={:.2f} DN, R2={:.5f}"
          .format(raw_slope, raw_intercept, raw_r2))
    print("proportional fit: slope={:.6f} DN/us, max relative residual={:.2f}%"
          .format(raw_prop, raw_prop_error))
    print("log-log power fit: mean ~ t^{:.4f} (R2={:.5f})".format(
        raw_exponent, raw_exponent_r2))
    print("PTC pooled over all exposures (100..3000 DN): variance = {:.4f} * "
          "mean + {:.3f} (R2={:.4f})".format(
              raw_ptc_slope, raw_ptc_intercept, raw_ptc_r2))
    if raw_ptc_intercept <= 0:
        print("  (pooled intercept is slightly negative; darkest-bin variance "
              "= {:.1f} DN^2 -> read noise below fit resolution)".format(
                  read_floor))
    print("Noise model from a single exposure ({} us, no light drift):".format(
        model_exposure))
    print("  variance = {:.4f} * mean + {:.2f}   (R2={:.4f})".format(
        single_slope, single_intercept, single_r2))
    print("  system gain K = {:.4f} DN/e-  ({:.3f} e-/DN), full well ~ "
          "{:.0f} e-".format(single_slope, 1.0 / single_slope,
                             4095.0 / single_slope))
    if single_intercept > 0:
        print("  read noise = {:.2f} DN = {:.2f} e-".format(
            np.sqrt(single_intercept),
            np.sqrt(single_intercept) / single_slope))

    print("\n--- COLOR (camera RGB8) ---")
    for name in CHANNEL_NAMES:
        slope, amplitude, r2 = power_fits[name]
        print("  {}: y ~ t^{:.3f}, power-fit R2={:.4f}, linear-fit R2={:.4f}"
              .format(name, slope, r2, linear_color_r2[name]))
        _, _, _, slope_ptc, intercept_ptc, r2_ptc = color_ptc[name]
        print("     colour PTC: var = {:.4f}*mean + {:.2f} (R2={:.4f})"
              .format(slope_ptc, intercept_ptc, r2_ptc))
    print("transfer colour G vs raw: y ~ x^{:.3f} (R2={:.4f})".format(
        transfer_slope, transfer_r2))

    raw_sigma_model = np.sqrt(np.clip(
        single_slope * mid_means + max(single_intercept, 0.0), 0.0, None))
    predicted_color_std = (transfer_amplitude * transfer_slope
                           * np.power(mid_means, transfer_slope - 1.0)
                           * raw_sigma_model)
    print("colour G temporal std: measured {:.2f}..{:.2f} DN8, predicted by "
          "|dy/dx|*raw_sigma {:.2f}..{:.2f} DN8".format(
              color_stds[:, 1].min(), color_stds[:, 1].max(),
              predicted_color_std.min(), predicted_color_std.max()))

    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="",
              encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["exposure_us", "raw_mid_mean", "raw_mid_stderr",
                         "raw_dark_mean", "raw_sat_pct", "color_R_mean",
                         "color_G_mean", "color_B_mean", "color_R_std",
                         "color_G_std", "color_B_std"])
        for row, exposure_us in enumerate(e for e, _ in exposures):
            writer.writerow([exposure_us,
                             "{:.2f}".format(mid_means[row]),
                             "{:.4f}".format(mid_errors[row]),
                             "{:.2f}".format(dark_means[row]),
                             "{:.2f}".format(saturation[row])] +
                            ["{:.2f}".format(v) for v in color_means[row]] +
                            ["{:.3f}".format(v) for v in color_stds[row]])

    with open(os.path.join(OUT_DIR, "ptc_raw.csv"), "w", newline="",
              encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["mean_DN12", "variance_DN12sq", "count"])
        for mean_value, var_value, count in zip(
                raw_pts_mean, raw_pts_var, raw_counts[raw_mask]):
            writer.writerow(["{:.2f}".format(mean_value),
                             "{:.2f}".format(var_value), int(count)])

    with open(os.path.join(OUT_DIR, "ptc_raw_single.csv"), "w", newline="",
              encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["exposure_us", model_exposure])
        writer.writerow(["mean_DN12", "variance_DN12sq", "count"])
        for mean_value, var_value, count in zip(
                single_means, single_vars, single_counts):
            writer.writerow(["{:.2f}".format(mean_value),
                             "{:.2f}".format(var_value), int(count)])

    with open(os.path.join(OUT_DIR, "ptc_color.csv"), "w", newline="",
              encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["channel", "mean_DN8", "variance_DN8sq", "count"])
        for name in CHANNEL_NAMES:
            means, variances, counts, _, _, _ = color_ptc[name]
            for mean_value, var_value, count in zip(
                    means, variances, counts):
                writer.writerow([name, "{:.2f}".format(mean_value),
                                 "{:.2f}".format(var_value), int(count)])

    plot_raw_mean(x, mid_means, mid_errors, raw_slope, raw_intercept, raw_r2)
    plot_raw_residuals(x, mid_means, raw_slope, raw_intercept)
    plot_raw_loglog(x, mid_means, loglog_mask, raw_exponent, raw_exponent_r2)
    plot_example_images(exposures)
    plot_color_mean(x, color_means, power_fits)
    plot_response_compare(x, mid_means, color_means)
    plot_ptc(raw_pts_mean, raw_pts_var,
             raw_ptc_slope, raw_ptc_intercept, raw_ptc_r2,
             "Photon transfer curve - raw, pooled over exposures",
             "raw_ptc.png", "tab:green")
    plot_ptc(single_means, single_vars,
             single_slope, single_intercept, single_r2,
             "Noise model: photon transfer curve at {} us".format(
                 model_exposure),
             "raw_ptc_single.png", "tab:blue")
    means, variances, counts, slope, intercept, r2 = color_ptc["G"]
    plot_ptc(means, variances, slope, intercept, r2,
             "Variance vs mean - camera colour G (processed)",
             "color_ptc.png", "tab:orange")
    raw_sigma = np.sqrt(raw_pts_var)
    color_sigma = np.sqrt(variances)
    plot_noise_compare((raw_pts_mean, raw_sigma), (means, color_sigma))
    plot_transfer(mid_means, color_means[:, 1], transfer_slope,
                  transfer_amplitude, transfer_r2)
    plot_color_noise_prediction(x, color_stds[:, 1], predicted_color_std)

    print("\nOutputs written to", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
