r"""
Bonus analysis for Lab1.

1. Quantitative noise model from the raw (linear) data of part 1:
       sigma^2(mu) = K * mu + c
   with the photon transfer curve stored in ..\Analysis\ptc_raw_single.csv
   (single 40 ms exposure, so no light-drift between frames).

2. Gaussian check of the temporal noise (standardised residuals) using the
   gain series (camera RGB8, gain 1 dB and 8 dB).

3. Denoising validation: temporal averaging of k frames reduces the noise as
   predicted by the model (sigma_k = sigma_1 / sqrt(k)).

Outputs: ..\Analysis\figures\bonus_*.png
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
ANALYSIS_DIR = os.path.join(GROUP_DIR, "Analysis")
FIG_DIR = os.path.join(ANALYSIS_DIR, "figures")
GAIN_DIR = os.path.join(GROUP_DIR, "Images", "exposure=12000")

SAT_LEVEL = 255
PTC_FIT_MIN = 150.0
PTC_FIT_MAX = 3900.0


def load(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def read_ptc(path):
    means, variances, counts = [], [], []
    with open(path, "r", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        if "mean_DN12" not in header:
            header = next(reader)
        index_mean = header.index("mean_DN12")
        index_var = header.index("variance_DN12sq")
        index_count = header.index("count")
        for row in reader:
            means.append(float(row[index_mean]))
            variances.append(float(row[index_var]))
            counts.append(int(row[index_count]))
    return np.array(means), np.array(variances), np.array(counts)


def weighted_linear_fit(x, y, weights):
    w = weights / weights.sum()
    slope, intercept = np.polyfit(x, y, 1, w=np.sqrt(w))
    fitted = slope * x + intercept
    ss_res = float(((y - fitted) ** 2 * w).sum())
    ss_tot = float(((y - (y * w).sum()) ** 2 * w).sum())
    return slope, intercept, 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def noise_model():
    means, variances, counts = read_ptc(
        os.path.join(ANALYSIS_DIR, "ptc_raw_single.csv"))
    mask = (means >= PTC_FIT_MIN) & (means <= PTC_FIT_MAX)
    K, c, r2 = weighted_linear_fit(means[mask], variances[mask], counts[mask])
    electrons_per_dn = 1.0 / K
    read_noise_dn = np.sqrt(max(c, 0.0))
    full_well = 4095.0 / K
    print("=== Quantitative noise model (12-bit raw, single 40 ms exposure) ===")
    print("  sigma^2(mu) = {:.4f} * mu + {:.2f}  (weighted fit, R2={:.4f})".format(
        K, c, r2))
    print("  system gain K = {:.4f} DN/e- -> {:.4f} e-/DN".format(
        K, electrons_per_dn))
    print("  read-noise term: sqrt(c) = {:.2f} DN = {:.2f} e-".format(
        read_noise_dn, read_noise_dn * electrons_per_dn))
    print("  full-well capacity ~ {:.0f} e-".format(full_well))

    fitted = K * means[mask] + c
    residual = variances[mask] - fitted
    relative = 100.0 * residual / fitted

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(means, variances, "o", color="tab:blue", markersize=4)
    fit_x = np.linspace(0, means.max() * 1.05, 100)
    ax1.plot(fit_x, K * fit_x + c, "-", color="tab:red",
             label="fit: {:.3f}*mu + {:.1f} (R2={:.4f})".format(K, c, r2))
    ax1.set_xlabel("Temporal mean [12-bit DN]")
    ax1.set_ylabel("Temporal variance [DN^2]")
    ax1.set_title("Photon transfer curve and model")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax2.plot(fitted, variances[mask], "o", color="tab:green", markersize=4)
    limit = max(fitted.max(), variances[mask].max()) * 1.05
    ax2.plot([0, limit], [0, limit], "--", color="gray", label="1:1 line")
    ax2.set_xlabel("Model prediction [DN^2]")
    ax2.set_ylabel("Measured variance [DN^2]")
    ax2.set_title("Predicted vs measured variance")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "bonus_model_comparison.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(0.0, color="gray", linewidth=1)
    ax.plot(means[mask], relative, "o-", color="tab:purple", markersize=4)
    ax.set_xlabel("Temporal mean [12-bit DN]")
    ax.set_ylabel("Relative residual [%]")
    ax.set_title("Residuals of the noise model")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "bonus_model_residuals.png"), dpi=150)
    plt.close(fig)
    print("  max |relative residual| = {:.2f}%".format(
        float(np.abs(relative).max())))
    return K, c, r2


def gain_stack(gain, channel=1):
    pattern = os.path.join(GAIN_DIR,
                           "gain_{}_exposure_12000_*.png".format(gain))
    files = sorted(glob.glob(pattern),
                   key=lambda p: int(re.search(r"_(\d+)\.png$", p).group(1)))
    frames = []
    for path in files:
        image = load(path)
        frames.append(image[:, :, channel])
    return np.stack(frames)


def gaussian_check(stack, gain, pixel_sample=200000):
    mean = stack.mean(axis=0, dtype=np.float32)
    var = np.var(stack, axis=0).astype(np.float32)
    sat = (stack >= SAT_LEVEL).any(axis=0)
    valid = (~sat) & (mean < SAT_LEVEL - 0.5) & (var > 0)
    flat_mean = mean.ravel()
    flat_std = np.sqrt(var).ravel()
    valid_flat = valid.ravel()
    candidate = np.flatnonzero(valid_flat)
    rng = np.random.default_rng(0)
    if candidate.size > pixel_sample:
        candidate = rng.choice(candidate, pixel_sample, replace=False)
    residuals = np.concatenate(
        [(frame.ravel()[candidate].astype(np.float64)
          - flat_mean[candidate]) / flat_std[candidate] for frame in stack])
    residual_std = residuals.std()
    skew = float(((residuals - residuals.mean()) ** 3).mean()
                 / residual_std ** 3)
    kurt = float(((residuals - residuals.mean()) ** 4).mean()
                 / residual_std ** 4) - 3.0
    coverage = [float((np.abs(residuals) < k).mean()) for k in (1, 2, 3)]
    print("\n=== Gaussian check, gain {} dB ({} pixels) ===".format(
        gain, int(valid.sum())))
    print("  skewness = {:.3f}, excess kurtosis = {:.3f}".format(skew, kurt))
    print("  P(|r|<1,2,3 sigma) = {:.4f}, {:.4f}, {:.4f} "
          "(Gaussian: 0.6827, 0.9545, 0.9973)".format(*coverage))
    return residuals, coverage, skew, kurt


def plot_gaussian(results):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (gain, residuals, coverage) in zip(axes, results):
        ax.hist(residuals, bins=90, range=(-5, 5), density=True,
                color="tab:blue", alpha=0.7, label="measured")
        x = np.linspace(-5, 5, 200)
        ax.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), "-",
                color="tab:red", label="N(0,1)")
        ax.set_xlabel("Standardised residual (x - mean) / sigma")
        ax.set_ylabel("Probability density")
        ax.set_title("Temporal noise distribution, gain {} dB".format(gain))
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "bonus_gaussian_check.png"), dpi=150)
    plt.close(fig)


def denoise_check(stack, gain, channel=1, partitions=20):
    n = stack.shape[0]
    mean = stack.mean(axis=0, dtype=np.float32)
    sat = (stack >= SAT_LEVEL).any(axis=0)
    valid = (~sat) & (mean < SAT_LEVEL - 0.5)
    if valid.sum() < 10000:
        valid = mean < SAT_LEVEL - 0.5
    rng = np.random.default_rng(1)
    ks = [1, 2, 5, 10, 15]
    sigma_k = []
    for k in ks:
        if k == 1:
            pixel_var = np.var(stack, axis=0, dtype=np.float32)
            sigma_k.append(float(np.sqrt(pixel_var[valid].mean())))
            continue
        groups = n // k
        values = []
        for _ in range(partitions):
            order = rng.permutation(n)[:groups * k]
            averages = np.stack(
                [stack[order[i * k:(i + 1) * k]].mean(axis=0, dtype=np.float32)
                 for i in range(groups)])
            pixel_var = averages.var(axis=0, ddof=1, dtype=np.float32)
            values.append(float(np.sqrt(pixel_var[valid].mean())))
        sigma_k.append(float(np.mean(values)))
    sigma_1 = sigma_k[0]
    print("\n=== Denoising by temporal averaging, gain {} dB ===".format(gain))
    print("{:>6}  {:>12}  {:>12}  {:>10}".format(
        "k", "sigma_meas", "sigma_model", "ratio"))
    for k, value in zip(ks, sigma_k):
        model = sigma_1 / np.sqrt(k)
        print("{:>6}  {:>12.4f}  {:>12.4f}  {:>10.4f}".format(
            k, value, model, value / model))

    fig, ax = plt.subplots(figsize=(7, 5))
    k_array = np.array(ks, dtype=float)
    ax.loglog(k_array, sigma_k, "o-", color="tab:blue",
              label="measured")
    k_smooth = np.logspace(0, np.log10(30), 100)
    ax.loglog(k_smooth, sigma_1 / np.sqrt(k_smooth), "--", color="tab:red",
              label="model: sigma_1 / sqrt(k)")
    ax.set_xlabel("Number of averaged frames k")
    ax.set_ylabel("Noise of the average [8-bit DN]")
    ax.set_title("Temporal averaging follows the 1/sqrt(k) model")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "bonus_denoise_sigma.png"), dpi=150)
    plt.close(fig)

    frame = stack[0].astype(np.float32)
    average = stack.mean(axis=0, dtype=np.float32)
    h, w = frame.shape
    crop = (slice(h // 2 - 200, h // 2 + 200), slice(w // 2 - 300, w // 2 + 300))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(frame[crop], cmap="gray")
    axes[0].set_title("Single frame (gain {} dB)".format(gain))
    axes[1].imshow(average[crop], cmap="gray")
    axes[1].set_title("Average of {} frames".format(n))
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "bonus_denoise_images.png"), dpi=150)
    plt.close(fig)
    return ks, sigma_k


def main():
    print("Bonus analysis")
    noise_model()

    gaussian_results = []
    denoise_gain = 8
    denoise_stack = None
    for gain in (1, 8):
        stack = gain_stack(gain)
        if gain == denoise_gain:
            denoise_stack = stack
        residuals, coverage, skew, kurt = gaussian_check(stack, gain)
        gaussian_results.append((gain, residuals, coverage))
    plot_gaussian(gaussian_results)

    denoise_check(denoise_stack, denoise_gain)

    print("\nOutputs written to", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
