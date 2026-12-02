import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import find_peaks
from scipy.optimize import curve_fit


# ---------------------------------------------------------
# 1. File Loader (handles .csv, .txt, .xy with headers)
# ---------------------------------------------------------
def load_xrd_data(filepath, comment_chars=("#", "!", ";", "[")):
    """Reads two-column (2-theta, intensity) XRD data, skipping text headers."""
    rows = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(comment_chars):
                continue
            parts = s.replace(",", " ").replace("\t", " ").split()
            if len(parts) >= 2:
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    continue  # skip header text lines
    data = np.array(rows)
    order = np.argsort(data[:, 0])
    return data[order, 0], data[order, 1]


# ---------------------------------------------------------
# 2. Asymmetric Least Squares (ALS) Baseline Estimation
# ---------------------------------------------------------
def baseline_als(y, lam=1e7, p=0.005, niter=10):
    """
    Estimates smooth XRD background without creeping into peak tails.
    Higher lam (1e6 - 1e8) = stiffer baseline; lower p (0.001 - 0.01) = hugs bottom of data.
    """
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    D = lam * D.dot(D.transpose())
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        z = spsolve(W + D, w * y)
        w = p * (y > z) + (1.0 - p) * (y < z)
    return z


# ---------------------------------------------------------
# 3. Pseudo-Voigt Peak Model (directly parameterized by FWHM)
# ---------------------------------------------------------
def pseudo_voigt(x, amp, center, fwhm, eta, offset):
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = fwhm / 2.0
    gaussian = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    lorentzian = (gamma ** 2) / ((x - center) ** 2 + gamma ** 2)
    return amp * (eta * lorentzian + (1.0 - eta) * gaussian) + offset


# ---------------------------------------------------------
# 4. Automated Peak Extraction & Fitting
# ---------------------------------------------------------
def extract_peaks(
    two_theta,
    intensity,
    lam=1e7,
    p=0.005,
    prominence_frac=0.08,
    min_peak_dist_deg=1.5,
    fit_window_deg=2.5,
    min_fit_r2=0.90,
):
    baseline = baseline_als(intensity, lam=lam, p=p)
    y_corr = intensity - baseline

    step = np.median(np.diff(two_theta))
    distance_pts = max(1, int(min_peak_dist_deg / step))
    prominence = prominence_frac * np.max(y_corr)

    peak_idx, _ = find_peaks(y_corr, prominence=prominence, distance=distance_pts)

    records = []
    fitted_curves = []

    for idx in peak_idx:
        c0 = two_theta[idx]
        mask = (two_theta >= c0 - fit_window_deg) & (two_theta <= c0 + fit_window_deg)
        x_win, y_win = two_theta[mask], y_corr[mask]

        p0 = [y_corr[idx], c0, 0.5, 0.5, 0.0]
        bounds = (
            [0.0, c0 - 0.5, 0.03, 0.0, -np.inf],
            [np.inf, c0 + 0.5, 5.0, 1.0, np.inf],
        )

        try:
            popt, _ = curve_fit(pseudo_voigt, x_win, y_win, p0=p0, bounds=bounds, maxfev=10000)
        except RuntimeError:
            continue

        y_fit = pseudo_voigt(x_win, *popt)
        ss_res = np.sum((y_win - y_fit) ** 2)
        ss_tot = np.sum((y_win - np.mean(y_win)) ** 2)
        r2_peak = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        if r2_peak >= min_fit_r2:
            records.append(
                {
                    "two_theta": popt[1],
                    "fwhm_obs_deg": popt[2],
                    "eta": popt[3],
                    "amplitude": popt[0],
                    "fit_r2": r2_peak,
                }
            )
            fitted_curves.append((x_win, y_fit + baseline[mask]))

    return pd.DataFrame(records), baseline, fitted_curves


# ---------------------------------------------------------
# 5. Debye-Scherrer & Williamson-Hall Analysis + Plotting
# ---------------------------------------------------------
def run_xrd_analysis(
    filepath,
    wavelength_nm=0.15406,  # Cu K-alpha
    K=0.9,
    fwhm_inst_deg=0.0,      # Set from LaB6 or Si standard (e.g., 0.08 deg)
    **extract_kwargs,
):
    two_theta, intensity = load_xrd_data(filepath)
    df, baseline, fitted_curves = extract_peaks(two_theta, intensity, **extract_kwargs)

    if len(df) < 3:
        raise ValueError(f"Only {len(df)} valid peaks found; adjust prominence_frac or min_fit_r2.")

    # Instrumental broadening correction (Gaussian quadrature)
    fwhm_sq = df["fwhm_obs_deg"] ** 2 - fwhm_inst_deg ** 2
    df = df[fwhm_sq > 0].copy()
    df["fwhm_corr_deg"] = np.sqrt(fwhm_sq[fwhm_sq > 0])

    # Unit conversions
    df["theta_rad"] = np.deg2rad(df["two_theta"] / 2.0)
    df["beta_rad"] = np.deg2rad(df["fwhm_corr_deg"])

    # Debye-Scherrer
    df["D_scherrer_nm"] = (K * wavelength_nm) / (df["beta_rad"] * np.cos(df["theta_rad"]))

    # Williamson-Hall (UDM)
    df["x_4sin_theta"] = 4.0 * np.sin(df["theta_rad"])
    df["y_beta_cos_theta"] = df["beta_rad"] * np.cos(df["theta_rad"])

    slope, intercept = np.polyfit(df["x_4sin_theta"], df["y_beta_cos_theta"], 1)
    y_pred = slope * df["x_4sin_theta"] + intercept
    r2_wh = 1.0 - np.sum((df["y_beta_cos_theta"] - y_pred) ** 2) / np.sum(
        (df["y_beta_cos_theta"] - np.mean(df["y_beta_cos_theta"])) ** 2
    )

    D_wh_nm = (K * wavelength_nm) / intercept if intercept > 0 else np.nan
    microstrain = slope

    print("\n--- Extracted Peaks & Calculations ---")
    print(df[["two_theta", "fwhm_obs_deg", "fwhm_corr_deg", "eta", "fit_r2", "D_scherrer_nm"]].round(4))
    print(f"\nAverage Scherrer D : {df['D_scherrer_nm'].mean():.2f} ± {df['D_scherrer_nm'].std():.2f} nm")
    print(f"W-H Crystallite D  : {D_wh_nm:.2f} nm")
    print(f"W-H Microstrain    : {microstrain:.6f} ({microstrain * 100:.3f}%)")
    print(f"W-H R-squared      : {r2_wh:.4f}")

    # Two-panel diagnostic plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8.5), dpi=150)

    # Panel 1: Raw XRD + Baseline + Pseudo-Voigt Fits
    ax1.plot(two_theta, intensity, color="#444444", linewidth=0.9, label="Raw XRD")
    ax1.plot(two_theta, baseline, color="#2ca02c", linestyle="--", linewidth=1.2, label="ALS Baseline")
    for i, (x_w, y_w) in enumerate(fitted_curves):
        ax1.plot(x_w, y_w, color="#d62728", linewidth=1.6, label="Pseudo-Voigt Fit" if i == 0 else None)
    for _, row in df.iterrows():
        ax1.axvline(row["two_theta"], color="#1f77b4", linestyle=":", alpha=0.5)
    ax1.set_xlabel(r"$2\theta$ (degrees)")
    ax1.set_ylabel("Intensity (a.u.)")
    ax1.set_title("Automated XRD Baseline Subtraction & Peak Fitting", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Williamson-Hall Regression
    ax2.scatter(df["x_4sin_theta"], df["y_beta_cos_theta"], color="#1f77b4", s=60, zorder=3, label="Fitted peaks")
    for _, row in df.iterrows():
        ax2.annotate(
            f"{row['two_theta']:.1f}°",
            (row["x_4sin_theta"], row["y_beta_cos_theta"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
        )
    x_line = np.linspace(0, df["x_4sin_theta"].max() * 1.05, 100)
    ax2.plot(x_line, slope * x_line + intercept, color="#d62728", linestyle="--", linewidth=1.8, label="Linear fit (UDM)")

    stats_box = (
        f"$D_{{W-H}}$ = {D_wh_nm:.2f} nm\n"
        f"$\\varepsilon$ = {microstrain:.5f} ({microstrain * 100:.2f}%)\n"
        f"$R^2$ = {r2_wh:.4f}"
    )
    ax2.text(
        0.04, 0.92, stats_box, transform=ax2.transAxes, fontsize=9.5,
        verticalalignment="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray")
    )
    ax2.set_xlabel(r"$4\sin\theta$")
    ax2.set_ylabel(r"$\beta\cos\theta$ (rad)")
    ax2.set_title("Williamson–Hall Plot", fontweight="bold")
    ax2.set_xlim(0, df["x_4sin_theta"].max() * 1.1)
    ax2.set_ylim(0, df["y_beta_cos_theta"].max() * 1.15)
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.show()
    return df


# ---------------------------------------------------------
# 6. Example Usage
# ---------------------------------------------------------
if __name__ == "__main__":
    results_df = run_xrd_analysis(
        filepath=r"D:\PhD\PhD_IITM\04_Characterization\XRD\Ni- Nioxides.xy",
        wavelength_nm=0.15406,  # Cu K-alpha
        K=0.9,
        fwhm_inst_deg=0.08,     # Change to 0.0 if you don't have your standard FWHM yet
        lam=1e7,
        p=0.005,
        prominence_frac=0.025,
        fit_window_deg=2.0,
        min_fit_r2=0.88,
    )