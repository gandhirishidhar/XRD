import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Input constants and peak data
K = 0.9
wavelength_nm = 0.15406  # Cu K-alpha in nm

data = {
    "hkl": ["(111)", "(200)", "(220)", "(311)", "(222)"],
    "two_theta": [44.50, 51.85, 76.38, 92.94, 98.45],  # degrees
    "fwhm_deg": [0.48, 0.53, 0.68, 0.82, 0.88],        # degrees (corrected for instrument broadening)
}
df = pd.DataFrame(data)

# 2. Unit conversions
df["theta_rad"] = np.deg2rad(df["two_theta"] / 2.0)
df["beta_rad"] = np.deg2rad(df["fwhm_deg"])

# 3. Debye-Scherrer crystallite size (nm)
df["D_scherrer_nm"] = (K * wavelength_nm) / (df["beta_rad"] * np.cos(df["theta_rad"]))

# 4. Williamson-Hall axes
df["x_4sin_theta"] = 4.0 * np.sin(df["theta_rad"])
df["y_beta_cos_theta"] = df["beta_rad"] * np.cos(df["theta_rad"])

# 5. Linear regression: y = slope * x + intercept
slope, intercept = np.polyfit(df["x_4sin_theta"], df["y_beta_cos_theta"], 1)
y_fit = slope * df["x_4sin_theta"] + intercept

# Compute R-squared
ss_res = np.sum((df["y_beta_cos_theta"] - y_fit) ** 2)
ss_tot = np.sum((df["y_beta_cos_theta"] - np.mean(df["y_beta_cos_theta"])) ** 2)
r2 = 1.0 - (ss_res / ss_tot)

D_wh_nm = (K * wavelength_nm) / intercept
microstrain = slope

# Print summary
print(df[["hkl", "two_theta", "fwhm_deg", "D_scherrer_nm", "x_4sin_theta", "y_beta_cos_theta"]].round(5))
print(f"\nAverage Scherrer D : {df['D_scherrer_nm'].mean():.2f} ± {df['D_scherrer_nm'].std():.2f} nm")
print(f"W-H Crystallite D  : {D_wh_nm:.2f} nm")
print(f"W-H Microstrain    : {microstrain:.6f} ({microstrain * 100:.3f}%)")
print(f"R-squared          : {r2:.4f}")

# 6. Plot Williamson-Hall regression
fig, ax = plt.subplots(figsize=(7, 5), dpi=150)

ax.scatter(df["x_4sin_theta"], df["y_beta_cos_theta"], color="#1f77b4", s=65, zorder=3, label="Experimental peaks")

# Annotate each point with its (hkl) index
for _, row in df.iterrows():
    ax.annotate(
        row["hkl"],
        (row["x_4sin_theta"], row["y_beta_cos_theta"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=9,
    )

# Plot regression line extended slightly toward the intercept
x_line = np.linspace(0, df["x_4sin_theta"].max() * 1.05, 100)
y_line = slope * x_line + intercept
ax.plot(x_line, y_line, color="#d62728", linestyle="--", linewidth=1.8, label="Linear fit (UDM)")

# Annotation box
textstr = (
    f"y = {slope:.5f}x + {intercept:.5f}\n"
    f"$R^2$ = {r2:.4f}\n"
    f"$D_{{W-H}}$ = {D_wh_nm:.2f} nm\n"
    f"$\\varepsilon$ = {microstrain:.4f} ({microstrain*100:.2f}%)"
)
ax.text(
    0.05, 0.93, textstr, transform=ax.transAxes, fontsize=9.5,
    verticalalignment="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray")
)

ax.set_xlabel(r"$4\sin\theta$", fontsize=11)
ax.set_ylabel(r"$\beta\cos\theta$ (rad)", fontsize=11)
ax.set_title("Williamson–Hall Plot (Uniform Deformation Model)", fontsize=12, fontweight="bold")
ax.set_xlim(0, df["x_4sin_theta"].max() * 1.1)
ax.set_ylim(0, df["y_beta_cos_theta"].max() * 1.15)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()