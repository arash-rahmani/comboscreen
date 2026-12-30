import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from comboscreen import *

df = simulate_plate()
ratio, (lo, hi) = edge_effect(df)
print(f"edge ratio {ratio:.3f}  CI [{lo:.3f},{hi:.3f}]  (truth: 0.88)")
df = flag_outliers(df)
print("flagged", int(df.outlier.sum()), "of", int(df.is_outlier_truth.sum()), "true outliers; caught",
      int((df.outlier & df.is_outlier_truth).sum()), "false alarms", int((df.outlier & ~df.is_outlier_truth).sum()))

# naive vs corrected
naive_est, naive_ci = bootstrap_ci(df)
clean = correct_edge(df, ratio)
est, ci = bootstrap_ci(clean)
print(f"mean Bliss excess  naive {naive_est:.3f} {tuple(round(x,3) for x in naive_ci)}  corrected {est:.3f} {tuple(round(x,3) for x in ci)}")

da = df[(df.dose_b == 0)].groupby("dose_a").signal.mean()
pa = fit_single(da.index.values, da.values / da.iloc[0])
print("fit A (truth top1.0 bottom0.05 ec50 0.4 slope1.3):", np.round(pa, 3))

m, bliss, hsa = synergy_matrices(clean)
lo_m, hi_m = cell_ci(clean)
sig = (lo_m > 0)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
im = ax[0].imshow(bliss.values, cmap="RdBu_r", vmin=-0.3, vmax=0.3, origin="lower")
for i in range(bliss.shape[0]):
    for j in range(bliss.shape[1]):
        if sig[i, j] and i > 0 and j > 0:
            ax[0].text(j, i, "*", ha="center", va="center", fontsize=14)
ax[0].set_title("Bliss excess (red = synergy)\n* = 95% CI above 0")
ax[0].set_xlabel("drug B dose index"); ax[0].set_ylabel("drug A dose index")
plt.colorbar(im, ax=ax[0], fraction=0.046)
ax[1].imshow(hsa.values, cmap="RdBu_r", vmin=-0.3, vmax=0.3, origin="lower")
ax[1].set_title("HSA excess"); ax[1].set_xlabel("drug B dose index")
x = np.logspace(-2, 1, 100)
ax[2].semilogx(da.index[1:], (da / da.iloc[0]).values[1:], "o", label="drug A data")
ax[2].semilogx(x, hill(x, *pa), "-", label="4PL fit")
ax[2].set_title("Single agent fit, drug A"); ax[2].legend(); ax[2].set_xlabel("dose"); ax[2].set_ylabel("viability")
plt.tight_layout(); plt.savefig("combo_demo.png", dpi=130)
df.to_csv("synthetic_plate.csv", index=False)
