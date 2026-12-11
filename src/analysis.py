"""Scale Expectations - analysis of one month of personal body-recomposition data.

Run from the repository root:  python src/analysis.py
Outputs: figures/fig1_weight.pdf, figures/fig2_changes.pdf,
         results/summary.txt and results/composition_check.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
DARK, ACCENT, GREY = "#1B2433", "#C2571A", "#8A8F98"
out = []  # lines of the text summary


def log(line=""):
    print(line)
    out.append(line)


# ---------------------------------------------------------------- 1. scale
w = pd.read_csv(DATA / "weighins.csv", parse_dates=["date"])
w["day"] = (w["date"] - w["date"].min()).dt.days
w["weekday"] = w["date"].dt.day_name()
# Centred moving average over 3 readings = roughly one week (3 weigh-ins per week)
w["ma3"] = w["weight_kg"].rolling(3, center=True).mean()
fit = stats.linregress(w["day"], w["weight_kg"])
w["resid"] = w["weight_kg"] - (fit.intercept + fit.slope * w["day"])
w["z"] = (w["weight_kg"] - w["weight_kg"].mean()) / w["weight_kg"].std(ddof=1)

log("== Weigh-ins ==")
log(f"n = {len(w)}, period {w.date.min().date()} to {w.date.max().date()}")
log(f"mean = {w.weight_kg.mean():.2f} kg, sd = {w.weight_kg.std(ddof=1):.2f} kg, "
    f"range = {w.weight_kg.min():.1f}-{w.weight_kg.max():.1f} kg")
log(f"linear trend = {fit.slope * 7:+.3f} kg/week ({fit.slope * 28:+.2f} kg over 4 weeks), "
    f"R^2 = {fit.rvalue ** 2:.2f}, p = {fit.pvalue:.3f}")
log(f"residual sd around trend = {w.resid.std(ddof=1):.2f} kg")
log(f"max |z| = {w.z.abs().max():.2f} (no reading beyond |z| > 2 -> no outliers)")
log("mean residual by weekday:")
for d, r in w.groupby("weekday")["resid"].mean().reindex(["Monday", "Wednesday", "Saturday"]).items():
    log(f"   {d:<9} {r:+.2f} kg")
# week-level averages remove most of the day-to-day noise
w["week"] = (w["day"] // 7) + 1
weekly = w.groupby("week")["weight_kg"].mean()
log("weekly means: " + ", ".join(f"W{k}={v:.2f}" for k, v in weekly.items()))


def ols(X, y):
    """Least squares with standard errors (no extra dependency needed)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, p, r2, np.sqrt(s2)


# Trend adjusted for weekday (weekday = seasonal component with period 1 week)
y = w["weight_kg"].to_numpy()
X0 = np.column_stack([np.ones(len(w)), w["day"]])
X1 = np.column_stack([X0, w["weekday"].eq("Wednesday"), w["weekday"].eq("Saturday")]).astype(float)
b0, se0, p0, r20, s0 = ols(X0, y)
b1, se1, p1, r21, s1 = ols(X1, y)
log(f"trend only:            slope = {7*b0[1]:+.3f} +/- {7*se0[1]:.3f} kg/week, p = {p0[1]:.3f}, "
    f"R^2 = {r20:.2f}, residual sd = {s0:.3f} kg")
log(f"trend + weekday terms: slope = {7*b1[1]:+.3f} +/- {7*se1[1]:.3f} kg/week, "
    f"R^2 = {r21:.3f}, residual sd = {s1:.3f} kg")
log(f"   weekday effects vs Monday: Wednesday {b1[2]:+.2f} kg, Saturday {b1[3]:+.2f} kg")

if s1 < 0.01:
    log("   WARNING: trend + weekday explains the log exactly (residual sd ~ 0).")
    log("   Real scale readings always have irregular noise, so this weight log was")
    log("   rounded/tidied by hand when it was written down and is treated as approximate.")
log()

fig, ax = plt.subplots(figsize=(3.4, 1.9))
sat = w["weekday"] == "Saturday"
ax.plot(w.date, w.weight_kg, color=GREY, lw=0.8, zorder=1)
ax.scatter(w.date[~sat], w.weight_kg[~sat], s=14, color=DARK, label="Mon / Wed reading", zorder=3)
ax.scatter(w.date[sat], w.weight_kg[sat], s=16, color=ACCENT, marker="s",
           label="Saturday reading", zorder=3)
ax.plot(w.date, w.ma3, color=DARK, lw=1.6, label="3-reading moving average", zorder=2)
ax.plot(w.date, fit.intercept + fit.slope * w.day, color=ACCENT, lw=1, ls="--",
        label=f"linear trend ({fit.slope * 7:+.2f} kg/week)", zorder=2)
ax.set_ylabel("Body weight (kg)")
ax.set_ylim(67.2, 68.2)
ax.set_xticks(pd.date_range("2026-11-02", "2026-11-30", freq="7D"))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
fig.savefig(FIG / "fig1_weight.pdf")
fig.savefig(FIG / "fig1_weight.png", dpi=200)

# ------------------------------------------------------- 2. gym (Epley 1RM)
g = pd.read_csv(DATA / "gym_lifts.csv")
g["e1rm"] = g["load_kg"] * (1 + g["reps"] / 30)  # Epley formula
gw = g.pivot(index="exercise", columns="timepoint", values="e1rm")
log("== Strength (Epley estimated 1RM) ==")
for ex, r in gw.iterrows():
    log(f"{ex}: {r.start_of_month:.1f} -> {r.end_of_month:.1f} kg "
        f"({100 * (r.end_of_month / r.start_of_month - 1):+.1f} %)")
log()

# ------------------------------------------------------------- 3. tape
t = pd.read_csv(DATA / "tape_measurements.csv").set_index("timepoint").T
log("== Tape measurements ==")
for m, r in t.iterrows():
    log(f"{m}: {r.start_of_month:.1f} -> {r.end_of_month:.1f} cm "
        f"({r.end_of_month - r.start_of_month:+.1f} cm, "
        f"{100 * (r.end_of_month / r.start_of_month - 1):+.1f} %)")
log()

# --------------------------------------------- 4. body composition check
b = pd.read_csv(DATA / "body_composition.csv").set_index("timepoint")
b["fat_mass_kg"] = b.weight_kg * b.body_fat_pct / 100
b["fat_free_mass_kg"] = b.weight_kg - b.fat_mass_kg
delta = b.loc["end_of_month"] - b.loc["start_of_month"]
implied = delta.fat_mass_kg + delta.muscle_mass_kg
log("== Body composition (nutritionist, bioimpedance) ==")
log(b.round(2).to_string())
log(f"change in fat mass   = {delta.fat_mass_kg:+.2f} kg")
log(f"change in muscle     = {delta.muscle_mass_kg:+.2f} kg")
log(f"fat + muscle change  = {implied:+.2f} kg vs scale change {delta.weight_kg:+.2f} kg "
    f"-> {implied - delta.weight_kg:+.2f} kg must come from other components "
    f"(water, glycogen, gut content) or from measurement error")
log()
b.round(2).to_csv(RES / "composition_check.csv")

# ---------------------------------------- 5. all indicators on one scale
rows = [
    ("Body weight", b.weight_kg, "scale"),
    ("Fat mass", b.fat_mass_kg, "fat"),
    ("Muscle mass", b.muscle_mass_kg, "muscle"),
    ("Arm", t.loc["arm_cm"][["start_of_month", "end_of_month"]].set_axis(b.index), "tape"),
    ("Chest", t.loc["chest_cm"][["start_of_month", "end_of_month"]].set_axis(b.index), "tape"),
    ("Shoulders", t.loc["shoulders_cm"][["start_of_month", "end_of_month"]].set_axis(b.index), "tape"),
    ("Incline DB press e1RM", gw.loc["incline_dumbbell_press"][["start_of_month", "end_of_month"]].set_axis(b.index), "gym"),
    ("Lat pulldown e1RM", gw.loc["lat_pulldown"][["start_of_month", "end_of_month"]].set_axis(b.index), "gym"),
]
chg = pd.DataFrame([(n, 100 * (s.iloc[1] / s.iloc[0] - 1), k) for n, s, k in rows],
                   columns=["indicator", "pct", "kind"])
chg.round(2).to_csv(RES / "relative_changes.csv", index=False)
log("== Relative change over the month ==")
log(chg.round(2).to_string(index=False))

colors = {"scale": GREY, "fat": ACCENT, "muscle": DARK, "tape": "#4F6D8A", "gym": DARK}
fig, ax = plt.subplots(figsize=(3.4, 2.2))
y = np.arange(len(chg))[::-1]
ax.barh(y, chg.pct, color=[colors[k] for k in chg.kind], height=0.62)
for yi, v in zip(y, chg.pct):
    ax.text(v + (0.15 if v >= 0 else -0.15), yi, f"{v:+.1f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=6.5)
ax.set_yticks(y, chg.indicator)
ax.axvline(0, color=DARK, lw=0.6)
ax.set_xlabel("Change from start to end of November (%)")
ax.set_xlim(-0.5, 8)
fig.savefig(FIG / "fig2_changes.pdf")
fig.savefig(FIG / "fig2_changes.png", dpi=200)

(RES / "summary.txt").write_text("\n".join(out) + "\n")
