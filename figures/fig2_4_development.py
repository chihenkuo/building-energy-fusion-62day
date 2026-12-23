"""Figures 2-4: single-model benchmark, fixed fusion with error accounting, learned allocation."""
from figstyle import *
import numpy as np
import pandas as pd

LGB = {"ASHRAE": 1.086473, "CU-BEMS": 0.364223}

# ---------------- Figure 2: single-model benchmark relative to LightGBM ----------------
models = [  # name, family, ASHRAE, CU-BEMS  (Tables S7, S19, S24, S26, S30, S21)
    ("Weekly profile (S)", "Statistical", 1.0818, 0.3688),
    ("Tree + weekly (½L+½S)", "Statistical", 1.0143, 0.3456),
    ("Hurdle LightGBM (H)", "Tree", 0.986039, 0.370409),
    ("LSTM", "Recurrent/conv.", 1.0724, 0.4288),
    ("xLSTM", "Recurrent/conv.", 1.086026, 0.401429),
    ("TCN", "Recurrent/conv.", 1.0887, 0.4997),
    ("ConvTimeNet", "Recurrent/conv.", 1.275785, 0.485898),
    ("TimesNet", "Recurrent/conv.", 1.157198, 0.378969),
    ("DLinear", "MLP/linear", 1.1610, 0.4013),
    ("NHITS", "MLP/linear", 1.4556, 0.6140),
    ("TSMixer", "MLP/linear", 1.128861, 0.375043),
    ("TiDE", "MLP/linear", 1.156053, 0.395630),
    ("TimeMixer", "MLP/linear", 1.259106, 0.418272),
    ("PatchTST", "Transformer", 1.3263, 0.4833),
    ("TFT", "Transformer", 1.1431, 0.5104),
    ("TimeXer", "Transformer", 1.182050, 0.407909),
    ("iTransformer", "Transformer", 1.205983, 0.414357),
    ("TimeMAE (scratch, 400)", "Transformer", 1.158502, 0.424416),
    ("AutoTimes (GPT-2)", "Pretrained", 1.140970, 0.498381),
    ("Chronos-2 (C)", "Pretrained", 1.0705, 0.3639),
    ("TimesFM 3.0 (T)", "Pretrained", 1.0276, 0.4100),
    ("Chronos-2 fine-tuned", "Pretrained", 1.005610, float("nan")),
]
fam_col = {"Statistical": C["grey"], "Tree": C["orange"], "Recurrent/conv.": C["sky"],
           "MLP/linear": C["green"], "Transformer": C["purple"], "Pretrained": C["red"]}
df = pd.DataFrame(models, columns=["model", "family", "ASHRAE", "CU-BEMS"])
for ds in LGB:
    df[ds + "_g"] = 100 * (LGB[ds] - df[ds]) / LGB[ds]
df = df.sort_values("ASHRAE_g").reset_index(drop=True)
df.to_csv(OUT / "Fig2_data.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 92 * MM), sharey=True)
y = np.arange(len(df))
for ax, ds, letter in zip(axes, LGB, "ab"):
    g = df[ds + "_g"].to_numpy()
    shown = np.clip(np.nan_to_num(g, nan=0.0), -45, 20)
    ax.barh(y, shown, color=[fam_col[f] for f in df.family], height=0.68, zorder=3)
    for yi, gi in zip(y, g):
        if np.isnan(gi):
            ax.text(0.8, yi, "n/a", va="center", fontsize=6, color="#555555")
    for yi, gi, si in zip(y, g, shown):
        if gi < -45:
            ax.text(-44.5, yi, f"{gi:.0f}%", va="center", ha="left", fontsize=6, color="white", zorder=4)
    ax.axvline(0, color="k", lw=0.7, zorder=4)
    hgrid(ax)
    ax.set_xlim(-46, 12)
    ax.set_xlabel("RMSLE change vs. direct LightGBM (%)\n(positive = lower error)")
    panel(ax, letter, f"{ds} development, equal-origin mean")
axes[0].set_yticks(y, df.model)
axes[0].tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in fam_col.values()]
fig.legend(handles, fam_col.keys(), ncol=6, loc="lower center", bbox_to_anchor=(0.55, -0.06))
fig.tight_layout(w_pad=1.2)
save(fig, "Fig2_single_model_benchmark")

# ---------------- Figure 3: fixed fusion and exact error accounting ----------------
mix = pd.read_csv(SRC / "data/Figure_1/main_fixed_mixtures.csv")
lab = {"reference": "Direct LightGBM (L)", "hurdle": "Hurdle (H)", "equal3_chronos": "E3 = L,S,C",
       "equal4": "E4 = E3 + T", "half_hurdle_equal4": "H4 = ½H + ½E4",
       "equal5_lstm": "E4 + LSTM (equal 1/5)", "half_lstm_equal4": "½LSTM + ½E4", "lstm_native": "LSTM"}
order = list(lab)
dec = pd.read_csv(SRC / "data/Figure_2/figure1_plotted_values.csv")
fig = plt.figure(figsize=(DOUBLE, 70 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.55)
for k, (ds, name) in enumerate([("main", "ASHRAE"), ("external", "CU-BEMS")]):
    ax = fig.add_subplot(gs[k])
    d = mix[mix.dataset == ds].set_index("arm").loc[order[::-1]]
    e4 = d.loc["equal4", "rmsle"]
    best = d.rmsle.idxmin()
    cols = [C["red"] if a == best else C["blue"] for a in d.index]
    ax.scatter(d.rmsle, np.arange(len(d)), c=cols, s=16, zorder=3)
    ax.axvline(e4, color=C["grey"], ls="--", lw=0.7)
    hgrid(ax)
    if k == 0:
        ax.set_yticks(np.arange(len(d)), [lab[a] for a in d.index])
    else:
        ax.set_yticks(np.arange(len(d)), [])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Equal-origin mean RMSLE")
    panel(ax, "ab"[k], name)
ax = fig.add_subplot(gs[2])
comp = [("hurdle_half", "½H + ½E4"), ("lstm_fifth", "E4 + LSTM (1/5)"), ("lstm_half", "½LSTM + ½E4")]
w = 0.36
for j, (ds, name, off) in enumerate([("main", "ASHRAE", -w / 2), ("external", "CU-BEMS", w / 2)]):
    d = dec[dec.dataset == ds].set_index("comparison").loc[[c for c, _ in comp]]
    yy = np.arange(len(comp)) + off
    ax.barh(yy, d.cost_percent, height=w, color=C["orange"], alpha=1 if j == 0 else 0.55, zorder=3)
    ax.barh(yy, d.negative_disagreement_percent, height=w, color=C["blue"], alpha=1 if j == 0 else 0.55, zorder=3)
    ax.scatter(d.net_percent, yy, marker="D", s=12, color="k", zorder=4)
    for yi, n in zip(yy, d.net_percent):
        ax.text(38.5, yi, f"{n:+.1f}", va="center", ha="right", fontsize=6)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(np.arange(len(comp)), [n for _, n in comp]); ax.tick_params(axis="y", length=0)
ax.set_xlim(-19, 39); ax.invert_yaxis()
ax.set_xlabel("Change in MSE (% of E4 MSE)")
hgrid(ax)
panel(ax, "c", "Fusion error accounting")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend([Patch(color=C["orange"]), Patch(color=C["blue"]), Line2D([], [], marker="D", ls="", color="k", ms=3),
           Patch(color="#999999"), Patch(color="#DDDDDD")],
          ["Excess expert error", "− Disagreement", "Net change", "ASHRAE (upper)", "CU-BEMS (lower)"],
          loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=6.3)
save(fig, "Fig3_fixed_fusion")

# ---------------- Figure 4: learned allocation vs simple averages ----------------
T = lambda n: pd.read_csv(SRC / f"tables/{n}.csv", encoding="utf-8-sig")
rows = []
def add(pool, rule, a, c, kind):
    rows.append(dict(pool=pool, rule=rule, ASHRAE=a, CUBEMS=c, kind=kind))
lsh = [("Equal weights", 0.985581, 0.347292, "equal"), ("Global simplex weights", 0.988322, 0.346837, "learned"),
       ("Generic softmax gate", 0.986691, 0.343867, "learned"), ("Gate with historical load descriptors", 0.982605, 0.344100, "learned"),
       ("Conditioned gate plus hurdle heads", 0.983021, 0.345216, "learned")]
for r, a, c, k in lsh: add("L,S,H", r, a, c, k)
for _, r in T("Table_S11").iterrows():
    pool = "L,S,C" if "three" in r.Rule or r.Rule.startswith("Without") else "L,S,C,T"
    add(pool, r.Rule, r["ASHRAE RMSLE"], r["CU-BEMS RMSLE"], "equal" if r.Rule.startswith("Equal") else "learned")
for _, r in T("Table_S15").iterrows():
    if r.Configuration in ("Equal four experts", "Global simplex four", "Conditioned gate four"): continue
    add("L,S,C,T", r.Configuration + " (4)", r.ASHRAE, r["CU-BEMS"], "learned")
for _, r in T("Table_S12").iterrows():
    add("L,S,C,T,H", r.Rule, r["ASHRAE RMSLE"], r["CU-BEMS RMSLE"], "equal" if r.Rule.startswith("Equal") else "learned")
for _, r in T("Table_S16").iterrows():
    if r.Configuration.startswith("MLP"):
        add("MLP gates", r.Configuration, r.ASHRAE, r["CU-BEMS"], "learned")
for r, a, c in [("Ridge residual four experts", 1.000417, 0.344827), ("Direct tree stacking", 1.028797, 0.351484),
                ("Residual tree stacking", 1.018779, 0.350618)]:
    add("Stacking", r, a, c, "learned")
L = pd.DataFrame(rows)
L.to_csv(OUT / "Fig4_data.csv", index=False)
n_learned = int((L.kind == "learned").sum())
best_fixed = {"ASHRAE": 0.961003, "CUBEMS": 0.341000}
pools = ["L,S,H", "L,S,C", "L,S,C,T", "L,S,C,T,H", "MLP gates", "Stacking"]
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 62 * MM), sharey=True)
for ax, ds, name, letter in zip(axes, ["ASHRAE", "CUBEMS"], ["ASHRAE", "CU-BEMS"], "ab"):
    for i, p in enumerate(pools):
        d = L[L.pool == p]
        g = 100 * (best_fixed[ds] - d[ds]) / best_fixed[ds]
        jitter = np.linspace(-0.22, 0.22, len(d)) if len(d) > 1 else [0]
        for (k, gi), jt in zip(zip(d.kind, g), jitter):
            if k == "equal":
                ax.scatter(gi, i + jt, marker="s", s=18, facecolor="white", edgecolor="k", lw=0.7, zorder=4)
            else:
                ax.scatter(gi, i + jt, marker="o", s=12, color=C["blue"], alpha=0.85, zorder=3)
    ax.axvline(0, color=C["red"], lw=0.9)
    hgrid(ax)
    ax.set_xlabel("RMSLE change vs. best fixed mixture (%)\n(positive = learned rule better)")
    panel(ax, letter, f"{name}: best fixed mixture = {'H4' if ds == 'ASHRAE' else 'E3'}")
axes[0].set_yticks(range(len(pools)), ["Gate pool L,S,H", "Gate pool L,S,C", "Gate pool L,S,C,T",
                                        "Gate pool L,S,C,T,H", "Nonlinear MLP gates", "Ridge/tree stacking"])
axes[0].tick_params(axis="y", length=0); axes[0].invert_yaxis()
fig.tight_layout(w_pad=1.0)
fig.legend([Line2D([], [], marker="o", ls="", color=C["blue"], ms=3.5),
                Line2D([], [], marker="s", ls="", mfc="white", mec="k", ms=4),
                Line2D([], [], color=C["red"], lw=0.9)],
               [f"Learned rule (n = {n_learned})", "Equal weights, same pool", "Best fixed mixture"],
               loc="upper center", bbox_to_anchor=(0.55, 0.02), ncol=3, fontsize=6.5)
save(fig, "Fig4_learned_allocation")
print("learned rules:", n_learned, "best learned ASHRAE", L[L.kind == 'learned'].ASHRAE.min(),
      "best learned CU-BEMS", L[L.kind == 'learned'].CUBEMS.min())
