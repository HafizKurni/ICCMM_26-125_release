#!/usr/bin/env python3
"""Post-process benchmark outputs with the failed-run rule applied.

A run is classified as failed-to-converge when test accuracy < 90%.  Exactly one
run meets that rule (CNN-A-wide seed 1, 30.08%).  Primary tables exclude it;
sensitivity tables report both.  All numbers derive from saved predictions.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

RUNS = "runs"
RESULTS = "results"
OUT = os.path.join(RESULTS, "paper")
FAIL_ACC = 90.0
LABEL = {
    "cnn_a": "CNN-A (2 conv)", "cnn_b": "CNN-B (4 conv)", "cnn_c": "CNN-C (6 conv)",
    "cnn_a_wide": "CNN-A-wide (2 conv)", "cnn_c_slim": "CNN-C-slim (6 conv)",
    "lenet5": "LeNet-5", "resnet18s": "ResNet-18 (small input)",
    "mobilenetv2s": "MobileNetV2 (0.5)",
}
DESIGN_2X2 = {"cnn_a": ("2", "low"), "cnn_c_slim": ("6", "low"),
              "cnn_a_wide": ("2", "high"), "cnn_c": ("6", "high")}
PAIRS = [("cnn_a", "cnn_b"), ("cnn_b", "cnn_c"), ("cnn_a", "cnn_c"),
         ("cnn_a", "cnn_c_slim"), ("cnn_a_wide", "cnn_c"),
         ("cnn_a", "cnn_a_wide"), ("cnn_c_slim", "cnn_c"),
         ("cnn_c", "resnet18s"), ("cnn_c", "lenet5"), ("cnn_c", "mobilenetv2s")]


def mean_sd_ci(v):
    v = np.asarray(v, float)
    n = len(v)
    m, sd = v.mean(), v.std(ddof=1) if n > 1 else 0.0
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return m, sd, m - half, m + half


def metrics(y, probs):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred) * 100, error=(1 - accuracy_score(y, pred)) * 100,
                precision=p, recall=r, f1=f,
                auc=roc_auc_score(y, probs, multi_class="ovr", average="macro"))


def load_run(d):
    c = json.load(open(os.path.join(d, "config.json")))
    z = np.load(os.path.join(d, "test_probs.npz"))
    m = metrics(z["y"], z["probs"])
    m.update(model=c["model"], seed=c["seed"], params=c["params"], best_epoch=c["best_epoch"],
             train_minutes=c["train_seconds"] / 60)
    return m, z["y"], z["probs"]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, store = [], {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*_f100"))):
        if not os.path.exists(os.path.join(d, "test_probs.npz")):
            continue
        m, y, p = load_run(d)
        rows.append(m)
        store[(m["model"], m["seed"])] = (y, p)
    pr = pd.DataFrame(rows).sort_values(["model", "seed"])
    pr["converged"] = pr.accuracy >= FAIL_ACC
    pr.to_csv(os.path.join(OUT, "per_run_all.csv"), index=False)
    conv = pr[pr.converged].copy()
    conv.to_csv(os.path.join(OUT, "per_run_converged.csv"), index=False)

    # ---- Table 3 -----------------------------------------------------------
    def table3(df, path):
        out = []
        for mdl, g in df.groupby("model", sort=False):
            row = dict(model=mdl, label=LABEL.get(mdl, mdl), seeds=len(g),
                       params=int(g.params.iloc[0]))
            for col in ["accuracy", "error", "precision", "recall", "f1", "auc"]:
                m, sd, lo, hi = mean_sd_ci(g[col])
                row[f"{col}_mean"], row[f"{col}_sd"] = m, sd
                row[f"{col}_ci_low"], row[f"{col}_ci_high"] = lo, hi
            row["best_epoch_mean"] = g.best_epoch.mean()
            row["train_minutes_mean"] = g.train_minutes.mean()
            out.append(row)
        t = pd.DataFrame(out).sort_values("params")
        t.to_csv(path, index=False)
        return t

    t3_all = table3(pr, os.path.join(OUT, "table3_all.csv"))
    t3 = table3(conv, os.path.join(OUT, "table3_converged.csv"))

    pretty = pd.DataFrame([dict(
        Model=r["label"], Params=f"{r['params'] / 1e6:.2f}M", Seeds=r["seeds"],
        Accuracy=f"{r['accuracy_mean']:.2f} ± {r['accuracy_sd']:.2f}",
        CI=f"{r['accuracy_ci_low']:.2f}–{r['accuracy_ci_high']:.2f}",
        Error=f"{r['error_mean']:.2f}", F1=f"{r['f1_mean']:.4f}",
        AUC=f"{r['auc_mean']:.5f}",
        Epoch=f"{r['best_epoch_mean']:.1f}", Minutes=f"{r['train_minutes_mean']:.1f}")
        for _, r in t3.iterrows()])
    pretty.to_csv(os.path.join(OUT, "table3_pretty.csv"), index=False)

    # ---- Pairwise statistics ----------------------------------------------
    def pairwise(df, path):
        have = {(r.model, r.seed) for r in df.itertuples()}
        st = []
        for m1, m2 in PAIRS:
            seeds = sorted({s for (mm, s) in have if mm == m1} &
                           {s for (mm, s) in have if mm == m2})
            if not seeds:
                continue
            acc1 = [df[(df.model == m1) & (df.seed == s)].accuracy.iloc[0] for s in seeds]
            acc2 = [df[(df.model == m2) & (df.seed == s)].accuracy.iloc[0] for s in seeds]
            diff = np.array(acc2) - np.array(acc1)
            t_p = stats.ttest_rel(acc2, acc1).pvalue if len(seeds) > 1 else float("nan")
            mc = []
            for s in seeds:
                y, p1 = store[(m1, s)]
                _, p2 = store[(m2, s)]
                c1, c2 = p1.argmax(1) == y, p2.argmax(1) == y
                tab = [[int(np.sum(c1 & c2)), int(np.sum(c1 & ~c2))],
                       [int(np.sum(~c1 & c2)), int(np.sum(~c1 & ~c2))]]
                mc.append(mcnemar(tab, exact=(tab[0][1] + tab[1][0]) < 25, correction=True).pvalue)
            st.append(dict(model_1=m1, model_2=m2, seeds=len(seeds),
                           mean_diff_pp=diff.mean(),
                           sd_diff_pp=diff.std(ddof=1) if len(seeds) > 1 else 0.0,
                           paired_t_p=t_p, mcnemar_p_median=float(np.median(mc)),
                           mcnemar_seeds_p_lt_005=int(np.sum(np.array(mc) < 0.05))))
        s = pd.DataFrame(st)
        ok = s.paired_t_p.notna()
        s.loc[ok, "paired_t_p_holm"] = multipletests(s.loc[ok, "paired_t_p"], method="holm")[1]
        s.to_csv(path, index=False)
        return s

    s_all = pairwise(pr, os.path.join(OUT, "stats_pairwise_all.csv"))
    s_conv = pairwise(conv, os.path.join(OUT, "stats_pairwise_converged.csv"))

    # ---- ANOVA (2x2 depth x capacity) --------------------------------------
    def anova(df, path):
        import statsmodels.formula.api as smf
        from statsmodels.stats.anova import anova_lm
        sub = df[df.model.isin(DESIGN_2X2)].copy()
        sub["depth"] = sub.model.map(lambda k: DESIGN_2X2[k][0])
        sub["capacity"] = sub.model.map(lambda k: DESIGN_2X2[k][1])
        fit = smf.ols("error ~ C(depth) * C(capacity)", data=sub).fit()
        an = anova_lm(fit, typ=2)
        an["partial_eta_sq"] = an["sum_sq"] / (an["sum_sq"] + an.loc["Residual", "sum_sq"])
        an.loc["Residual", "partial_eta_sq"] = np.nan
        an.to_csv(path)
        return an

    a_conv = anova(conv, os.path.join(OUT, "anova_converged.csv"))
    anova(pr, os.path.join(OUT, "anova_all.csv"))

    # ---- Training-size curve ----------------------------------------------
    scale_rows = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*_f*"))):
        cfgp = os.path.join(d, "config.json")
        if not os.path.exists(os.path.join(d, "test_probs.npz")):
            continue
        c = json.load(open(cfgp))
        if c["model"] not in ("cnn_a", "cnn_c", "cnn_a_wide", "cnn_c_slim"):
            continue
        m, _, _ = load_run(d)
        scale_rows.append(dict(model=c["model"], seed=c["seed"], fraction=c["train_fraction"],
                               n_train=c["n_train"],
                               accuracy=m["accuracy"], converged=m["accuracy"] >= FAIL_ACC))
    sc = pd.DataFrame(scale_rows)
    sc.to_csv(os.path.join(OUT, "scale_per_run.csv"), index=False)
    agg = (sc[sc.converged].groupby(["model", "fraction"])
           .agg(n_train=("n_train", "first"), acc_mean=("accuracy", "mean"),
                acc_sd=("accuracy", "std"), seeds=("seed", "nunique")).reset_index())
    agg["error_mean"] = 100 - agg.acc_mean
    agg["error_sd"] = agg.acc_sd
    agg.to_csv(os.path.join(OUT, "table_scale_converged.csv"), index=False)
    all_agg = (sc.groupby(["model", "fraction"])
               .agg(acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                    seeds=("seed", "nunique")).reset_index())
    all_agg["error_mean"] = 100 - all_agg.acc_mean
    all_agg.to_csv(os.path.join(OUT, "table_scale_all.csv"), index=False)

    # ---- Cross-dataset -----------------------------------------------------
    xd = pd.read_csv(os.path.join(RESULTS, "xdata_per_run.csv"))
    xd = xd.merge(pr[["model", "seed", "converged"]], on=["model", "seed"], how="left")
    xd.to_csv(os.path.join(OUT, "xdata_per_run_flagged.csv"), index=False)
    xa = (xd[xd.converged].groupby(["model", "dataset"])
          .agg(acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
               in_domain=("in_domain_accuracy", "mean"), seeds=("seed", "nunique")).reset_index())
    xa["drop_pp"] = xa.in_domain - xa.acc_mean
    xa.to_csv(os.path.join(OUT, "table5_converged.csv"), index=False)

    # ---- Efficiency --------------------------------------------------------
    eff = pd.read_csv(os.path.join(RESULTS, "table4_efficiency.csv"))
    eff.to_csv(os.path.join(OUT, "table4_efficiency.csv"), index=False)

    # ---- Figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [m for m in DESIGN_2X2] + ["cnn_b", "lenet5", "resnet18s", "mobilenetv2s"]
    order = [m for m in order if m in set(conv.model)]

    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=200)
    for i, mdl in enumerate(order):
        v = conv[conv.model == mdl].error.values
        c = "#4C72B0" if mdl.startswith("cnn") else "#7f7f7f"
        ax.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, s=14, color=c, alpha=.75, zorder=3)
        m = v.mean()
        ax.plot([i - .28, i + .28], [m, m], color="black", lw=1.6, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([LABEL[m].replace(" (", "\n(") for m in order], fontsize=7)
    ax.set_ylabel("Test error (%)")
    ax.set_title("Test error across seeds (converged runs only)", fontsize=9)
    ax.grid(axis="y", which="both", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_test_error_converged.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=200)
    ann = {"lenet5": (9, -2, "left"), "cnn_a": (9, -11, "left"),
           "cnn_c_slim": (-9, 3, "right"), "mobilenetv2s": (9, -9, "left"),
           "cnn_b": (-9, 9, "right"), "cnn_c": (0, 12, "center"),
           "cnn_a_wide": (9, 0, "left"), "resnet18s": (0, 12, "center")}
    for _, r in t3.iterrows():
        ax.errorbar(r.params / 1e6, r.accuracy_mean, yerr=r.accuracy_sd, fmt="o", ms=4,
                    capsize=2, color="#4C72B0" if r.model.startswith("cnn") else "#7f7f7f")
        dx, dy, ha = ann.get(r.model, (4, 4, "left"))
        ax.annotate(r.label.split(" (")[0], (r.params / 1e6, r.accuracy_mean),
                    textcoords="offset points", xytext=(dx, dy), fontsize=6.5, ha=ha,
                    va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.038, 26)
    ax.set_ylim(98.45, 99.62)
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy versus model size", fontsize=9)
    ax.grid(alpha=.25, which="major")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_accuracy_vs_params_converged.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=200)
    styles = {"cnn_a": ("#4C72B0", "o"), "cnn_c": ("#C44E52", "s"),
              "cnn_a_wide": ("#55A868", "^"), "cnn_c_slim": ("#8172B2", "D")}
    for mdl, (col, mk) in styles.items():
        g = agg[agg.model == mdl].sort_values("n_train")
        if not len(g):
            continue
        ax.errorbar(g.n_train, g.error_mean, yerr=g.error_sd, marker=mk, color=col,
                    capsize=2, ms=4, label=LABEL[mdl].split(" (")[0])
    ticks = sorted(agg.n_train.unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t / 1000:.1f}k".replace(".0k", "k") for t in ticks])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_xlabel("Training images")
    ax.set_ylabel("Test error (%)")
    ax.set_title("Test error versus training-set size", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    ax.grid(alpha=.25, which="major")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_training_size_converged.png"))
    plt.close(fig)

    # ---- Summary JSON ------------------------------------------------------
    def pick(df, model, col="accuracy_mean"):
        r = df[df.model == model]
        return float(r[col].iloc[0]) if len(r) else None

    summary = dict(
        failed_run=dict(model="cnn_a_wide", seed=1,
                        test_accuracy=float(pr[(pr.model == "cnn_a_wide") & (pr.seed == 1)].accuracy.iloc[0]),
                        criterion=f"test accuracy < {FAIL_ACC}%"),
        converged_runs=int(pr.converged.sum()), total_runs=int(len(pr)),
        table3=json.loads(t3.to_json(orient="records")),
        table3_all=json.loads(t3_all.to_json(orient="records")),
        stats_converged=json.loads(s_conv.to_json(orient="records")),
        stats_all=json.loads(s_all.to_json(orient="records")),
        anova_converged=json.loads(a_conv.reset_index().to_json(orient="records")),
        cross_dataset=json.loads(xa.to_json(orient="records")),
        scale=json.loads(agg.to_json(orient="records")),
    )
    with open(os.path.join(OUT, "paper_numbers.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(t3[["label", "seeds", "accuracy_mean", "accuracy_sd"]].to_string(index=False))
    print("\nANOVA (converged):")
    print(a_conv)
    print("\nCross-dataset (converged):")
    print(xa.to_string(index=False))
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
