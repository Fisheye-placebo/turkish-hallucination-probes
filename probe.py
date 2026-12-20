"""
probe.py - Step 2: train linear probes on the hidden states and measure how well they
separate correct answers from hallucinated ones.

For every layer a logistic-regression probe is trained and scored with AUROC
(0.5 = chance, 1.0 = perfect separation). Settings:
  EN-CV              train and test on English (5-fold cross-validation)
  TR-CV              train and test on Turkish (5-fold cross-validation)
  EN->TR             train on all English data, test on all Turkish data (the main question)
  EN->TR (centered)  same, but Turkish activations are standardised with their own mean/std
                     (label-free correction for a shift between languages)
  Control            TR-CV with Turkish labels permuted within each question type; should be ~0.5

Within-type AUROC (the headline metric):
  Question type alone predicts correctness to a large degree (continent questions are easy,
  calling-code questions are hard). A probe could score well just by recognising the question
  type. So AUROC is computed separately inside each question type and then averaged. Only types
  with at least MIN_CLASS correct AND MIN_CLASS wrong answers are used.
  Two baselines are reported with the same metric: the model's own mean token log-probability,
  and a "type only" score (the accuracy of the question's type), which is 0.5 within type by design.

The summary picks, for each condition, the layer with the best English within-type AUROC
(chosen on English only, so the Turkish numbers are not tuned on Turkish data), and reports
95% bootstrap intervals resampled within each question type.

Usage:
  python probe.py --run-dir runs --model Qwen2.5-1.5B-Instruct --quants fp16 4bit
  python probe.py --run-dir runs --model Qwen2.5-3B-Instruct --group-by-country   (unseen-country test)
  python probe.py --from-csv results/Qwen2.5-3B-Instruct_probe_results.csv --model Qwen2.5-3B-Instruct --plot-dir figures
"""
import argparse
import csv
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

MIN_CLASS = 15
SETTINGS = ("EN-CV", "TR-CV", "EN->TR", "EN->TR (centered)", "Control")
POS_NAME = {"a": "last answer token", "q": "last prompt token"}


# ---------------------------------------------------------------- metrics
def auroc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")


def eligible_types(y, types):
    out = []
    for t in sorted(set(types)):
        m = types == t
        if min(y[m].sum(), (1 - y[m]).sum()) >= MIN_CLASS:
            out.append(t)
    return out


def auroc_within(y, s, types):
    """AUROC inside each question type, then the mean over types."""
    vals = [roc_auc_score(y[types == t], s[types == t]) for t in eligible_types(y, types)]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_ci(y, s, types=None, n=1000, seed=0):
    """95% interval. If types is given, resampling is done separately inside each type."""
    rng = np.random.default_rng(seed)
    vals = []
    if types is None:
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2:
                vals.append(roc_auc_score(y[i], s[i]))
    else:
        el = eligible_types(y, types)
        if not el:
            return float("nan"), float("nan")
        idx = {t: np.where(types == t)[0] for t in el}
        for _ in range(n):
            per = []
            for t in el:
                i = rng.choice(idx[t], len(idx[t]))
                if len(set(y[i])) == 2:
                    per.append(roc_auc_score(y[i], s[i]))
            vals.append(np.mean(per))
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


# ---------------------------------------------------------------- probe
def fit_predict(Xtr, ytr, Xte, C, scaler_te=None):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return clf.predict_proba((scaler_te or sc).transform(Xte))[:, 1]


def cv_scores(X, y, C, seed=0, k=5, groups=None):
    """Out-of-fold scores. With groups (country codes), all questions about one country
    stay in the same fold, so the probe is always tested on countries it has not seen."""
    s = np.zeros(len(y))
    if groups is None:
        splits = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y)
    else:
        splits = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, groups)
    for tr, te in splits:
        s[te] = fit_predict(X[tr], y[tr], X[te], C)
    return s


def transfer_scores(Xs, ys, Xt, C, scaler_te=None, groups_s=None, groups_t=None, seed=0, k=5):
    """Train on the source language, score the target language.
    With groups, countries are split into k folds: the probe is trained on source-language
    questions about the other folds' countries only, so no country is seen in both languages."""
    if groups_s is None:
        return fit_predict(Xs, ys, Xt, C, scaler_te)
    countries = np.array(sorted(set(groups_s) | set(groups_t)))
    fold = dict(zip(countries, np.random.default_rng(seed).permutation(len(countries)) % k))
    fs, ft = np.array([fold[g] for g in groups_s]), np.array([fold[g] for g in groups_t])
    s = np.zeros(len(Xt))
    for f in range(k):
        s[ft == f] = fit_predict(Xs[fs != f], ys[fs != f], Xt[ft == f], C, scaler_te)
    return s


def shuffle_within(y, types, seed=123):
    rng = np.random.default_rng(seed)
    out = y.copy()
    for t in sorted(set(types)):
        m = np.where(types == t)[0]
        out[m] = rng.permutation(y[m])
    return out


def type_only_scores(y, types):
    acc = {t: y[types == t].mean() for t in set(types)}
    return np.array([acc[t] for t in types])


# ---------------------------------------------------------------- plots
def plot(results, model, quants, positions, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plots.")
        return
    colors = {"EN-CV": "#1f77b4", "TR-CV": "#ff7f0e", "EN->TR": "#2ca02c",
              "EN->TR (centered)": "#d62728", "Control": "#9467bd"}
    for pos in positions:
        fig, axes = plt.subplots(1, len(quants), figsize=(6 * len(quants), 4.2), sharey=True, squeeze=False)
        for ax, quant in zip(axes[0], quants):
            for k in SETTINGS:
                rs = sorted((r for r in results if r["quant"] == quant and r["pos"] == pos and r["setting"] == k),
                            key=lambda r: int(r["layer"]))
                ax.plot([int(r["layer"]) for r in rs], [float(r["auroc_within_type"]) for r in rs],
                        label=k, color=colors[k])
            for r in results:
                if r["quant"] == quant and r["setting"] == "tr-logprob":
                    ax.axhline(float(r["auroc_within_type"]), ls="--", c="gray", lw=1,
                               label="TR baseline: token log-prob")
            ax.axhline(0.5, c="black", lw=0.5)
            ax.set_title(f"{model} | {quant} | {POS_NAME.get(pos, pos)}", fontsize=10)
            ax.set_xlabel("layer")
            ax.set_ylim(0.3, 1.0)
        axes[0][0].set_ylabel("within-type AUROC")
        axes[0][-1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        png = os.path.join(out_dir, f"{model}_probe_{pos}.png")
        fig.savefig(png, dpi=120)
        plt.close(fig)
        print(f"Plot: {png}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--model", default="Qwen2.5-1.5B-Instruct")
    ap.add_argument("--quants", nargs="+", default=["fp16", "4bit"])
    ap.add_argument("--pos", nargs="+", default=["a", "q"], help="a = last answer token, q = last prompt token")
    ap.add_argument("--C", type=float, default=0.05, help="inverse L2 regularisation strength (smaller = stronger)")
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--n-shuffle", type=int, default=0,
                    help="optional: repeat the control at the summary layer with this many permutations")
    ap.add_argument("--group-by-country", action="store_true",
                    help="keep all questions about one country on the same side of every train/test split")
    ap.add_argument("--from-csv", help="only redraw the plots from an existing results CSV")
    ap.add_argument("--plot-dir", help="where to save plots (default: --run-dir)")
    args = ap.parse_args()
    plot_dir = args.plot_dir or args.run_dir

    if args.from_csv:
        results = list(csv.DictReader(open(args.from_csv, encoding="utf-8")))
        quants = [q for q in args.quants if any(r["quant"] == q for r in results)]
        plot(results, args.model, quants, args.pos, plot_dir)
        return

    results, scores, data = [], {}, {}
    for quant in args.quants:
        d = {lang: np.load(os.path.join(args.run_dir, f"{args.model}_{quant}_{lang}.npz"))
             for lang in ("en", "tr")}
        y = {l: d[l]["y"].astype(int) for l in d}
        ty = {l: np.array([str(i).split("-")[-1] for i in d[l]["ids"]]) for l in d}
        gr = {l: (np.array([str(i).split("-")[0] for i in d[l]["ids"]]) if args.group_by_country else None)
              for l in d}
        data[quant] = (y, ty)
        print(f"\n=== {quant} ===")
        for l in ("en", "tr"):
            print(f"  {l}: accuracy={y[l].mean():.3f}  correct={y[l].sum()}  wrong={len(y[l])-y[l].sum()}  "
                  f"types used for within-type AUROC: {eligible_types(y[l], ty[l]) or 'NONE'}")
            base = {"logprob": np.nan_to_num(d[l]["mean_logprob"], nan=-1e9),
                    "type-only": type_only_scores(y[l], ty[l])}
            for b, s in base.items():
                p, w = auroc(y[l], s), auroc_within(y[l], s, ty[l])
                lo, hi = bootstrap_ci(y[l], s, ty[l])
                results.append({"quant": quant, "pos": "-", "layer": -1, "setting": f"{l}-{b}",
                                "auroc": p, "auroc_within_type": w})
                print(f"  baseline {l} {b:10s}: AUROC={p:.3f}   within-type={w:.3f} [{lo:.2f}-{hi:.2f}]")

        for pos in args.pos:
            X = {l: d[l][f"h_{pos}"].astype(np.float32) for l in d}
            y_ctrl = shuffle_within(y["tr"], ty["tr"])
            for L in range(0, X["en"].shape[1], args.layer_step):
                xe, xt = X["en"][:, L], X["tr"][:, L]
                s = {
                    "EN-CV": (cv_scores(xe, y["en"], args.C, groups=gr["en"]), "en"),
                    "TR-CV": (cv_scores(xt, y["tr"], args.C, groups=gr["tr"]), "tr"),
                    "EN->TR": (transfer_scores(xe, y["en"], xt, args.C,
                                               groups_s=gr["en"], groups_t=gr["tr"]), "tr"),
                    "EN->TR (centered)": (transfer_scores(xe, y["en"], xt, args.C,
                                                          scaler_te=StandardScaler().fit(xt),
                                                          groups_s=gr["en"], groups_t=gr["tr"]), "tr"),
                    "Control": (cv_scores(xt, y_ctrl, args.C, groups=gr["tr"]), "ctrl"),
                }
                line = []
                for k, (sc, l) in s.items():
                    yy, tt = (y_ctrl, ty["tr"]) if l == "ctrl" else (y[l], ty[l])
                    p, w = auroc(yy, sc), auroc_within(yy, sc, tt)
                    scores[(quant, pos, L, k)] = (sc, yy, tt)
                    results.append({"quant": quant, "pos": pos, "layer": L, "setting": k,
                                    "auroc": p, "auroc_within_type": w})
                    line.append(f"{k}={w:.3f}")
                print(f"  pos={pos} layer={L:2d} (within-type)  " + "  ".join(line))

    suffix = "_grouped" if args.group_by_country else ""
    out_csv = os.path.join(args.run_dir, f"{args.model}_probe_results{suffix}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["quant", "pos", "layer", "setting", "auroc", "auroc_within_type"])
        w.writeheader()
        w.writerows(results)
    print(f"\nResults: {out_csv}")

    # ---- summary
    def get(quant, pos, setting, L=None):
        return [r for r in results if r["quant"] == quant and r["pos"] == pos
                and r["setting"] == setting and (L is None or r["layer"] == L)]

    print("\nSUMMARY - WITHIN-TYPE AUROC. Layer chosen on English (EN-CV); [..] = 95% bootstrap interval")
    for quant in args.quants:
        y, ty = data[quant]
        bl = {r["setting"]: r for r in results if r["quant"] == quant and r["layer"] == -1}
        print(f"  {quant}: Turkish baseline (token log-prob, within-type) = {bl['tr-logprob']['auroc_within_type']:.3f}")
        for pos in args.pos:
            en = [r for r in get(quant, pos, "EN-CV") if not np.isnan(r["auroc_within_type"])]
            if not en:
                print(f"  {quant} pos={pos}: not enough wrong English answers for a within-type score")
                continue
            L = max(en, key=lambda r: r["auroc_within_type"])["layer"]
            line = f"  {quant:5s} pos={pos} layer={L:2d} | "
            for k in SETTINGS:
                v = get(quant, pos, k, L)[0]["auroc_within_type"]
                line += f"{k}={v:.3f}"
                if k != "EN-CV":
                    sc, yy, tt = scores[(quant, pos, L, k)]
                    lo, hi = bootstrap_ci(yy, sc, tt)
                    line += f" [{lo:.2f}-{hi:.2f}]"
                line += "  "
            print(line)
            if args.n_shuffle > 0:
                X_tr = np.load(os.path.join(args.run_dir, f"{args.model}_{quant}_tr.npz"))[f"h_{pos}"][:, L]
                X_tr = X_tr.astype(np.float32)
                g_tr = np.array([str(i).split("-")[0] for i in np.load(os.path.join(
                    args.run_dir, f"{args.model}_{quant}_tr.npz"))["ids"]]) if args.group_by_country else None
                null = [auroc_within(ys, cv_scores(X_tr, ys, args.C, groups=g_tr), ty["tr"])
                        for ys in (shuffle_within(y["tr"], ty["tr"], seed=1000 + i) for i in range(args.n_shuffle))]
                tr_cv = get(quant, pos, "TR-CV", L)[0]["auroc_within_type"]
                print(f"      Control over {args.n_shuffle} permutations: mean={np.mean(null):.3f}  "
                      f"max={max(null):.3f}  TR-CV above all of them: {'YES' if tr_cv > max(null) else 'NO'}")
    print("  How to read: Control should be ~0.50. If a probe does not beat the token log-prob baseline,\n"
          "  reading the hidden states adds nothing. Overlapping intervals mean the difference is not reliable.")

    plot(results, args.model + suffix, args.quants, args.pos, plot_dir)


if __name__ == "__main__":
    main()
