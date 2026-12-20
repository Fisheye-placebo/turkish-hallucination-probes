"""
analyze.py - Phase 0: checks that go beyond "the probe beats log-prob".

Runs on the saved runs (runs/*.npz + runs/*.jsonl); no GPU needed. For each precision it picks the
layer with the best English within-type AUROC (as probe.py does) and reports, on Turkish:

  1. combined   Does the hidden state add information on top of the model's own confidence?
                Probe score + mean token log-prob in one model, compared with each alone.
                The gain over log-prob gets a paired bootstrap interval.
  2. length     A score that only looks at answer length (a possible shortcut).
  3. auprc      Area under the precision-recall curve for finding WRONG answers.
  4. coverage   Accuracy of the answers that are kept when the riskiest 10/20/30/50% are dropped.
  5. curve      How many Turkish labels are needed: probe trained on n Turkish examples,
                with and without the English data added.
  6. C          Sensitivity to the regularisation strength.
  7. ece        Calibration of the English-trained probe on Turkish (side result).

All AUROC/AUPRC values are within-type (computed inside each question type, then averaged), as in probe.py.

Usage:
  python analyze.py --run-dir runs --model Qwen2.5-3B-Instruct --group-by-country
  python analyze.py --run-dir runs --model Qwen2.5-1.5B-Instruct --group-by-country
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

MIN_CLASS = 15


# ---------------------------------------------------------------- metrics (as in probe.py)
def eligible_types(y, types):
    return [t for t in sorted(set(types)) if min(y[types == t].sum(), (1 - y[types == t]).sum()) >= MIN_CLASS]


def within(metric, y, s, types, el=None):
    el = el if el is not None else eligible_types(y, types)
    vals = [metric(y[types == t], s[types == t]) for t in el]
    return float(np.mean(vals)) if vals else float("nan")


def auroc_w(y, s, types, el=None):
    return within(roc_auc_score, y, s, types, el)


def auprc_wrong_w(y, s, types, el=None):
    """AUPRC for finding wrong answers: positive class = wrong (y == 0), score = -s."""
    return within(lambda yy, ss: average_precision_score(1 - yy, -ss), y, s, types, el)


def paired_bootstrap(y, types, scores, n=1000, seed=0):
    """Resamples inside each type; returns {name: (lo, hi)} and the paired difference intervals."""
    rng = np.random.default_rng(seed)
    el = eligible_types(y, types)
    idx = {t: np.where(types == t)[0] for t in el}
    draws = {k: [] for k in scores}
    for _ in range(n):
        per = {k: [] for k in scores}
        for t in el:
            i = rng.choice(idx[t], len(idx[t]))
            if len(set(y[i])) < 2:
                continue
            for k, s in scores.items():
                per[k].append(roc_auc_score(y[i], s[i]))
        for k in scores:
            draws[k].append(np.mean(per[k]))
    return {k: np.array(v) for k, v in draws.items()}


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ---------------------------------------------------------------- probes
def fit(X, y, C):
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), y)


def predict(model, X, scaler=None):
    sc, clf = model
    return clf.predict_proba((scaler or sc).transform(X))[:, 1]


def splits(y, groups, seed=0, k=5):
    if groups is None:
        return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups)


def oof(X, y, C, groups):
    s = np.zeros(len(y))
    for tr, te in splits(y, groups):
        s[te] = predict(fit(X[tr], y[tr], C), X[te])
    return s


def combined_oof(s_probe, logprob, y, groups):
    """Second level: logistic regression on [logit(probe score), log-prob], out of fold."""
    eps = 1e-6
    F = np.column_stack([np.log((s_probe + eps) / (1 - s_probe + eps)), logprob])
    s = np.zeros(len(y))
    for tr, te in splits(y, groups, seed=1):
        s[te] = predict(fit(F[tr], y[tr], 1.0), F[te])
    return s


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


# ---------------------------------------------------------------- data
def load(run_dir, model, quant, lang, pos):
    d = np.load(os.path.join(run_dir, f"{model}_{quant}_{lang}.npz"))
    ids = [str(i) for i in d["ids"]]
    recs = {}
    jl = os.path.join(run_dir, f"{model}_{quant}_{lang}.jsonl")
    if os.path.exists(jl):
        for line in open(jl, encoding="utf-8"):
            r = json.loads(line)
            recs[r["id"]] = r
    return {
        "X": d[f"h_{pos}"].astype(np.float32),
        "y": d["y"].astype(int),
        "lp": np.nan_to_num(d["mean_logprob"], nan=-1e9),
        "types": np.array([i.split("-")[-1] for i in ids]),
        "country": np.array([i.split("-")[0] for i in ids]),
        "length": np.array([len(recs[i]["answer"]) if i in recs else np.nan for i in ids], dtype=float),
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--model", default="Qwen2.5-3B-Instruct")
    ap.add_argument("--quants", nargs="+", default=["fp16", "4bit"])
    ap.add_argument("--pos", default="a")
    ap.add_argument("--C", type=float, default=0.05)
    ap.add_argument("--group-by-country", action="store_true")
    ap.add_argument("--curve-n", nargs="+", type=int, default=[25, 50, 100, 200, 400])
    ap.add_argument("--curve-reps", type=int, default=10)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.model + ("_grouped" if args.group_by_country else "")
    rows, curves = [], {}

    def add(quant, analysis, setting, value, lo=float("nan"), hi=float("nan")):
        rows.append({"quant": quant, "analysis": analysis, "setting": setting,
                     "value": round(float(value), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)})

    for quant in args.quants:
        en = load(args.run_dir, args.model, quant, "en", args.pos)
        tr = load(args.run_dir, args.model, quant, "tr", args.pos)
        g_en = en["country"] if args.group_by_country else None
        g_tr = tr["country"] if args.group_by_country else None
        y, ty = tr["y"], tr["types"]
        el = eligible_types(y, ty)

        # layer: best English within-type AUROC (chosen on English only)
        en_scores = []
        for L in range(en["X"].shape[1]):
            en_scores.append(auroc_w(en["y"], oof(en["X"][:, L], en["y"], args.C, g_en), en["types"]))
        L = int(np.nanargmax(en_scores))
        Xt, Xe = tr["X"][:, L], en["X"][:, L]
        print(f"\n=== {args.model} {quant}  pos={args.pos}  layer={L} (chosen on English) ===")
        print(f"  Turkish: {len(y)} answers, accuracy {y.mean():.3f}, types used: {el}")

        # 1. combined
        s_h = oof(Xt, y, args.C, g_tr)
        s_c = combined_oof(s_h, tr["lp"], y, g_tr)
        boot = paired_bootstrap(y, ty, {"logprob": tr["lp"], "hidden": s_h, "combined": s_c})
        print("  1. Combined (within-type AUROC, Turkish)")
        for k, s in (("logprob", tr["lp"]), ("hidden", s_h), ("combined", s_c)):
            v = auroc_w(y, s, ty, el)
            lo, hi = ci(boot[k])
            add(quant, "combined", k, v, lo, hi)
            print(f"     {k:9s} {v:.3f} [{lo:.2f}-{hi:.2f}]")
        for a, b in (("combined", "logprob"), ("hidden", "logprob"), ("combined", "hidden")):
            dlt = boot[a] - boot[b]
            lo, hi = ci(dlt)
            add(quant, "gain", f"{a}-{b}", dlt.mean(), lo, hi)
            print(f"     gain {a} - {b}: {dlt.mean():+.3f} [{lo:+.2f} to {hi:+.2f}]"
                  f"{'   (interval above 0)' if lo > 0 else ''}")

        # 2. length
        if not np.isnan(tr["length"]).any():
            v = auroc_w(y, -tr["length"], ty, el)
            add(quant, "length", "shorter=correct", v)
            print(f"  2. Answer length only: {v:.3f} (0.5 = no signal)")

        # 3. AUPRC for wrong answers
        base = float(np.mean([1 - y[ty == t].mean() for t in el]))
        print(f"  3. AUPRC for wrong answers (within-type; chance = share of wrong answers = {base:.3f})")
        add(quant, "auprc", "chance", base)
        for k, s in (("logprob", tr["lp"]), ("hidden", s_h), ("combined", s_c)):
            v = auprc_wrong_w(y, s, ty, el)
            add(quant, "auprc", k, v)
            print(f"     {k:9s} {v:.3f}")

        # 4. risk-coverage
        print(f"  4. Accuracy of the kept answers when the riskiest share is dropped (all {len(y)} Turkish answers)")
        print("     dropped    " + "  ".join(f"{k:>9s}" for k in ("logprob", "hidden", "combined")))
        for drop in (0.0, 0.1, 0.2, 0.3, 0.5):
            vals = []
            for k, s in (("logprob", tr["lp"]), ("hidden", s_h), ("combined", s_c)):
                keep = np.argsort(-s)[: int(round(len(y) * (1 - drop)))]
                acc = y[keep].mean()
                vals.append(acc)
                add(quant, "coverage", f"{k}@drop{int(drop*100)}", acc)
            print(f"     {int(drop*100):3d}%       " + "  ".join(f"{v:9.3f}" for v in vals))

        # 5. learning curve: how many Turkish labels are needed
        print(f"  5. Turkish labels needed ({args.curve_reps} random draws each; test = remaining Turkish answers)")
        print("     n TR    TR only        TR + all English   log-prob (same test)")
        rng = np.random.default_rng(0)
        curve = []
        for n in args.curve_n:
            if n >= len(y) - 50:
                continue
            a_tr, a_mix, a_lp = [], [], []
            for _ in range(args.curve_reps):
                pos_i, neg_i = np.where(y == 1)[0], np.where(y == 0)[0]
                k1 = max(2, int(round(n * len(pos_i) / len(y))))
                pick = np.concatenate([rng.choice(pos_i, k1, replace=False), rng.choice(neg_i, n - k1, replace=False)])
                test = np.setdiff1d(np.arange(len(y)), pick)
                en_keep = np.ones(len(en["y"]), bool)
                if args.group_by_country:  # never test on a country seen in training, in either language
                    seen = set(tr["country"][pick])
                    test = test[~np.isin(tr["country"][test], list(seen))]
                    en_keep = ~np.isin(en["country"], list(set(tr["country"][test])))
                if len(set(y[test])) < 2 or not eligible_types(y[test], ty[test]):
                    continue
                s1 = predict(fit(Xt[pick], y[pick], args.C), Xt[test])
                Xm = np.vstack([Xe[en_keep], Xt[pick]])
                ym = np.concatenate([en["y"][en_keep], y[pick]])
                s2 = predict(fit(Xm, ym, args.C), Xt[test])
                a_tr.append(auroc_w(y[test], s1, ty[test]))
                a_mix.append(auroc_w(y[test], s2, ty[test]))
                a_lp.append(auroc_w(y[test], tr["lp"][test], ty[test]))
            if not a_tr:
                print(f"     {n:4d}    skipped: too few Turkish test answers left after removing the training countries")
                continue
            curve.append((n, np.mean(a_tr), np.std(a_tr), np.mean(a_mix), np.std(a_mix), np.mean(a_lp)))
            add(quant, "curve", f"TR-only@{n}", np.mean(a_tr), np.mean(a_tr) - np.std(a_tr), np.mean(a_tr) + np.std(a_tr))
            add(quant, "curve", f"TR+EN@{n}", np.mean(a_mix), np.mean(a_mix) - np.std(a_mix), np.mean(a_mix) + np.std(a_mix))
            add(quant, "curve", f"logprob@{n}", np.mean(a_lp))
            print(f"     {n:4d}    {np.mean(a_tr):.3f} ±{np.std(a_tr):.3f}   {np.mean(a_mix):.3f} ±{np.std(a_mix):.3f}"
                  f"      {np.mean(a_lp):.3f}")
        curves[quant] = curve

        # 6. C sensitivity
        print("  6. Regularisation strength C (within-type AUROC, Turkish)")
        for C in (0.005, 0.05, 0.5):
            v_cv = auroc_w(y, oof(Xt, y, C, g_tr), ty, el)
            v_x = auroc_w(y, predict(fit(Xe, en["y"], C), Xt), ty, el)
            add(quant, "C", f"TR-CV@{C}", v_cv)
            add(quant, "C", f"EN->TR@{C}", v_x)
            print(f"     C={C:<6}  TR-CV={v_cv:.3f}  EN->TR={v_x:.3f}")

        # 7. calibration of the English-trained probe on Turkish
        p = predict(fit(Xe, en["y"], args.C), Xt)
        e1 = ece(y, p)
        add(quant, "ece", "EN->TR", e1)
        add(quant, "ece", "TR-CV", ece(y, s_h))
        print(f"  7. Calibration on Turkish: English-trained probe ECE={e1:.3f} "
              f"(mean predicted P(correct)={p.mean():.2f}, actual accuracy={y.mean():.2f}); "
              f"Turkish-trained ECE={ece(y, s_h):.3f}")

    out_csv = os.path.join(args.out_dir, f"{tag}_analysis.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["quant", "analysis", "setting", "value", "lo", "hi"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nResults: {out_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
        fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 4), sharey=True, squeeze=False)
        for ax, (quant, c) in zip(axes[0], curves.items()):
            if not c:
                continue
            n = [r[0] for r in c]
            ax.errorbar(n, [r[1] for r in c], yerr=[r[2] for r in c], marker="o", capsize=3, label="Turkish labels only")
            ax.errorbar(n, [r[3] for r in c], yerr=[r[4] for r in c], marker="o", capsize=3, label="Turkish + all English")
            ax.plot(n, [r[5] for r in c], ls="--", c="gray", label="token log-prob (same test set)")
            ax.set_xscale("log")
            ax.set_xticks(n)
            ax.set_xticklabels([str(v) for v in n])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{args.model} | {quant}", fontsize=10)
            ax.set_xlabel("number of labelled Turkish answers")
        axes[0][0].set_ylabel("within-type AUROC on held-out Turkish")
        axes[0][-1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        png = os.path.join(args.out_dir, f"{tag}_learning_curve.png")
        fig.savefig(png, dpi=120)
        print(f"Plot: {png}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
