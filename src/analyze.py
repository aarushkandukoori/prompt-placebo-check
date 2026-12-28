"""Summarize results/raw/*.jsonl: accuracy per condition, answer flips versus the paper's prompt,
paired bootstrap intervals, exact McNemar tests, and the figure.

Usage: python3 src/analyze.py
Writes results/summary.json, results/table.csv, figures/robustness.png.
"""
import collections, csv, glob, json, math, os, random
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDS = ["base", "sys_reword_1", "sys_reword_2", "order_312", "order_231", "preamble"]
VARIANTS = CONDS[1:]
MODELS = ["Qwen2.5-0.5B-Instruct-4bit", "Qwen2.5-1.5B-Instruct-4bit", "Qwen2.5-3B-Instruct-4bit"]
SHORT = {m: m.split("-")[1] for m in MODELS}          # 0.5B, 1.5B, 3B
CHANCE = {"all": 0.5, "edge": 0.5}                      # Table 7 of the paper
TASKNAME = {"all": "All", "edge": "Edge Existence"}
B = 10000


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, min(c - h, p)), min(1.0, max(c + h, p))


def load():
    rows = collections.defaultdict(dict)   # (model, task, n, cond) -> idx -> row
    for p in glob.glob("results/raw/*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            rows[(r["model"], r["task"], r["n"], r["condition"])][r["idx"]] = r
    return rows


def main():
    rows = load()
    rng = np.random.default_rng(0)
    summary, table = [], []
    keys = sorted({(m, t, n) for (m, t, n, c) in rows if not m.endswith("_rerun")})
    for (m, t, n) in keys:
        if not all((m, t, n, c) in rows and len(rows[(m, t, n, c)]) == 128 for c in CONDS):
            continue
        idx = sorted(rows[(m, t, n, "base")])
        corr = {c: np.array([rows[(m, t, n, c)][i]["correct"] for i in idx], dtype=float) for c in CONDS}
        pred = {c: [rows[(m, t, n, c)][i]["pred"] for i in idx] for c in CONDS}
        b = CHANCE[t]
        entry = {"model": m, "task": t, "n": n, "conditions": {}}
        boot = rng.integers(0, len(idx), size=(B, len(idx)))
        for c in CONDS:
            k = int(corr[c].sum()); N = len(idx)
            lo, hi = wilson(k, N)
            e = {"correct": k, "N": N, "acc": k / N, "acc_ci": [lo, hi],
                 "norm_acc": (k / N - b) / (1 - b), "invalid": sum(p is None for p in pred[c]),
                 "share_positive": sum(p in (1, True) for p in pred[c]) / N,
                 "solved_at_90": bool((k / N - b) / (1 - b) >= 0.9)}
            if c != "base":
                flips = sum(pred[c][i] != pred["base"][i] for i in range(N))
                d = corr[c] - corr["base"]
                bd = d[boot].mean(axis=1)
                gain = int(((corr[c] == 1) & (corr["base"] == 0)).sum())
                loss = int(((corr[c] == 0) & (corr["base"] == 1)).sum())
                pm = binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0
                e.update({"flips": flips, "flip_rate": flips / N, "delta_acc": float(d.mean()),
                          "delta_ci": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                          "wrong_to_right": gain, "right_to_wrong": loss, "mcnemar_p": float(pm)})
            entry["conditions"][c] = e
            table.append({"model": SHORT[m], "task": TASKNAME[t], "n": n, "condition": c,
                          "acc": round(k / N, 4), "acc_lo": round(lo, 4), "acc_hi": round(hi, 4),
                          "norm_acc": round(e["norm_acc"], 4), "invalid": e["invalid"],
                          "share_answer_1_or_true": round(e["share_positive"], 4),
                          "flips_vs_base": e.get("flips", ""),
                          "delta_acc": round(e["delta_acc"], 4) if "delta_acc" in e else "",
                          "mcnemar_p": round(e["mcnemar_p"], 4) if "mcnemar_p" in e else ""})
        unstable = sum(len({repr(pred[c][i]) for c in CONDS}) > 1 for i in range(len(idx)))
        accs = [entry["conditions"][c]["acc"] for c in CONDS]
        entry.update({"unstable_items": unstable, "acc_range": max(accs) - min(accs),
                      "mean_flip_rate": float(np.mean([entry["conditions"][c]["flip_rate"] for c in VARIANTS])),
                      "mean_abs_delta": float(np.mean([abs(entry["conditions"][c]["delta_acc"]) for c in VARIANTS])),
                      "n_sig_05": int(sum(entry["conditions"][c]["mcnemar_p"] < 0.05 for c in VARIANTS)),
                      "solved_any": [c for c in CONDS if entry["conditions"][c]["solved_at_90"]]})
        summary.append(entry)

    # per-model roll-up
    roll = {}
    for m in MODELS:
        es = [e for e in summary if e["model"] == m]
        if not es:
            continue
        fl = [e["conditions"][c]["flips"] for e in es for c in VARIANTS]
        da = [abs(e["conditions"][c]["delta_acc"]) for e in es for c in VARIANTS]
        roll[SHORT[m]] = {"contrasts": len(fl), "mean_flip_rate": float(np.mean(fl) / 128),
                          "max_flip_rate": float(np.max(fl) / 128), "mean_abs_delta": float(np.mean(da)),
                          "max_abs_delta": float(np.max(da)),
                          "sig_05": int(sum(e["n_sig_05"] for e in es)),
                          "flips_total": int(np.sum(fl)), "answers_total": len(fl) * 128}

    by_task = {}
    for m in MODELS:
        for t in ("all", "edge"):
            es = [e for e in summary if e["model"] == m and e["task"] == t]
            if not es:
                continue
            fl = [e["conditions"][c]["flips"] for e in es for c in VARIANTS]
            da = [abs(e["conditions"][c]["delta_acc"]) for e in es for c in VARIANTS]
            by_task["%s %s" % (SHORT[m], t)] = {"sizes": [e["n"] for e in es], "contrasts": len(fl),
                "flips_total": int(np.sum(fl)), "answers_total": len(fl) * 128,
                "mean_abs_delta": float(np.mean(da)), "max_abs_delta": float(np.max(da)),
                "sig_05": int(sum(e["n_sig_05"] for e in es)),
                "grade_flip_sizes": [e["n"] for e in es if 0 < len(e["solved_any"]) < len(CONDS)]}

    # determinism check: rerun of base condition
    rerun = {}
    for (m, t, n, c), d in rows.items():
        if m.endswith("_rerun"):
            base = rows.get((m.replace("_rerun", ""), t, n, "base"), {})
            same = sum(d[i]["pred"] == base[i]["pred"] for i in d if i in base)
            rerun["%s %s n=%d" % (m, t, n)] = {"items": len(d), "identical": same}

    os.makedirs("results", exist_ok=True)
    json.dump({"per_setting": summary, "per_model": roll, "per_model_task": by_task, "rerun_check": rerun}, open("results/summary.json", "w"), indent=1)
    with open("results/table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    plot(summary, roll)
    print(json.dumps(roll, indent=1)); print(json.dumps(by_task, indent=1)); print(json.dumps(rerun, indent=1))


def plot(summary, roll):
    # Okabe-Ito palette (colorblind safe)
    col = {"base": "#000000", "sys_reword_1": "#E69F00", "sys_reword_2": "#56B4E9", "order_312": "#009E73",
           "order_231": "#CC79A7", "preamble": "#D55E00"}
    lab = {"base": "paper prompt", "sys_reword_1": "system reworded 1", "sys_reword_2": "system reworded 2",
           "order_312": "examples 3,1,2", "order_231": "examples 2,3,1", "preamble": "placebo preamble"}
    settings = [("all", 16), ("all", 64), ("all", 128), ("edge", 16), ("edge", 64)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    axes = axes.ravel()
    for ax, (t, n) in zip(axes[:5], settings):
        for j, m in enumerate(MODELS):
            e = next((e for e in summary if e["model"] == m and e["task"] == t and e["n"] == n), None)
            if e is None:
                continue
            for k, c in enumerate(CONDS):
                x = j + (k - 2.5) * 0.12
                ce = e["conditions"][c]
                ax.errorbar(x, ce["acc"], yerr=[[ce["acc"] - ce["acc_ci"][0]], [ce["acc_ci"][1] - ce["acc"]]],
                            fmt="o", ms=4, color=col[c], lw=1, label=lab[c] if (j == 0) else None)
        ax.axhline(0.5, color="gray", ls=":", lw=1)
        ax.axhline(0.95, color="gray", ls="--", lw=1)
        ax.set_xticks(range(3)); ax.set_xticklabels([SHORT[m] for m in MODELS])
        ax.set_ylim(0.3, 1.02); ax.set_title("%s, n = %d" % (TASKNAME[t], n), fontsize=10)
        ax.set_xlabel("Qwen2.5 Instruct size")
    axes[0].set_ylabel("Accuracy (95% Wilson interval)")
    axes[3].set_ylabel("Accuracy (95% Wilson interval)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.025))
    ax = axes[5]
    xs = np.arange(len(roll)); names = list(roll)
    ax.bar(xs - 0.2, [roll[k]["mean_flip_rate"] * 100 for k in names], 0.4, color="#0072B2", label="answers flipped")
    ax.bar(xs + 0.2, [roll[k]["mean_abs_delta"] * 100 for k in names], 0.4, color="#E69F00", label="|accuracy change|")
    ax.set_xticks(xs); ax.set_xticklabels(names); ax.set_xlabel("Qwen2.5 Instruct size")
    ax.set_ylabel("Percent of 128 items, mean over variants")
    ax.set_title("Flips versus accuracy change", fontsize=10); ax.legend(fontsize=7, frameon=False)
    fig.text(0.5, 0.005, "Dotted line - chance (0.5). Dashed line - 0.95 accuracy, which is the paper's 90% normalized-accuracy bar.", fontsize=7, ha="center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/robustness.png", dpi=200)


if __name__ == "__main__":
    main()
