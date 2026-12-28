"""Write docs/data.js for the results page (docs/index.html) from results/summary.json and results/raw."""
import glob, json, collections

CONDS = ["base", "sys_reword_1", "sys_reword_2", "order_312", "order_231", "preamble"]
summ = json.load(open("results/summary.json"))
raw = collections.defaultdict(dict)
for p in glob.glob("results/raw/*.jsonl"):
    for line in open(p):
        r = json.loads(line)
        raw[(r["model"], r["task"], r["n"], r["condition"])][r["idx"]] = r
out = {"settings": [], "per_model": summ["per_model"]}
for e in summ["per_setting"]:
    m, t, n = e["model"], e["task"], e["n"]
    items = {}
    for c in CONDS:
        d = raw[(m, t, n, c)]
        items[c] = [[int(d[i]["correct"]), d[i]["pred"]] for i in range(128)]
    out["settings"].append({"model": m.split("-")[1], "task": t, "n": n, "conditions": e["conditions"],
                            "unstable_items": e["unstable_items"], "acc_range": e["acc_range"],
                            "items": items, "labels": [raw[(m, t, n, "base")][i]["label"] for i in range(128)]})
open("docs/data.js", "w").write("window.RESULTS = " + json.dumps(out) + ";\n")
print("settings", len(out["settings"]))
