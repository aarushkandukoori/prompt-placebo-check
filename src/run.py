"""Run one model on the task items under every prompt condition (greedy decoding).

Usage: python3 src/run.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --tasks all edge --sizes 16 64
Writes one JSONL line per (task, n, condition, item) to results/raw/<model>.jsonl.
Greedy decoding means the same prompt always gives the same answer, so any change in an
answer between conditions comes from the prompt change alone.
"""
import argparse, json, os, re, sys, time
import mlx.core as mx
from mlx_lm import load, generate

sys.path.insert(0, os.path.dirname(__file__))
import tasks as T

ANS = re.compile(r'"answer"\s*:\s*("?)(true|false|0|1)\1', re.I)


def parse(task, text):
    m = ANS.search(text)
    if not m:
        return None
    v = m.group(2).lower()
    if task == "all":
        return {"0": 0, "1": 1}.get(v)
    return {"true": True, "false": False}.get(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["all", "edge"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[16, 64])
    ap.add_argument("--conditions", nargs="+", default=T.CONDITIONS)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    mx.set_cache_limit(256 * 1024 * 1024)
    model, tok = load(args.model)
    os.makedirs(args.out, exist_ok=True)
    short = args.model.split("/")[-1] + args.tag
    path = os.path.join(args.out, short + ".jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r["task"], r["n"], r["condition"], r["idx"]))
    t0 = time.time()
    with open(path, "a") as f:
        for task in args.tasks:
            ex = T.make_examples(task)
            for n in args.sizes:
                items = T.make_items(task, n, args.count)
                for cond in args.conditions:
                    for i, it in enumerate(items):
                        if (task, n, cond, i) in done:
                            continue
                        msgs = T.build_messages(task, it, ex, cond)
                        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                        out = generate(model, tok, prompt=prompt, max_tokens=16, verbose=False)
                        pred = parse(task, out)
                        f.write(json.dumps({"model": short, "task": task, "n": n, "condition": cond, "idx": i,
                                            "label": it["label"], "pred": pred, "correct": pred == it["label"],
                                            "raw": out}) + "\n")
                    f.flush()
                    print("%s %s n=%d %s done (%.0fs)" % (short, task, n, cond, time.time() - t0), flush=True)
    print("peak_memory_gb %.2f" % (mx.get_peak_memory() / 1e9), flush=True)


if __name__ == "__main__":
    main()
