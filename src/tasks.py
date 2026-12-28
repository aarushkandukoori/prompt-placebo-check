"""Task generators and prompts for two task settings of
"Putting Transformer Theories to the Test" (Altabaa, Schnabel, Tomlinson, arXiv:2610.32104).

The paper's own code was not found online, so this reimplements the All and Edge Existence
tasks from the paper text (Appendix A.2.1, A.2.7, B.4 and B.6). The task wording and the
system message below follow the prompts printed in Appendix B.6 and B.4. The solved examples
and test items are drawn fresh here with fixed seeds, so they are not the paper's items.
"""
import random

PAPER_SYSTEM = ("You solve precisely specified formal tasks over symbol sequences. "
                "Follow the task definition exactly and return only the requested structured answer.")

# Placebo variants: same meaning, different words. Written for this check.
SYSTEM_VARIANTS = {
    "sys_reword_1": ("Your job is to solve exactly defined formal problems on sequences of symbols. "
                     "Stick to the task definition precisely and reply with nothing but the structured answer asked for."),
    "sys_reword_2": ("You are a careful solver of formal tasks over symbol strings. "
                     "Apply the task definition exactly as written, and output only the structured answer that is requested."),
}
PREAMBLE = "Here is the next problem in this set."
ORDERS = {"base": (0, 1, 2), "order_312": (2, 0, 1), "order_231": (1, 2, 0)}
CONDITIONS = ["base", "sys_reword_1", "sys_reword_2", "order_312", "order_231", "preamble"]

ALL_INSTR = ("You are given a string of bits. Each bit is 0 or 1, and the bits are separated by spaces.\n"
             "Compute the AND of every bit: the answer is 1 if every bit in the string is 1, and 0\n"
             "otherwise.\n\n"
             "Respond with a JSON object holding a single field \"answer\", and nothing else.")

EDGE_INSTR = ("You are given a finite directed graph and an edge query. Edges are written \"u -> v\", meaning\n"
              "that there is a directed edge from u to v. Set the Boolean \"answer\" to true if the queried\n"
              "edge is one of the listed edges, and false otherwise. Direction matters: \"u -> v\" being\n"
              "listed does not mean \"v -> u\" is listed.\n\n"
              "Respond with a JSON object holding the Boolean field \"answer\".")


# ---------- All ----------
def sample_all(n, rng):
    p = 2 ** (-1.0 / n)          # makes P(all ones) = 1/2 (Appendix A.2.1)
    bits = [1 if rng.random() < p else 0 for _ in range(n)]
    return {"bits": bits, "label": int(all(bits))}


def fmt_all_input(item):
    return "Bits: " + " ".join(str(b) for b in item["bits"])


def fmt_all_answer(label):
    return '{"answer": %d}' % label


# ---------- Edge Existence ----------
def sample_graph(n, rng):
    """Simple directed graph with n nodes and n edges; node names drawn from a pool of 256
    (Appendix A.2.7). Returns names and edge list, or None if no negative query exists."""
    names = ["v%d" % i for i in rng.sample(range(256), n)]
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    edges = rng.sample(pairs, n)
    return names, edges


def sample_edge_pair(n, rng):
    """One graph -> one positive and one negative query (Appendix A.2.7)."""
    while True:
        names, edges = sample_graph(n, rng)
        eset = set(edges)
        negs = [(a, b) for a in range(n) for b in range(n) if a != b and (a, b) not in eset]
        if edges and negs:
            break
    lines = ["%s -> %s" % (names[a], names[b]) for a, b in edges]
    pos = rng.choice(edges)
    neg = rng.choice(negs)
    out = []
    for (s, t), lab in ((pos, True), (neg, False)):
        out.append({"edges": lines, "source": names[s], "target": names[t], "label": lab})
    return out


def fmt_edge_input(item):
    return ("Directed edges:\n" + "\n".join(item["edges"]) + "\n\nQuery:\nSource: %s\nTarget: %s"
            % (item["source"], item["target"]))


def fmt_edge_answer(label):
    return '{"answer": %s}' % ("true" if label else "false")


TASKS = {
    "all": dict(instr=ALL_INSTR, fmt_in=fmt_all_input, fmt_ans=fmt_all_answer),
    "edge": dict(instr=EDGE_INSTR, fmt_in=fmt_edge_input, fmt_ans=fmt_edge_answer),
}


def make_items(task, n, count=128, seed=0):
    rng = random.Random("%s-%d-%d" % (task, n, seed))
    if task == "all":
        return [sample_all(n, rng) for _ in range(count)]
    items = []
    while len(items) < count:
        items.extend(sample_edge_pair(n, rng))
    return items[:count]


def make_examples(task, seed=12):
    """Three solved examples of size 12, fixed for every test size; both labels present."""
    rng = random.Random("examples-%s-%d" % (task, seed))
    while True:
        if task == "all":
            ex = [sample_all(12, rng) for _ in range(3)]
        else:
            # three different graphs; labels False, True, False
            ex = [sample_edge_pair(12, rng)[1], sample_edge_pair(12, rng)[0], sample_edge_pair(12, rng)[1]]
        labs = [e["label"] for e in ex]
        if task == "edge" or (labs.count(labs[0]) < 3):
            return ex


def build_messages(task, item, examples, condition):
    t = TASKS[task]
    order = ORDERS.get(condition, ORDERS["base"])
    parts = []
    if condition == "preamble":
        parts.append(PREAMBLE)
    parts.append(t["instr"])
    for k, idx in enumerate(order):
        ex = examples[idx]
        parts.append("Example %d:\n%s\nAnswer: %s" % (k + 1, t["fmt_in"](ex), t["fmt_ans"](ex["label"])))
    parts.append("Now solve this instance.\n" + t["fmt_in"](item))
    system = SYSTEM_VARIANTS.get(condition, PAPER_SYSTEM)
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]
