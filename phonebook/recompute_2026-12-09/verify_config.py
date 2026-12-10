"""Check, from each run's own protocol.json, the training settings the page will state.

E4: 96 runs, E6: 12 runs, E7: 18 runs.  Everything is read from the raw run folders (protocol.json written by the trainer wrapper)."""
import glob, json, os, re
from collections import Counter

EXP = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "phonebook", "experiments")
problems = []
OUT = {}


def check(c, m):
    if not c:
        problems.append(m)
        print("PROBLEM:", m)


def runs_of(path):
    j = json.load(open(path, encoding="utf-8"))
    return j, j["runs"]


def eff(j, r, key, default=None):
    """Per-run value if the run overrides it, else the optimizer-level (or default) value."""
    if key in r:
        return r[key]
    if key in ("weight_decay",):
        return j["optimizer"].get("weight_decay", default)
    return default


groups = {"E4": [], "E6": [], "E7W": [], "E7S": []}
n_interrupted = 0
for p in glob.glob(os.path.join(EXP, "week_2026-10-31", "e4_capacity_d*", "protocol.json")):
    if "__interrupted" in p:
        n_interrupted += 1      # aborted earlier attempts; their protocol lists planned runs that never all finished
        continue
    groups["E4"].append(p)
print("interrupted E4 folders skipped:", n_interrupted)
for p in glob.glob(os.path.join(EXP, "week_2026-10-31", "e6_extend_d*", "protocol.json")):
    groups["E6"].append(p)
for p in glob.glob(os.path.join(EXP, "week_2026-11-13", "e7_w_d*", "protocol.json")):
    groups["E7W"].append(p)
for p in glob.glob(os.path.join(EXP, "week_2026-11-13", "e7_s_d*", "protocol.json")):
    groups["E7S"].append(p)
print({k: len(v) for k, v in groups.items()})

summary = {}
for g, paths in groups.items():
    cnt = Counter()
    nruns = 0
    for p in sorted(paths):
        j, rs = runs_of(p)
        check(j["optimizer"]["name"] == "AdamW", f"{p}: optimizer {j['optimizer']['name']}")
        check(j["optimizer"].get("grad_clip") == 1.0, f"{p}: grad_clip")
        for r in rs:
            nruns += 1
            wd = eff(j, r, "weight_decay")
            sched = r.get("lr_schedule")
            key = (g, r["lr"], r["epochs"], r["batch_size"], r["model"]["n_layers"], r["model"]["n_heads"], wd, sched)
            cnt[key] += 1
            d = r["model"]["embedding_dim"]
            m = re.search(r"_d(\d+)_", p)
            check(m and int(m.group(1)) == d, f"{p}: embedding_dim {d} vs folder")
    summary[g] = dict(runs=nruns, configs={str(k[1:]): v for k, v in cnt.items()})
    print(g, "runs:", nruns)
    for k, v in cnt.items():
        print("    lr, epochs, batch, layers, heads, weight_decay, schedule =", k[1:], "->", v, "runs")

# the expected settings, stated once
exp = {"E4": (0.001, 1000, 64, 2, 2, 0.1, None), "E6": (0.001, 4000, 64, 2, 2, 0.1, None),
       "E7W": (0.001, 4000, 64, 2, 2, 0.0, None), "E7S": (0.001, 4000, 64, 2, 2, 0.1, "step:2000:0.1")}
for g, e in exp.items():
    got = {k[1:] for k in [tuple([g] + list(eval(c))) for c in summary[g]["configs"]]}
    check(got == {e}, f"{g}: settings {got} != expected {e}")
check(summary["E4"]["runs"] == 96 and summary["E6"]["runs"] == 12 and summary["E7W"]["runs"] == 9 and summary["E7S"]["runs"] == 9, f"run counts {[(g, summary[g]['runs']) for g in summary]}")

# updates per epoch of the 640-entry runs, and book file names
upe = Counter()
for p in glob.glob(os.path.join(EXP, "week_2026-1*", "e[67]*_d64_seed*", "protocol.json")):
    j, rs = runs_of(p)
    for r in rs:
        upe[r.get("updates_per_epoch")] += 1
print("updates_per_epoch of width-64 E6/E7 runs:", dict(upe))
check(set(upe) == {10}, "updates per epoch at 640 entries")
OUT["summary"] = summary
OUT["problems"] = problems
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_config.json"), "w", encoding="utf-8"), indent=1)
print("PROBLEMS:", problems if problems else "none")
