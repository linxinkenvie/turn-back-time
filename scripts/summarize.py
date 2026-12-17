"""Rebuild the public study tables with Python's standard library."""
from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
SEEDS = (131, 257, 389)
K = (0, 1, 2, 4, 8, 16)
METRICS = ("early", *(f"k{k}" for k in K), "recall", "exact")
T_CRITICAL = 4.302653  # 95%, two-sided, df=2


def interval(d):
    if len(d) != len(SEEDS):
        raise ValueError("A paired interval needs all three starts")
    center = mean(d)
    half = T_CRITICAL * stdev(d) / math.sqrt(len(d))
    return center, center - half, center + half


def read(paths):
    groups = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["study"], r["model"], r["condition"], int(r["age"]))
                n, seed = int(r["worlds"]), int(r["seed"])
                run = groups.setdefault(key, {})
                if n <= 0 or seed not in SEEDS or seed in run:
                    raise ValueError(f"Invalid or duplicate seed {seed} for {key}")
                hits = [int(r[f"hits{k}"]) for k in K]
                if any(h < 0 or h > n * 256 for h in hits):
                    raise ValueError(f"Invalid count for {key}")
                if key[:2] != ("V13", "adult") and hits[0] != 128*n:
                    raise ValueError(f"Nonzero initial solver for {key}")
                scores = {f"k{k}": 100*h/(n*256) for k, h in zip(K, hits)}
                scores["early"] = 100*sum(hits[1:5])/(n*256*4)
                if r["coordinates_correct"]:
                    found, exact = int(r["coordinates_correct"]), int(r["sets_exact"])
                    if not (0 <= exact <= n and 4*exact <= found <= 3*n+exact):
                        raise ValueError(f"Inconsistent coordinate totals for {key}")
                    scores.update(recall=100*found/(4*n), exact=100*exact/n)
                run[seed] = scores
    for key, run in groups.items():
        if set(run) != set(SEEDS):
            raise ValueError(f"Missing paired measurements for {key}")
    return groups


def compare(groups, left, right, metric="early"):
    return interval([groups[left][s][metric] - groups[right][s][metric] for s in SEEDS])


def comparisons():
    for other in ("cut", "fixed", "memory", "adult", "mismatch"):
        yield ("V13", "transplant", "far", 16), ("V13", other, "far", 16)
    for a in "ABCDE":
        yield ("V14", a, "T", 1024), ("V14", a, "T", 16)
        yield ("V14", a, "T_LE", 1024), ("V14", a, "T", 1024)
    for a, b in ("CD", "EC", "CB"):
        yield ("V14", a, "T", 1024), ("V14", b, "T", 1024)
    for a in "BCH":
        for b in ("full", "wrong"):
            yield ("V15-oracle", a, "true", 0), ("V15-oracle", a, b, 0)
    for a in "BCMH":
        for c, t in (("U", 64), ("X", 64), ("T", 0)):
            yield ("V15", a, "T", 64), ("V15", a, c, t)
    for a in "BCM":
        pairs = ("hard-native oracle-hard hard-hardX oracle-native oracle-wrong "
                 "soft-native soft-softX soft-hard repair-native repair-null_repair "
                 "repair-repairX repairX-null_repairX native-erase null_erase-erase "
                 "native-null_erase null_repair-native").split()
        pairs += [f"d{n}-native" for n in range(5)]
        pairs += [f"d{n}-d{n-1}" for n in range(1,5)]
        for pair in pairs:
            left, right = pair.split("-")
            yield ("V15b", a, left, 64), ("V15b", a, right, 64)
    for tag in ("probe", "true"):
        yield ("V15b-scale","M","soft_"+tag,64), ("V15b-scale","M","keep_"+tag,64)
    for left, right in (("native","initial"), ("filter","native"), ("null_erase","erase")):
        yield ("V15b-subset","M",left,64), ("V15b-subset","M",right,64)


def render(groups):
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(["study","model","condition","age",*[m+"_pct" for m in METRICS]])
    for key, run in sorted(groups.items()):
        out.writerow([*key, *(f"{mean(run[s][m] for s in SEEDS):.6f}"
                       if m in run[SEEDS[0]] else "" for m in METRICS)])
    pairs = io.StringIO()
    tab = csv.writer(pairs, lineterminator="\n")
    tab.writerow(["study","left_model","left_condition","left_age",
                  "right_model","right_condition","right_age","metric","delta_pp","lo95_pp","hi95_pp"])
    for left, right in comparisons():
        for metric in ("early","k16","recall","exact"):
            if any(metric not in groups[k][SEEDS[0]] for k in (left,right)):
                continue
            result = compare(groups,left,right,metric)
            tab.writerow([*left,*right[1:],metric,*(f"{n:.6f}" for n in result)])
    return {"results.csv":stream.getvalue(),"contrasts.csv":pairs.getvalue()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the two rebuilt tables in a new directory")
    args=parser.parse_args()
    data=read([RESULTS/"seed_counts.csv", RESULTS/"supplement_counts.csv"])
    if len(data)!=307:
        raise ValueError("Expected 307 sets of three seed totals")
    tables=render(data)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
    for name, text in tables.items():
        if args.out:
            with (args.out/name).open("x",encoding="utf-8",newline="") as f:
                f.write(text)
        elif text!=(RESULTS/name).read_text(encoding="utf-8"):
            raise SystemExit("Mismatch in "+name)
    print("Rebuilt",len(data),"conditions and",len(tables["contrasts.csv"].splitlines())-1,
          "paired estimates.")
    for label in ("hard","soft","oracle","repair"):
        d,lo,hi=compare(data, ("V15b","M",label,64), ("V15b","M","native",64))
        print(f"V15b, M, {label:>6} minus native   {d:+.4f} pp   [{lo:+.4f}, {hi:+.4f}]")


if __name__=="__main__":
    main()
