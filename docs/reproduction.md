# Reproduction guide

## Check the figures and paired differences

Run commands from the repository root. The standard library is enough to recompute the numerical summaries.

```sh
python3 scripts/summarize.py
python3 -m unittest discover -s tests -v
```

The script reads both count files and compares rebuilt tables to the checked-in CSVs. The first 888 seed records cover the primary studies. An additional 33 records cover two V15b checks. The test suite checks count ranges, table consistency and reported contrasts. Model tests run when PyTorch is available.

## Regenerate primary studies on a CPU

Use a fresh virtual environment with Python 3.10 or newer and a compatible CPU build of PyTorch plus NumPy. The original measurements used Linux, Python 3.14, PyTorch 2.15.0+cpu, and NumPy 2.5.5. CPU libraries and thread counts can affect floating-point results, especially in long trajectories.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy
python -m unittest discover -s tests -v
python -m lucy_rt.run --out runs/full
```

The last command performs full training and evaluation. It runs sequentially and can take hours. Use `--seed 131` and a separate output directory to reproduce just one start. The command requires an unused output path. It does not fetch models, datasets or API credentials. Leave Python assertions enabled.

| Stage | What runs | Numerical settings |
|---|---|---|
| V13 | Train and evaluate the original learner, a fixed learner, and a memory model | 2,200 updates per model, batch 16, 2 CPU threads |
| V14 | Train B–E and replay A–E on the free trajectories | 2,200 updates per new model, batch 16, 1 training thread, 2 evaluation threads |
| V15 | Run oracle comparisons, train M, generate histories and probes, then evaluate | 1,800 updates, batch 12, six history tasks and a seventh target per episode |
| V15b | Construct masks, probe edits, and null controls before generating the fresh targets | Frozen checkpoints and existing item-specific histories |

Training uses AdamW, peak learning rate 0.001, 30 warm-up steps, cosine decay with a 0.1 floor, weight decay 0.0001, and gradient clipping at norm 1. Each training task has 16 labeled examples and eight queries. Evaluation uses 128 queries. The only model checkpoints read by the runner are generated in its own output directory.

The final `runs/full/seed_counts.csv` has the same schema as [the archived primary counts](../results/seed_counts.csv). Compare those files to inspect changes. The public runner reconstructs the main outcomes. It omits auxiliary geometry logs, independent audit implementations and full trajectories of individual examples. The selected-history and equal-scale checks are supplied as archived counts for reanalysis.

## Randomness and splits

All streams use a dedicated CPU generator. The three starts s are 131, 257 and 389.

| Draw | Seed |
|---|---|
| Initialization, episodic training, V13 evaluation | 10000+s, 20000+s, 90000+s |
| V14 source, random labels, target | 710000+s, 720000+s, 810000+s |
| Partition of support sets by complete cyclic orbit | 1500000 |
| V15 targets, test histories, random labels | 1510000+s, 1520000+s, 1530000+s |
| V15 training histories for the audit probe, training M | 1540000+s, 1560000+s |
| V15b new targets and dose ordering | 2510000+s, 2520000+s |

The random-null seed schedule is in [intervene.py](../lucy_rt/intervene.py). Preserve the full source tensor shape when replaying V14. Drawing fewer steps changes which random examples belong to subsequent rows.

## Scope of validation

The frozen evaluation path was checked against the existing seed 131 records for V13, the selected V14 trajectories of A and B, the V15 oracle test, and V15b input and state interventions. The study tables include all three archived training seeds. The packaged training pipeline has not been rerun from scratch for this release. Tests deliberately avoid costly training.
