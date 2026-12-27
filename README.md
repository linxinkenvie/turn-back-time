# Turn Back Time

**Xinyu Li** · Independent researcher · [Email](mailto:linxinkenvie@gmail.com) · [Project page](https://linxinkenvie.github.io/research.html) · [GitHub](https://github.com/linxinkenvie)

Can a model teach an earlier version of itself to learn faster? Turn Back Time studies this question with **Lucy RT**, a small Transformer whose task weights and learning state can be reset separately.

This repository covers four studies on synthetic classification tasks. It includes the model code, CPU protocols, seed-level measurements, and scripts that rebuild the reported estimates. These are working research results. The experiments have yet to demonstrate recursive self-improvement.

## Research transparency and safe release

Our [six public commitments](docs/policy/en.md) apply across Turn Back Time from 27 December 2026. We invite scrutiny of our evidence, independent verification, safety audits, release decisions, disclosures of interests and correction history.

[العربية](docs/policy/ar.md) · [中文](docs/policy/zh.md) · [English](docs/policy/en.md) · [Français](docs/policy/fr.md) · [Русский](docs/policy/ru.md) · [Español](docs/policy/es.md)

[Report a replication result, raise a concern or suggest a correction](https://github.com/linxinkenvie/turn-back-time/issues/new). Please cite the study, commit or principle and describe what you observed. For sensitive concerns, [email the project lead privately](mailto:linxinkenvie@gmail.com) before sharing details.

## Start with the data

From the repository root, run the following commands with Python 3.10 or newer. Rebuilding the tables uses only the Python standard library.

```sh
python3 scripts/summarize.py
python3 -m unittest discover -s tests
```

The first command checks 307 groups of measurements and 260 paired estimates against the saved tables. Without PyTorch the model tests are skipped. To write a fresh copy of both tables, add `--out runs/rebuilt` to the first command and use a new destination each time.

| Study | Question | Main observation |
|---|---|---|
| [V13](docs/studies.md#v13) | Does retaining a learner matrix help on an independent task? | Transfer gained 0.601 percentage points over resetting the matrix. A separately trained fixed rule performed slightly better on average. |
| [V14](docs/studies.md#v14) | What happens after 1,024 updates? | The original writer lost 11.40 points relative to step 16. The four alternatives lost less than 0.15 points each on average. |
| [V15](docs/studies.md#v15) | Can a model find a pattern that persists across tasks? | A supervised probe recovered 62.38% of the relevant coordinates from model M after 64 tasks. The learner showed no corresponding improvement on new tasks. |
| [V15b](docs/studies.md#v15b) | Can the information a probe reads be put to use? | External reweighting improved early accuracy by 2.04 points. Correcting the probe ranking alone changed accuracy by less than 0.001 points. |

![V15b early accuracy for different numbers of relevant coordinates](docs/input-selection.svg)

In this plot the filter keeps four inputs. A random ordering determines which irrelevant input is replaced at each step. The dashed line gives the performance of the same trained model with all 12 inputs.

## What the numbers mean

Each task has 16 labeled examples and 128 query examples. Early accuracy is the mean query accuracy after 1, 2, 4, and 8 labeled examples. The 16-example result is recorded separately. The independent training seeds are 131, 257, and 389. Paired intervals have only two degrees of freedom.

A linear probe is an external measurement. Its training uses the identities of relevant coordinates from separate histories. A model can carry information that the probe reads without using it in its own decisions.

## Repository guide

- [Study designs and limits](docs/studies.md) explains the task generator, interventions, and controls.
- [Reproduction guide](docs/reproduction.md) separates result verification from the more expensive CPU training workflow.
- [Data dictionary](results/README.md) describes all fields, identifiers, and measurement units.
- [Seed counts](results/seed_counts.csv), [supplement counts](results/supplement_counts.csv), [summary](results/results.csv), and [paired intervals](results/contrasts.csv) can be inspected directly.
- [Implementation](lucy_rt/) and [tests](tests/) contain the model, training, and evaluation logic.

## Scope and credit

This is a curated release of the V13–V15b experiments. Earlier exploratory work motivated these tests. The notebooks, intermediate checkpoints, raw execution logs, individual query data, and exploratory side studies are outside this release. The optional training program regenerates the primary protocols. The two supplemental analyses are supplied as seed-level counts.

Xinyu Li designed and directed this project with AI assistance for implementation, testing, analysis, and editing. For related methods and attribution see [technical background](docs/studies.md#technical-background). Citation metadata is in [CITATION.cff](CITATION.cff). No open-source license has been selected for this release.
