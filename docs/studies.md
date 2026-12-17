# Study designs

All reported tasks are synthetic. Each input is a 12-vector with independent standard normal entries. Four entries of a task vector are independently drawn standard normal coefficients and the others are zero. The sign of the dot product sets the binary label. The learner gets labeled examples in sequence and answers queries without updating on them.

Lucy RT splits the input into three tokens. A two-block Transformer with four attention heads and width 136 encodes each example separately. A learned update uses its features, the current task vector W, the label, and a clipped prediction. A matrix called φ changes how the update is formed. This separation lets us reset W without resetting φ.

## V13

We trained three versions using a paired source and target with the same four active coordinates and independent coefficients. At evaluation we also included targets with independently redrawn coordinates. Each seed has 512 target tasks of each kind.

The transferred learner received the source matrix and reset W. The cut condition reset both. The adult condition kept both. A mismatched control used the matrix from a different source. Two other networks used a fixed learner or a memory of equal state size.

On independent targets the transferred learner scored 63.195% and the reset condition scored 62.594%. The separately trained fixed rule scored 63.366%. The transfer branch failed the original criterion of gaining at least one percentage point on average and a positive lower confidence bound against all four primary controls. The large cost of continuing with the old W may reflect training specifically for a reset.

## V14

The writer's training window covered 16 source updates. We ran it for 1,024 updates without resetting W or φ. At each recorded step we transferred the arithmetic mean of the effective learner matrices from 512 sources to 1,024 independent target tasks per seed. Target W was reset and the learner matrix stayed fixed.

| Arm | Update rule | Trainable parameters |
|---|---|---:|
| A | Original V13 learned writer | 506,172 |
| B | Delta update with fixed key, value, and rate projections during evaluation | 464,216 |
| C | Single-head self-referential update of the readout, key, query, and gates | 464,252 |
| D | Same initial parameters as C, with only the readout matrix writable online | 464,252 |
| E | C with an extra distillation term during training | 464,252 |

The E objective matches early target predictions at 2, 4, and 8 examples to the detached prediction at 16 examples using mean Bernoulli KL divergence. All arms use the same original supervision. Equal step counts do not imply equal floating-point work.

At step 1,024 the C minus D contrast was +0.012 points with a 95% interval of −0.021 to +0.045. For A, retaining the late direction and restoring the step-16 matrix norm recovered 10.56 points. Stable accuracy alone gives little evidence of an improved learning rule. The public protocol covers free evolution and the late-direction norm check. Additional historical projection diagnostics are outside this release.

## V15

We assigned a set of four relevant coordinates, Z, to each history. It stayed fixed while task coefficients changed. All cyclic shifts of a given support set stayed in one partition. The 495 possibilities divided into 339 training combinations, 36 unused development combinations, and 120 test combinations. Each test combination generated four histories per seed.

**Oracle test.** Supply Z by retaining its four inputs in both labeled and query examples. Compare to the full input and an equal-sized mask from a different history. B gained 9.736 points over full input. C gained 9.679.

**Autonomous use.** During each history W resets at each task boundary while the learner state persists. A new target in that history uses the frozen individual learner matrix. Models B and C use older training distributions and may have seen test supports. M is an independently trained version of B that uses only the training partition. It trains through six historical tasks and evaluates on a seventh. At 64 tasks M scored 62.908% against 62.998% with no history.

**Readout.** A ridge probe maps the frozen matrix to 12 coordinate scores. Each age has a separate probe fitted on 678 training histories. The highest four scores give a support estimate. At 64 tasks, M's recall was 62.38% and the entire set was right in 97 of 1,440 histories. An explicit statistic H used the mean of squared within-task input–label correlations and found the entire set in all 1,440 cases. H was specified by the experimenter.

## V15b

We froze the existing weights, 64-task states, and probes. We generated fresh targets after constructing the masks and edited matrices. Every comparison uses paired target inputs, labels, and queries.

- **Hard selection** keeps the four highest-ranked coordinates. The oracle uses the true four. The dose experiment keeps four and varies how many are relevant.
- **Soft weighting** weights the four highest-ranked inputs twice as strongly as the other eight. The squared weights sum to 12. In M this gained 2.038 points over full input and 2.795 over mismatched weighting. This uses the external supervised readout.
- **State edits** use the rank-11 centered probe map. Repair reorders the score multiset by the smallest Euclidean change to the flattened matrix. Erasure removes the readable component relative to the training mean. Controls move in the probe null space with matching displacement length and angle. M's repaired ranking was correct on every row, yet accuracy changed by −0.0008 points. The intervention moved the matrix by only about 0.20% of its original norm on average.

### Supplementary checks

For the 97 histories where the unedited M probe found all four inputs, a separate paired test used 16 new tasks per history. Externally filtering to those four inputs raised early accuracy from 63.13% to 72.97%. This subset is selected by the old probe's success. Its results do not generalize to arbitrary histories.

A post hoc analysis matched the expected squared input norm across filters. Soft weighting beat hard filtering by 1.44 points with the probe's estimate. Hard filtering led by 3.28 points with the true support. This interaction reuses the same test questions. It is exploratory.

## Interpretation

The later studies use an equivalence margin of ±0.2 percentage points. An entire paired interval must lie within the margin to support practical equivalence. Confidence intervals are unadjusted for multiple comparisons. Three training seeds limit precision. Differences between probes, externally filtered inputs, and a learner's native decisions matter for interpreting what the model learned.

## Technical background

The design builds on three published or preprint methods. Our experiments use a different synthetic task and a separate task-weight path.

- The B writer uses a delta update in the spirit of [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html).
- The C, D, and E writers adapt the self-referential matrix from [A Modern Self-Referential Weight Matrix That Learns to Modify Itself](https://proceedings.mlr.press/v162/irie22b.html).
- The early-to-late prediction comparison in E draws on [Accelerating Neural Self-Improvement via Bootstrapping](https://arxiv.org/abs/2305.01547).
