# Reading the data

Each row of [seed_counts.csv](seed_counts.csv) is a group of synthetic tasks from one training start. These are aggregate integer counts. [supplement_counts.csv](supplement_counts.csv) has the same schema for follow-up checks. There are no individual query inputs, personal records, checkpoints or serialized models in the data release.

| Field | Meaning |
|---|---|
| study, model, condition | Experimental design, learner and intervention |
| age | Completed source updates for V13–V14, completed history tasks for V15–V15b |
| seed | Training start 131, 257 or 389 |
| worlds | Number of target task rows, including repeats for the selected-history follow-up |
| hits0, hits1, hits2, hits4, hits8, hits16 | Across all queries, correct answers count twice and ties count once |
| coordinates_correct | Sum of relevant inputs recovered, out of four per world, where evaluated |
| sets_exact | Number of worlds where all four were recovered |

At k examples, accuracy in percent is `100 × hits_k / (256 × worlds)`. Each world has 128 queries. Early accuracy averages k = 1, 2, 4 and 8. Recall is `100 × coordinates_correct / (4 × worlds)`. Empty recovery fields indicate an unreported quantity. A zero-age probe has no historical evidence and its arbitrary tie ordering is omitted.

## Conditions

- V13 uses near or far targets. The model column specifies which part of the learner was transferred. Adult retains the previous solver, so it can start away from chance.
- V14 uses true feedback (T), random signs on the same inputs (U), or zeroed features and labels (Zf). I is the initial learner, O is a zero matrix, T_LE takes the direction at step 1,024 with the norm at step 16.
- V15-oracle compares all features, the true mask, and a mismatched mask. V15 uses T, U, and an age-matched history from another world (X). H is a manually specified statistic and linear head. B and C reuse earlier checkpoints. M is a B learner trained across tasks.
- V15b uses native, oracle, wrong, hard and soft input conditions. X denotes a mismatched coordinate set. The d0–d4 masks keep four inputs, including exactly 0–4 relevant ones. Repair targets a prescribed ranking, erase removes a readable component, and null controls match displacement in a direction that preserves the readout.
- V15b-scale holds expected input energy fixed. The keep conditions retain four coordinates with weight √3. The soft conditions use weights √2 and 1/√2. Probe and true identify the source of the ranking.
- V15b-subset uses the 97 naturally exact histories. The three starts have 36, 30 or 31 such histories, with 16 tasks per history. The alt conditions move coefficients to disjoint inputs.

## Summaries

[results.csv](results.csv) reports means in percent, giving all three seeds equal weight. [contrasts.csv](contrasts.csv) gives left minus right in percentage points. Its intervals use the seed-wise differences with two degrees of freedom. The fixed multiplier is 4.302653. Intervals are unadjusted for multiple comparisons. The supplementary conditions use the same weights and do not increase the number of independent training runs.
