# Credit monitoring experiments

The UCI credit experiments are synthetic stress tests, not estimates of production reliability. They reuse rows from a 2,250-row simulation pool; a shifted feature keeps its historical label. Results from different runs below have different rules or calibration sizes and must not be pooled.

## Why the alert rule changed

An initial 30-repeat, 1,560-batch study used independent per-feature thresholds and a fixed >0.05 metric-drop definition. Across its stable batches, **52/120 (43.3%)** produced at least one alert. Its any-alert precision and recall against that *old operational degradation definition* were 48.1% and 75.2%. An AGE shift at batch size 500 alerted in 100% of runs with mean F1 0.555, while a repayment shift alerted in 100% with mean F1 0.383. A synthetic label-only shift changed outcomes but not features, illustrating that input monitoring cannot observe a target change directly. These old degradation labels are **not comparable** to the current bootstrap screen.

A paired 500-batch, 500-row comparison held the fitted model and source-row seeds fixed. The old any-alert rule fired on **150/500 stable batches**; BH correction plus two-consecutive-batch persistence produced **1/500 actionable alerts**. Under a strong +2 repayment-status shift, the counts were **500/500** versus **499/500**, with the first new-rule actionable alert at batch 2. Warnings were not removed: 62/500 stable batches still had at least one warning. The 1/500 estimate and its illustrative independent-binomial interval are not defensible live operating rates because rows repeat. Reproduce this paired comparison with `python -m sentinelml.cli benchmark-alerts --batches 500 --size 500`.

## Corrected 5,000-draw sweep

The follow-up used 5,000 null draws, 500-row batches, q=0.10, and clean alert state at the start of each episode. On 500 stable batches, BH flagged **79/500 (15.8%)** before persistence and produced **3/500 actionable alerts** afterward. Bonferroni was 76/500 and 3/500; BY was 31/500 and 0/500. The experimental single-batch override produced no extra stable alerts in this sample. Persistence did most of the alert reduction; BH and Bonferroni were nearly indistinguishable. The stable batches still reuse rows.

Each shifted setting has 100 episodes. A random fraction of rows receives a shared +1 increment in three repayment-status features, clipped at 9. Counts are episodes with at least one actionable alert *during* a clean-start event.

| Expected increment | Duration | BH | Bonferroni | BY | BH + strong override |
|---:|---:|---:|---:|---:|---:|
| +0.05 | 2 | 0/100 | 0/100 | 0/100 | 0/100 |
| +0.05 | 3 | 2/100 | 1/100 | 0/100 | 2/100 |
| +0.10 | 2 | 7/100 | 4/100 | 2/100 | 7/100 |
| +0.10 | 3 | 15/100 | 10/100 | 5/100 | 15/100 |
| +0.25 | 2 | 98/100 | 98/100 | 97/100 | 98/100 |
| +0.25 | 3 | 100/100 | 100/100 | 99/100 | 100/100 |
| +0.50 | 2 | 100/100 | 100/100 | 100/100 | 100/100 |
| +0.50 | 3 | 100/100 | 100/100 | 100/100 | 100/100 |
| +1.00 | 2 | 100/100 | 100/100 | 100/100 | 100/100 |
| +1.00 | 3 | 100/100 | 100/100 | 100/100 | 100/100 |

For persistence-only methods, a **one-batch event is N/A by design** from clean state. The override caught 0/100 at +0.05 and +0.10, 2/100 at +0.25, 90/100 at +0.50, and 100/100 at +1.00. This is a heuristic, disabled in the live credit monitor. The 5,000-draw p-value floor (~0.00020) also makes the BY comparison fairer than the original 500-draw analysis. Reproduce with `python -m sentinelml.cli benchmark-shift-sweep --episodes 100 --stable-batches 500 --size 500 --null-draws 5000`.

These are exploratory, repeatedly sampled tests. Even low actionable counts do not make a noisy warning stream usable; 15%–16% first-pass flags are a real concern. An input shift with historical labels may create unrealistic feature/label combinations. The ACS validation provides later-year labels but has its own codebook and survey limitations.
