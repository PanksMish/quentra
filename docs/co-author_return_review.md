# Review of Shravani's returned files — 25 Nov 2026 (supersedes the first review)

All deliverables received. Verdict per task below.

---

## 1. Real QoS (WS-DREAM) — **verified, usable as it stands**

`real_env.txt` fingerprint:

```
rtMatrix.txt  11,366,758 bytes    tpMatrix.txt  12,415,436 bytes
wslist.txt       905,556 bytes    userlist.txt      30,888 bytes
python 3.11.9 on Windows  numpy 2.2.6  pandas 2.3.3  scipy 1.16.2  dimod 0.12.23
instances 180  non-equivalent mutants 2015  clean runs 180  equivalent filtered 85
```

11,366,758 / (339 × 5825) = 5.76 bytes per entry, which is what the published matrix looks like, and the
documented size of `rtMatrix.txt` is 11 MB. The four files are the genuine dataset, run on an independent
machine with a different OS and library stack from ours.

**Headline for the paper, Unseen B (N = 431 non-equivalent mutants, real QoS):**

| method | detection % [95% CI] | false alarm % |
|---|---|---|
| **QUENTRA-E** (no reference, no solver) | **90.5 [88.1, 92.9]** | 0.0 |
| QUENTRA reference-free | 90.5 [88.1, 92.9] | 0.0 |
| REFBF+ | 84.7 [82.1, 87.2] | 0.0 |
| OOV / REFBF | 13.2 [9.2, 17.5] | 0.0 |
| RANDT | 0.9 [0.2, 1.9] | 0.0 |
| DIFFQ / MORPHQ | 0.0 | 0.0 |

The intervals do not overlap (88.1 > 87.2), so the advantage over REFBF+ holds at the 5% level on real data.
The margin is smaller than on synthetic instances (90.2 vs 82.2 there); say so.

---

## 2. Second encoder — **not held out, and she disclosed it**

Line 3 of her `design_notes.md`:

> NOTE: written by an LLM session that had read the QUENTRA README (not core.py). This is NOT a fully held-out encoder.

That disclosure is correct and it is disqualifying for the generalisation claim. Our project `README.md` contains:

- line 88 — the spec relation in full: node coefficients against `-(alpha*r + beta*score_fn(I))`, edges against `-(gamma*c)`
- line 28 — every EMR relation and what each one checks
- lines 81–82 — the entire first third-party failure: which relations false-alarm, that the cause is the
  min-max scoring assumption, and the composition of the scoring-agnostic subset

So the encoder and its faults were written with knowledge of the exact check they had to satisfy.
**`QUENTRA_SPEC` at 0% false alarms and 100% detection cannot be reported as held-out validation.**

What survives, and is still worth reporting:

- **`scoring_spec.py` is genuinely independent of `encoder.py`.** It re-expresses the rank-percentile rule by
  pairwise comparison (`(col[None,:] < col[:,None]).sum(axis=1)`) where the encoder uses `argsort` +
  `searchsorted`. It imports nothing from the encoder. The declaration is therefore not tautological in the
  narrow sense I was worried about.
- **The scoring rule is rank-percentile, not min-max** — a real alternative, with her own penalty bound
  (`1.25 × max(|w_a| + gamma·Σ|c_ab|) + 0.1`) and her own derivation.
- **`QUENTRA_E` false-alarms on 100% of clean instances again.** Knowing the oracle does not cause this; it
  follows from the encoder using a non-min-max scoring rule. Two independent scoring designs now trigger it, so
  the scoring-dependence limitation is established, and this is the strongest version of that finding you have.

**Required:** a third encoder from someone with no access to the README, the package, or the oracle code. Her
encoder stays in the paper as a second data point for the limitation, labelled as LLM-written with partial
knowledge of the technique.

---

## 3. Annotation — **high quality; the κ has a specific, fixable cause**

κ = 0.490 on `is_fault` (168 rows, 88.1% raw agreement); κ = 0.897 on category over the 12 rows both coded Y.

The sheet itself is good work: all 168 notes filled, each citing a file, function or message phrase, and 27 rows
flagged `?` as the codebook asks.

**The disagreements are not noise and not carelessness.** 17 of the 20 are rows she flagged `?`, and they
cluster on one question the codebook never settled: *does a fix to a general-purpose BQM library's arithmetic or
evaluation path count as an encoding fault?* Her Y rows include `add_bqm` mis-indexing, `from_qubo` passing Q as
linear biases, `VartypeView` bias arithmetic, `energies` using the wrong index, offsets dropped in
`ExactSolver`. Coder 1 called these library plumbing; she called them wrong coefficients.

Note that coder 1's 13 labels were made **before** the current codebook existed — before the rule that an
evaluation-side fix still counts as Y, and before the calibration table. The two coders were not working from
the same instrument, which is a methodological problem in its own right and partly explains the κ.

**What to do:** settle the rule explicitly, then have coder 1 re-code all 168 rows under the final codebook and
recompute. Report the pre-resolution κ, state the rule that resolved the ambiguity, and report the resolved
fault count. If it lands well above 13, RQ1's fault set needs revising — a more interesting result than the κ.

---

## 4. Status of the paper's claims

| claim | status |
|---|---|
| Beats baselines on unseen faults, real QoS data | **supported** — 90.5 vs 84.7, non-overlapping CIs, independent machine, verified dataset |
| Circuit/solver-level baselines cannot see coefficient faults | **supported** — DIFFQ and MORPHQ 0% everywhere, now on real data too |
| Scoring-specification mechanism generalises to unseen encoders | **not supported** — the one test was not held out |
| QUENTRA-E is scoring-dependent without a declared spec | **supported, strengthened** — 100% false alarms on two independent scoring designs |
| Mined faults match the operator taxonomy (RQ1) | **contested** — κ = 0.49, and the two coders used different codebooks |
