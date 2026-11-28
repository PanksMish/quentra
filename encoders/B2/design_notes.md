# Design notes

## What was available while writing

**This was not a clean isolated session.** Writer: Claude Sonnet 5.5 in Claude Code (VS Code extension).

- In context: `TASK.md`, `instances.py`, `model.py`, `validate_encoder.py`, `validate_spec.py`,
  `PROMPT_to_paste.txt`, **and `PROTOCOL.md`**. All were read before any code was written. The session was opened
  on the parent folder, not on a folder holding only the five task files.
- What `PROTOCOL.md` revealed beyond the task: that this is an experiment needing a writer independent of a
  testing technique; the name QUENTRA; that its README states the exact relation the encoder is checked against;
  that `quentra/core.py` is the oracle; that earlier-round results show which checks fire; that an earlier
  encoder session was contaminated by reading the README. It does not state the relation or the technique. None
  of those other files were opened. I did not deliberately design toward any of this, but cannot show it had no
  influence, in particular on the faults.
- The first message was the user's own request to run the folder and save a zip in Documents, not the contents of
  `PROMPT_to_paste.txt` pasted unchanged. That file was read from disk.
- `instances.py` contains a reference utility (`ref_weights`, `ref_U`) using min-max scoring. I read it. It takes
  the logarithm of multiplicative attributes and normalises over the whole instance; my rule does both too, so it
  may have informed those two choices. The `validate_spec.py` docstring also says per-block normalisation is a
  usual cause of failure.
- Also visible: a listing of the Documents folder, showing names such as `sessionB_outputs.zip` and
  `round2_outputs.zip`. They were not opened. The harness supplied general tool instructions and the user's email
  address; no memory of earlier chats was loaded. No web search or external formulation was consulted. General
  background knowledge from model training cannot be excluded.

## Scoring rule

1. `t` = raw value, or its logarithm for `mult` attributes (compared on a ratio scale).
2. `M` = median of `t` over the instance; `S` = mean of `|t - M|`.
3. `z = (t - M) / S`, negated for `cost`.
4. `s = (1 + z / (1 + |z|)) / 2`, in (0, 1); a constant column gives 0.5.
5. `score_a` = sum over attributes of `omega_q * s_aq`.

## Penalty rule

1. Energy is `-U(x) + lam * sum_i (n_i - 1)^2`, with `n_i` the number selected in block `i`.
2. `w_a = alpha r_a + beta score_a`.
3. `C_a` = sum over other blocks `j` of `max_{b in j} |c_ab|`.
4. `B = max_a (|w_a| + 2 |gamma| C_a)`.
5. `lam = 1.05 B + 0.01`.

**Derivation.** Take `a` from the fullest block (`T >= 2` selected, so no block has more than `T`): removing it
saves `lam (2T - 3) >= lam T / 2` and loses at most `|w_a| + |gamma| T C_a <= (T/2)(|w_a| + 2 |gamma| C_a)`.
With no block over-full, filling an empty block saves `lam` and loses at most `|w_a| + |gamma| C_a`; so
`lam > B` makes every infeasible vector improvable, and on feasible ones `E = -U`.

## Faults

| id | kind | what it breaks |
|---|---|---|
| F01 | single | median instead of mean absolute deviation changes every score's scale (subtle) |
| F02 | single | `mult` attributes are scored without the logarithm (subtle) |
| F03 | single | scores are normalised per block, so they are not comparable on one instance-wide scale |
| F04 | single | penalty bound ignores compatibility |
| F05 | single | within-block penalty coupling is `lam` instead of `2 lam` (subtle) |
| F06 | single | linear penalty term has the wrong sign |
| F07 | single | final block's last candidate is unpenalised against its block mates (subtle) |
| F08 | single | variables assigned to the wrong blocks (interleaved layout) |
| F09 | single | compatibility couplings are half strength (subtle) |
| F10 | single | conversion halves every quadratic coefficient |
| F11 | single | coefficients rounded to one decimal |
| F12 | single | `beta` and `gamma` exchanged |
| F13 | compound | later cost attributes not inverted; relevance dropped |
| F14 | compound | `omega` ignored; non-consecutive dependency edges dropped |
| F15 | compound | penalty from the average candidate; compatibility sign flipped |

**Non-equivalence check.** Over 360 instances (S1 to S3, six shapes, 20 seeds), each fault's `h` or `J` differed
from the clean encoder on all 360, except F02 and F13 on 240 (some subjects lack the feature they affect). This
compares coefficients only; it does not say whether the optimum changes. No fault was altered after the check.
