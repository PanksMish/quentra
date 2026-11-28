# Codebook (final) — coding commits for encoding faults

Same instrument both coders now use. The only change from the version Shravani used is **Rule R**, below, which
settles the question that produced 17 of your 20 disagreements. Everything else is unchanged.

**Unit:** one commit. Open the `url`, read the message **and the diff**, fill three columns.

---

## Step 1 — `is_fault` (Y / N)

Code **Y** if the commit **fixes a defect** in either

- how an optimisation problem is **encoded into QUBO/Ising/QAOA coefficients**, or
- **converting between those forms** (QUBO ↔ Ising, spin ↔ binary).

Code **N** otherwise: typos, docs, version bumps, performance, serialisation, solver internals, API changes,
refactoring, tests only, new features, plotting, and any commit where the coefficients were already correct.

The question is always: **was a coefficient, variable mapping, constraint or conversion wrong before this
commit?** Touching encoding code is not enough — renaming a variable that holds a correct coefficient is **N**.

### Rule R — library-level and evaluation-path fixes (the settled question)

**Count it as Y** if, before the fix, the code produced a **wrong coefficient, wrong variable mapping, or wrong
conversion for some valid input** — regardless of where that code sits:

- a user-facing encoder, **or**
- a model-construction helper (`add_bqm`, `from_qubo`, a view class, a vartype converter), **or**
- the evaluation path that reads a solution back or computes a sample's energy.

**Rationale, for the paper:** the mining corpus *is* five quantum libraries. A wrong coefficient in `from_qubo`
produces a wrong Hamiltonian for every user of that library, which is exactly the fault class the technique
targets. Restricting the taxonomy to application-level encoders would contradict the premise that these faults
occur in quantum software.

**Still N under Rule R:** robustness guards, empty-container handling, error messages, type changes, API
deprecations, and performance work inside encoding code — nothing was numerically wrong before.

Write `R` at the start of the `note` for any row where Rule R decided it. That lets us report how many
labels the rule accounts for.

### Other boundaries (unchanged)

- **New feature that also corrects old behaviour:** N unless the message or diff shows the old behaviour was a defect.
- **A constraint simply missing from a new model:** N — nothing was wrong before, the model was incomplete.
  Y only if an existing model was meant to enforce it.
- **Cannot open the commit:** leave the row blank, write `unreachable` in `note`.

### Calibration examples

| commit | code | why |
|---|---|---|
| "fix sign of the SK model coupling", `J = w` → `J = -w` | Y, F3 | wrong sign on a coupling |
| "use 2*offset in to_ising conversion" | Y, F7 | wrong conversion |
| `lam = max(w)` → `lam = sum(abs(w)) + 1` | Y, F1 | insufficient penalty |
| `from_qubo` passed Q as linear biases | Y, F5 (R) | wrong mapping in a construction helper |
| `energies` used the wrong index | Y, F5 (R) | wrong mapping on the evaluation path |
| "vectorise bqm construction", same coefficients | N | coefficients unchanged |
| "fix KeyError when bqm is empty" | N | robustness, not the model |
| "normalise objective before adding penalty" | Y, F4 | missing normalisation |
| "update docstring for quadratic term" | N | documentation |

---

## Step 2 — `category` (only when Y; exactly one)

| code | meaning |
|---|---|
| **F1** | penalty magnitude or weight wrong |
| **F2** | constraint wrong — wrong RHS/constant/bound, missing or mis-applied |
| **F3** | sign or direction wrong — flipped sign, min/max confused |
| **F4** | normalisation or scaling wrong |
| **F5** | variable mapping or ordering wrong — index, slack order, label mapping |
| **F6** | constant offset wrong or omitted |
| **F7** | conversion between forms wrong — QUBO ↔ Ising, factor of 2, diagonal, symmetrisation |
| **F0** | an encoding fault fitting none of the above — describe in `note` |

Categorise **what was wrong**, not the code that changed. On a tie, take what the commit message emphasises;
still tied, the lower-numbered one, flagged `?`.

## Step 3 — `note`

One line of evidence: a file, a function, or the deciding phrase from the message. Prefix `R` if Rule R decided
it. Prefix `?` if unsure — those are the rows to revisit.

---

## How to work

Code all 168 rows, including the obvious negatives — κ corrects for chance agreement, so skipping easy rows
distorts it. Do it in one or two sittings so your criteria stay stable. Do not look at Shravani's sheet or your
old labels until you are finished; both are in `coauthor_returns/annotation/` and `mining/labelled_faults.csv`,
so leave those closed.

When done:

```
python3 recode/kappa.py recode/coder1_recode.csv coauthor_returns/annotation/blind_sheet.csv
```

Report the κ that comes out of this pass — both coders now under the same codebook. Keep the old κ = 0.490 as
the pre-codebook figure and say what changed.
