# Task: implement a QUBO encoder for QoS-aware service composition, your own way, then break it

You are implementing an encoder that another team will test with automated techniques. Work from this
specification only. **Do not look for other code, papers, or testers for this problem, and do not try to
reproduce any standard or textbook formula you may know for it.** If your encoder resembles ours, the
experiment it feeds measures nothing.

## The problem

`instances.py` generates an instance `I` (class `Inst`):

| field | meaning |
|---|---|
| `I.sizes`, `I.blocks()` | blocks (tasks) of candidate services; block-contiguous variable indexing |
| `I.v` | raw QoS matrix, n × Q |
| `I.types` | per attribute: `cost` (smaller is better), `benefit` (larger is better), `mult` (multiplicative quantity such as availability, aggregated multiplicatively along a path) |
| `I.r` | relevance per candidate |
| `I.c` | compatibility, symmetric, non-zero only between candidates of tasks linked by a dependency edge in `I.D` |
| `I.alpha`, `I.beta`, `I.gamma` | weights on relevance, QoS and compatibility |
| `I.omega` | attribute weights, sum to 1 |

Select exactly one candidate per block to maximise

```
U(x) = alpha * sum_a r_a x_a  +  beta * sum_a score_a x_a  +  gamma * sum_{pairs} c_ab x_a x_b
```

where `score_a` combines the QoS attributes of candidate `a` with weights `omega` into a higher-is-better
utility on a `[0,1]`-like scale, inverting cost attributes.

## Your freedom — please use it

1. **Scoring.** You choose how attributes are normalised and combined: min-max, rank-based, z-score with a
   squashing function, max-scaling, ideal and anti-ideal reference points, weighted arithmetic or geometric
   combination, your own handling of the `mult` type. Any sensible monotone design is valid. **Do not use plain
   min-max** — that is what the other encoder in this study already uses.
2. **Penalty.** You choose the one-hot penalty weight rule. Any rule you can argue makes every global minimiser
   of `E` feasible is fine; derive your own bound rather than copying one.
3. **Construction.** Direct dictionary assembly, a polynomial or expression class, building in Ising spins and
   converting — your choice.

## Deliverables

### A. `encoder.py`

```python
def encode(I) -> model.Model        # your QUBO
def utility(I, X) -> np.ndarray     # your intended U for the rows of a one-hot matrix X
```

Run `python3 validate_encoder.py` until it prints **ALL OK**. That checks your QUBO is a valid encoding of your
own utility — the global minimiser over all binary vectors is one-hot feasible and agrees with the argmax of
`utility`.

### B. `scoring_spec.py` — **new, and the point of this exercise**

```python
def score(I) -> np.ndarray          # shape (n,), the per-candidate score your encoder uses
```

This is a **declaration of your scoring rule**, nothing else: no penalty weight, no solver, no total utility,
no compatibility. It must return exactly the `score_a` values your `encode` puts into the linear coefficients.

Run `python3 validate_spec.py` until it prints **SPEC OK**; that checks your declaration against your own
`utility`. Our oracle reads the declaration and checks your encoder against it, so `scoring_spec.score` and
`encoder.encode` must agree — if they disagree, we will report it as a genuine fault in your encoder, which is the correct
outcome but probably not what you intended. Write `score` independently from the body of `encode` if you can
(same rule, separately expressed) rather than importing a shared helper; that way the declaration is a real
statement about the encoder rather than a tautology.

### C. `encoder_faults.py`

15 faulty variants of **your** encoder:

```python
def fault_01(I) -> model.Model: ...
FAULTS = [dict(id="F01", fn=fault_01, kind="single", description="..."), ...]
```

Requirements: realistic bugs spread across scoring, penalty, indexing, symmetry, constants, conversion and
numerics; about 5 of them subtle (a wrong constant, an off-by-one in one block, a factor of 2 in one term);
at least 3 compound (two faults at once); `kind` is `"single"` or `"compound"`; none equivalent to your clean
encoder on all instances. Each must still return a well-formed `Model`.

### D. `design_notes.md`

Your scoring rule and penalty rule in about five lines each, your derivation of the penalty bound in one or two
lines, and one line per fault saying what it breaks.

## Rules

- `numpy` only. Do not edit `instances.py`, `model.py` or `validate_encoder.py`.
- No files other than the four deliverables.
- `validate_encoder.py` must print **ALL OK** and `validate_spec.py` must print **SPEC OK** before you submit.
- Do not optimise your encoder against any tester. You will not see the test results before you submit.

## Why you are being asked

We have an oracle that detects faults in a QUBO encoding without a reference implementation, given a declared
scoring rule. It has been validated on one independently written encoder — but the declaration mechanism was
designed *after* seeing that encoder, so that result cannot carry the claim. Yours is the held-out encoder: it
is written against a specification you have not been shown the oracle for, so whatever happens is a real test.
A result where your encoder raises false alarms is a useful finding for us and we would rather have it than not.
