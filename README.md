# QUENTRA

Replication package for **"QUENTRA: Fault-Based and Metamorphic Testing of QUBO Encodings for Quantum
Service Composition."**

Encoding a classical optimisation problem as a QUBO or Ising Hamiltonian is ordinary classical software, and
when it is wrong it fails silently: the circuit compiles, the sampler returns a well-formed bitstring, and the
answer is wrong with no diagnostic. QUENTRA tests that step by checking relations on the **coefficient
arrays** rather than on sampled solutions, which removes both the reference implementation and the solver from
the oracle.

## Install

```bash
git clone https://github.com/panksmish/quentra.git
cd quentra
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest tests -q          # sanity check
```

Python 3.10 or later. Every script is run **from the repository root**, which is how the scripts find the
package:

```bash
python3 scripts/run_real.py
```

## Data

The measured-QoS experiments use **WS-DREAM dataset 1** (339 users × 5825 services, 1,974,675 records). It is
not redistributed here. Obtain it from its authors, place the four files in `data/wsdream/`, or point
`WSDREAM_DIR` at them:

```
data/wsdream/rtMatrix.txt  tpMatrix.txt  wslist.txt  userlist.txt
```

`data/wsdream/README.md` gives the source, the licence terms and the exact mapping from those files to our
instances. Everything else in the paper runs without it.

## Reproducing the paper

| Paper | Command | Writes |
|---|---|---|
| RQ1 mining | `python3 mining/mine.py` | `coding/candidates.csv` (needs local clones; see below) |
| RQ1 agreement (κ) | `python3 scripts/analyse_coding.py` | `tables/kappa_report.txt`, `resolution_worksheet.csv`, `resolved_fault_set.csv`, `taxonomy_coverage.txt` |
| RQ1 Table 5 | `python3 scripts/rq1_reproduce.py` | `results/rq1_reproduced.csv`, `tables/rq1_reproduced_detection.csv` |
| RQ2 Table 4 | `python3 scripts/run_real.py --with-mrs` | `results/real_wsdream_mr.csv`, `tables/real_detection_mr.csv` |
| RQ2 Tables 5–6, ablation Table 10 | `python3 scripts/analyse_real_metrics.py` | `tables/real_metrics.csv`, `real_stats.csv`, `real_ablation.csv`, `real_per_operator.csv` |
| RQ3 Table 7 | `python3 scripts/run_encoder2.py encoders/B1 --with-mrs --label=encoder3_B1` | `results/encoder3_B1_mr.csv`, `tables/encoder3_B1_detection_mr.csv` |
| RQ4 Figure 6 | `python3 scripts/run_noise.py` | `tables/noise_detection.csv`, `noise_false_alarm.csv` |
| RQ5 Figure 5, Table 8 | `python3 scripts/run_precision.py` | `results/precision.csv`, `tables/precision_breaks.csv`, `precision_oracle.csv` |
| RQ6 Table 9, shot cost Table 11 | `python3 scripts/run_quantum_oracles.py` | `tables/xenc_localisation.csv`, `xenc_sampled.csv`, `shot_cost.csv` |
| All figures | `python3 scripts/make_figures.py` | `figures/*.pdf`, `figures/*.png` |

The κ analysis and the RQ1, RQ5 and RQ6 experiments were run from a clean checkout of this package and
reproduce the published values exactly (κ = 0.752; Table 3 in full; 85.2% of correct encodings
losing the optimum at four bits; the XENC split and the shot-cost accounting). RQ2 additionally needs the
WS-DREAM files.

Run `run_encoder2.py` once per commissioned encoder (`encoders/E2`, `encoders/B1`, `encoders/B2`) with a
matching `--label`.

`mining/mine.py` reads local git clones of the five libraries, one directory per `owner/name`. Set
`QUENTRA_REPOS` to where they live:

```bash
QUENTRA_REPOS=~/clones python3 mining/mine.py
```

The five are `qiskit-community/qiskit-optimization`, `dwavesystems/dimod`,
`recruit-communications/pyqubo`, `entropicalabs/openqaoa` and `jpmorganchase/qokit`. Commit histories move,
so a fresh run will return a superset of the 168 candidates we classified; `coding/candidates.csv` is the set
as mined, and is what the coding sheets refer to.

## Baselines

Seven baselines are computed alongside the QUENTRA configurations, in `quentra/evaluate.py`:

| Name | Origin | Needs a reference | Needs a solver |
|---|---|---|---|
| OOV | practice | yes | yes |
| REFBF | practice | yes | yes |
| REFBF+ | this work | yes | yes |
| SPECTRAL | MetaMorphQ layer L6 (arXiv:2606.28742) | yes | no |
| DIFFQ | QDiff-style re-implementation | no | yes |
| MORPHQ | MorphQ-style re-implementation | no | yes |
| RANDT | random testing | no | yes |

`SPECTRAL` was added in November 2026, after the measured-QoS runs had been executed. It therefore appears in
the mined-fault results and not yet in the measured-QoS ones; `RERUN_RQ2_WITH_SPECTRAL.md` is the request that
closes that gap.

## Layout

```
quentra/          the library: oracles, evaluation, instances, solvers, cross-encoding differential
scripts/          experiment runners and analysis, one entry point per research question
mining/           commit mining and the inter-rater agreement computation
coding/           the two raters' sheets, the codebook, the resolution worksheet, the agreed fault set
encoders/         the three commissioned encoders (E2, B1, B2) and the third-party subject (TP),
                  each with its design notes, scoring specification and faulty variants;
                  B1 and B2 carry the full authoring transcript
faults/blind/     the externally authored blind fault set
results/          per-mutant rows for every experiment
tables/           the aggregated tables the analysis scripts produce
paper_tables/     the seven CSVs the manuscript's tables are typeset from
figures/          the figures as published, plus the TikZ source of the architecture diagram
docs/             threats to validity, the encoder commissioning prompt, the dataset note
tests/            unit tests for the oracles
```

## Seeds

Instance seeds are disjoint across every suite, so no instance is shared between the suite the oracles were
designed against and the suites that carry the claims:

| Suite | Seed base |
|---|---|
| design | 500,000 |
| held-out A | 800,000 |
| unseen B | 1,000,000 |
| scale | 900,000 |
| dimod subject | 1,100,000 |
| blind fault set | 1,300,000 |
| measured QoS | 1,500,000 |

## Notes for anyone rerunning this

**Equivalent mutants are excluded per instance.** A mutant that cannot change any optimal solution on a given
instance is unkillable and would depress every technique equally. Detection rates are computed over
non-equivalent pairs only; 85 of 2280 pairs are excluded on the measured-QoS suite.

**The full QUENTRA configuration reaches 100% by construction.** Energy conformance compares against a
reference utility, so any fault that changes the optimum is detected by definition. The claims of the paper
rest on the reference-free and solver-free configurations.

**The commissioned encoders are not equally independent.** B1 is the held-out case: its author had no access
to the technique, our implementation or any prior result, and `encoders/B1/transcript.txt` is the complete
authoring session. E2 and B2 were written with partial knowledge and are reported as additional scoring
designs, not as held-out evidence. Two leaks in the handoff package affected all three; both are documented
in `docs/THREATS_TO_VALIDITY.md`.

**The blind fault set and the per-encoder faulty variants were generated by language models** under written
specifications. The two commit classifications in `coding/` were performed unaided by human raters.

**Scripts use `multiprocessing.Pool`** and will take every core available. The measured-QoS and precision
sweeps are the long ones.

## Citation

See `CITATION.cff`.

## License

MIT; see `LICENSE`.
