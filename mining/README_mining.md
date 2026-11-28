# RQ1 first pass: faults mined from open-source QUBO/QAOA repositories
Source: git history of qiskit-optimization, dimod, PyQUBO, OpenQAOA, QOKit (shallow clones, depth 3000; dimod 3000 of 3492 commits). Issue trackers were NOT reachable from this environment, so this is commit-based mining only.
Pipeline: `mine.py` (keyword filter: fix/bug/wrong/... AND penalty/constraint/qubo/ising/offset/sign/...) -> 168 candidates (`candidates.csv`) -> manual screening of diffs -> 13 genuine encoding/conversion faults (`labelled_faults.csv`).
Screening excluded: version bumps, typos/docs, performance, I/O, serialisation, solver-internal and test-only changes.
Counts by category: F1 penalty magnitude 0, F2 constraint/RHS 4, F3 sign 2, F4 normalisation 0, F5 mapping 2, F6 offset 3, F7 Ising conversion 2. All 13 map to existing operators (CRH, CDR, SGN, IDX, OFF, ISG).
Limitations: single labeller (me); the paper requires two independent coders and Cohen's kappa — a co-author must re-label `candidates.csv` blind. Library-level faults, not composition encoders. Small N. Zero real faults for PEN, DIR, AGG, NRM, WGT: those operators are not supported by this corpus.
