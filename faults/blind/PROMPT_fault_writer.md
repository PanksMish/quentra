# Task: write realistic faulty QUBO encoders (independent fault author)

You are a software-testing engineer. This folder contains a CLEAN encoder (`encoder_clean.py`) that turns a QoS-aware service-composition problem into a QUBO (binary variables, one-hot constraint per block, objective = QoS score + pairwise compatibility). Your job is to write a diverse set of FAULTY versions of this encoder, the kind of bugs real developers make when building or converting QUBO/Ising models. A separate team will later run automated testing techniques against your faults, so you must write them WITHOUT knowing or guessing what those techniques check.

Rules
1. Work only inside this folder. Use only numpy, `encoder_clean.py`, `instances.py`. Do not look for, read or ask for any other code, papers, test oracles or "mutation operators".
2. Write at least 25 faults in `faults.py` (use `fault_template.py` as the format; run `python validate_faults.py` until all are ok). Each fault is `Inst -> Model`.
3. Cover the full range of where real bugs occur, and do not cluster: attribute scoring/normalisation, direction (cost vs benefit), weights, relevance/compatibility terms, the one-hot penalty (its weight, constant, pair terms, which block), variable ordering/indexing, symmetry/triangle handling of J, constants/offsets, QUBO<->Ising conversion mistakes, numerical issues (dtype, rounding, tiny/huge scale, clipping), degenerate-size handling (single-candidate blocks, empty edges), and anything else you judge plausible.
4. Include a spread of severities: obvious bugs, subtle bugs (small coefficient changes, a bug affecting one block, one edge or one candidate only, bugs triggered only for certain instance shapes) and at least 6 compound faults (two or more bugs together). Aim for roughly one third subtle.
5. Do not design faults to be easy or hard for any particular tester. Do not try to evade detection; just write realistic bugs. Do not make a fault that is equivalent to the clean encoder on all instances (validate_faults.py shows how many instances differ; a fault that differs on 0 must be redone).
6. Every fault must keep the Model API valid: `h` (n,), symmetric `J` with zero diagonal, `e0`, `kappa=0.0`, `lam`, `sizes`.
7. Write `faults_doc.md`: for each id, one line saying what the bug is and the real-world mistake it imitates. Hand back `faults.py` and `faults_doc.md` only.
