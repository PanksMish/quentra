# Coding instructions (RQ1)
Unit: one commit. Read the commit message and diff (url column). Decide independently; do NOT look at labelled_faults.csv or discuss with the first coder.

Step 1 — is_fault (Y/N). Y only if the commit FIXES a defect in how an optimisation problem is encoded into QUBO/Ising/QAOA coefficients or in converting between those forms (the model is wrong, not the code around it).
N for: typos/docs, version bumps, performance, serialisation/I-O, solver internals, API/refactor, tests-only, new features, plotting, anything where the QUBO/Ising coefficients were already correct.

Step 2 — category (only if Y; pick the single best):
F1 penalty magnitude/weight wrong (too small/large, wrong scale)
F2 constraint wrong (wrong right-hand side/constant, wrong bound or boundary, constraint missing or mis-applied)
F3 sign/direction wrong (sign flipped, min/max confused)
F4 normalisation/scaling wrong (not normalised, wrong range, wrong scale factor)
F5 variable mapping/ordering wrong (index, slack order, node/label mapping)
F6 constant offset wrong or omitted
F7 conversion between forms wrong (QUBO<->Ising, factor 2, identity/diagonal terms, symmetrisation)
F0 encoding fault that fits none of the above (describe in note)

Step 3 — note: one line of evidence (file/line or message phrase). Mark unsure rows with "?" in note; still give your best label.
Fill blind_sheet.csv columns is_fault, category, note. Return the file unchanged otherwise.
