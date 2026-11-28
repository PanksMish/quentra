# Faults

46 faults: 38 single, 8 compound; 16 subtle, 8 moderate, 22 obvious. Severity is the author's judgement, not measured.

Author: Claude Sonnet 5.5, using the handoff folder only. Blinding caveat: the session also held a one-line project summary saying the work concerns fault-based and metamorphic testing of QUBO encodings; no project files, drafts or oracles were opened.

| id | kind | severity | bug and the mistake it imitates |
|---|---|---|---|
| F01 | single | obvious | Attributes divided by the column max instead of min-max scaled. Imitates the 'quick normalisation' shortcut. |
| F02 | single | subtle | Multiplicative attributes aggregated without the log transform. Imitates treating availability/reliability as additive. |
| F03 | single | obvious | One min/max over the whole attribute matrix. Imitates a missing axis=0. |
| F04 | single | moderate | Min-max computed within each block, not over all candidates. Imitates normalising inside the per-task loop. |
| F05 | single | subtle | Large epsilon (1e-2) in the min-max denominator. Imitates a careless divide-by-zero guard. |
| F06 | single | obvious | Cost attributes not inverted. Imitates forgetting direction handling. |
| F07 | single | subtle | Only the last cost attribute is left un-inverted. Imitates a hand-maintained, incomplete list of cost columns. |
| F08 | single | obvious | Node utility enters with the wrong sign (+w). Imitates a max-to-min conversion applied to only part of the objective. |
| F09 | single | obvious | Compatibility enters with +C, so compatible pairs are penalised. Imitates a sign slip in the quadratic term. |
| F10 | single | obvious | alpha and beta swapped. Imitates positional-argument confusion. |
| F11 | single | moderate | Attribute weights shifted by one position. Imitates weight vector and column order drifting apart. |
| F12 | single | moderate | Last QoS attribute never accumulated. Imitates an off-by-one loop bound. |
| F13 | single | subtle | Relevance term missing (visible only when alpha > 0). Imitates code first written for QoS-only data. |
| F14 | single | moderate | gamma applied twice to compatibility. Imitates scaling both at construction and at assembly. |
| F15 | single | subtle | Compatibility of the last dependency edge omitted. Imitates iterating over D[:-1]. |
| F16 | single | subtle | Candidate indices swapped (c[b,a] for c[a,b]) on the first edge only. Imitates a row/column mix-up for one table (equal block sizes assumed). |
| F17 | single | subtle | Weak compatibilities (< 0.15) set to zero. Imitates sparsifying to ease hardware embedding. |
| F18 | single | subtle | Safety factor 1.1 missing from the penalty weight. Imitates using the bound itself as lambda. |
| F19 | single | obvious | Pair penalty is lam instead of 2*lam. Imitates forgetting the cross-term factor of the square. |
| F20 | single | obvious | Linear penalty is -2*lam. Imitates forgetting that x^2 = x. |
| F21 | single | subtle | Penalty constant added once, not once per block. Imitates the constant placed outside the loop. |
| F22 | single | obvious | Last block receives no one-hot penalty. Imitates range(m-1) reused from the chain-edge loop. |
| F23 | single | subtle | Only neighbouring candidates in a block are penalised pairwise (matters for k >= 3). Imitates confusing chain with all-pairs. |
| F24 | single | subtle | Penalty bound computed from the first block only. Imitates a maximum taken over a sample slice. |
| F25 | single | subtle | Blocks with two or fewer candidates get no penalty. Imitates a wrong 'trivial block' early exit. |
| F26 | single | obvious | One-hot groups shifted by one variable. Imitates 1-based/0-based offset confusion. |
| F27 | single | obvious | Penalty groups use column-major indexing (task and candidate swapped). Imitates a wrong flatten order. |
| F28 | single | subtle | Node utilities of the last block assigned in reverse order. Imitates one candidate list sorted differently. |
| F29 | single | obvious | Q + Q.T taken on an already symmetric matrix, doubling every coupling. Imitates a redundant symmetrisation. |
| F30 | single | moderate | Upper-triangular compatibility averaged with its transpose, halving it. Imitates wrong triangle-to-symmetric conversion. |
| F31 | single | obvious | Constant offset has the wrong sign. Imitates moving it across the equation incorrectly. |
| F32 | single | obvious | Forward conversion uses x=(1+s)/2, backward uses x=(1-s)/2. Imitates mixing two libraries' spin conventions. |
| F33 | single | obvious | Ising field omits the coupling row-sum contribution. Imitates converting h and J independently. |
| F34 | single | subtle | Ising offset omits the coupling term; h and J stay right. Imitates ignoring constants 'because argmin is unchanged'. |
| F35 | single | subtle | h and J rounded to one decimal. Imitates limited-precision export. |
| F36 | single | obvious | h and J rescaled to hardware range but the offset (and declared lam) are not. Imitates partial autoscaling. |
| F37 | single | obvious | Coefficients clipped to [-4, 4]. Imitates enforcing a device range by saturation. |
| F38 | single | obvious | Big-M penalty (1e8) stored in float32, so the objective is lost to rounding. Imitates 'make lambda very large'. |
| F39 | compound | obvious | (a) lambda ignores couplings; (b) pair penalty is lam, not 2*lam. Imitates a first-draft penalty. |
| F40 | compound | subtle | (a) no log for multiplicative attributes; (b) 1e-2 epsilon in the denominator. Imitates a simplified preprocessing rewrite. |
| F41 | compound | obvious | (a) last block unpenalised; (b) constant still lam*m. Imitates loop bound and closed-form constant written separately. |
| F42 | compound | moderate | (a) compatibility halved by triangle averaging; (b) lambda computed from c before gamma. Imitates refactoring that desynchronises the two. |
| F43 | compound | moderate | (a) weights shifted by one; (b) first dependency edge omitted. Imitates two independent indexing slips. |
| F44 | compound | obvious | (a) coefficients scaled by 10 and truncated; (b) offset and lam not scaled. Imitates integer-only solver export. |
| F45 | compound | moderate | (a) per-block normalisation; (b) first attribute (a cost) not inverted. Imitates a per-task preprocessing function with a hard-coded column rule. |
| F46 | compound | obvious | (a) Ising J is J/2 instead of J/4; (b) QUBO constant reused as Ising offset. Imitates a hand-derived conversion. |
