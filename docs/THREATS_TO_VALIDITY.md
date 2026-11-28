# Threats to validity — draft for the manuscript

Written against the verified results as of 26 November 2026. Every item here is a real defect in the study, is
documented in the artifact, and would be found by a reviewer who reads it. Stating them is cheaper than being
caught.

## Construct validity

**The full configuration's 100% is by construction, not an empirical finding.** The energy-conformance oracle
compares against a reference utility, so any fault that changes the optimum is detected by definition. We
report it for completeness and base no claim on it. The claims rest on the reference-free and encoding-level
configurations.

**"Reference-free" is conditional.** The scoring-specification oracle requires the encoder to declare its
scoring function. That declaration is a partial reference: it fixes the per-candidate scores, though not the
penalty weight, the compatibility handling, the construction route, or any solver behaviour. The accurate claim
is *reference-free given a declared scoring specification*, and we use that phrasing throughout.

**Oracle design is not independent of the fault taxonomy.** The encoding-level relations were derived from the
same operator taxonomy that generates the mutants. Detection on the design suite is therefore optimistic by
construction. We report held-out A and unseen B, whose operators were not used in oracle design, and treat
unseen B as the headline.

## Internal validity

**The scoring-specification mechanism was designed after observing a failure.** The first independently written
encoder caused the encoding-level oracles to false-alarm on every clean instance, because they assumed min-max
scoring. We added the declared-specification mechanism in response. That first result therefore cannot support
a generalisation claim, and we do not use it for one.

**The held-out encoder.** To test generalisation we commissioned an encoder from a session given only the
problem specification and the support files, with no access to the technique, our implementation, or any prior
result. Isolation conditions and evidence: memory disabled; no project instructions, connectors, skills or web
access; the working folder contained only the five task files; the brief was supplied verbatim; the complete
transcript is in the artifact. A keyword audit of that transcript for the technique's name, its oracles and the
protocol document returns no occurrences, and the only file read outside the task set is the instance
generator. Its scoring rule (robust z-score with a logistic squash) differs from both our own (min-max) and
that of the earlier encoder (rank-percentile). On this encoder the declared-specification oracle detects all
faults with no false alarms.

**A second commissioned encoder was contaminated, and we report it as such.** That session read the isolation
protocol itself and so knew the purpose of the experiment, the name of the technique, that our repository
contains the oracle, and that the technique checks a relation stated in our documentation — though not the
relation, which it did not look up. Its author disclosed this unprompted and noted it cannot be shown to have
had no influence, particularly on the faults. We use it only as an additional scoring design, never as held-out
evidence.

**Two leaks in our own handoff package, affecting all commissioned encoders.** The instance generator we
supplied contains a reference utility that uses min-max scoring with log-transformed multiplicative
attributes. Both commissioned sessions read it and both disclosed that it may have reinforced their decision to
log-transform those attributes; the remainder of each scoring rule is deliberately unlike min-max. Separately,
the specification validator's documentation names per-block normalisation as a common error, and one session
states that this directly suggested one of its faults. These are leaks about the problem, not about the testing
technique, but they narrow the independence we can claim.

**Faults are LLM-authored.** The blind fault set and the faults accompanying each commissioned encoder were
written by language models of the same family as the one used elsewhere in this work. This reduces, but does
not remove, the risk that faults are correlated with the oracles. Hand-written faults from an independent
practitioner remain future work.

**Script defects found and corrected.** Our evaluation harness for commissioned encoders initially passed a
constant model where a re-encoding callable was required, causing every follow-up relation to false-alarm, and
called the equivalence test with transposed arguments. Both were fixed; the affected results were regenerated
and independently reproduced on a different machine. An earlier run of the real-data experiment disabled the
metamorphic relations, so the reference-free configuration was reported as identical to the encoding-level one;
that run was repeated with the relations enabled and the corrected figures are the ones reported.

## External validity

**Instances are synthetic in structure.** QoS values are real, drawn from measured response time and throughput
across 339 users and 5825 web services, with hosting geography from the same dataset. The task decomposition,
the chain dependency graph, the attribute weights and the compatibility rule are ours, because no public
dataset couples real QoS measurements to a real composition workload. The experiment therefore shows the
oracles work on realistically distributed QoS values, not on a real composition problem. Two QoS attributes are
available, against the nine modelled synthetically elsewhere in the study.

**Scale.** Instances have at most 16 binary variables, solved exactly so that no solver stochasticity enters
the measurement. QAOA results are exact statevector simulations with a global depolarising noise
approximation. We have not evaluated on quantum hardware, and the precision results model device precision by
uniform quantisation rather than by a device model with control error and calibration drift.

**Five libraries.** The mined faults come from five quantum optimisation libraries and are weighted towards one
of them. Other encoding styles may fail differently.

## Reliability

**Inter-rater agreement is moderate, and the two coders used different instruments.** Cohen's κ on the
fault/not-fault judgement is 0.490 over 168 commits, with 88.1% raw agreement; on the category, κ is 0.897 over
the 12 commits both coders marked as faults. The disagreements are structured rather than random: one coder
marked 13 faults and the other 31, and 19 of the 20 disagreements run in the same direction. They concentrate
on a question the codebook did not settle, namely whether a fix to a general-purpose model-construction
library's arithmetic or evaluation path constitutes an encoding fault. Compounding this, the first coder's
labels predate the final codebook, so the two passes were not made under the same rules. We report the
pre-resolution κ, state the rule that resolves the ambiguity, and report the resolved fault count separately.

## Reproducibility

All code, instance seeds, fault sets, commissioned encoders with their design notes and transcripts, and raw
per-mutant results are in the artifact. Seeds are disjoint across suites. The real-data run was performed by a
co-author on a different operating system and library stack, and the artifact records the library versions and a
cryptographic checksum of each dataset file. The dataset itself is not redistributable; the artifact gives its
source, licence and the exact mapping to our instances.
