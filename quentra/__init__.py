"""QUENTRA: fault-based and metamorphic testing of QUBO encodings.

Modules
-------
core        oracles (PSC, WF, EMR, SPEC, MR), instance and model types
evaluate    verdict composition and per-mutant evaluation
realqos     WS-DREAM instance construction from measured QoS
runner      experiment driver (suites, seeds, parallel evaluation)
solvers     exact, simulated-annealing and QAOA samplers
thirdparty  dimod-backed encoder and the reproduced mined faults
xenc        cross-encoding differential (penalty vs XY-mixer)
"""
__version__ = "1.0.0"
