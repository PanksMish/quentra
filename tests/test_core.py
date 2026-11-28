"""pytest suite: soundness of the oracles on correct encoders and basic mutant behaviour."""
import numpy as np, sys
sys.path.insert(0, ".")
from quentra.core import *

SUBJ = ["S1", "S2", "S3"]; GRID = [(2, 2), (3, 3), (4, 3), (6, 2)]


def test_correct_encoder_is_certified_conformant_and_faithful():
    for s in SUBJ:
        for (m, k) in GRID:
            for seed in range(3):
                I = make_instance(s, m, k, seed); mod = Encoder()(I)
                assert certified(mod) and eco_pass(mod, I)
                X = Xall(I.n); x = X[np.argmin(mod.E(X))]
                assert is_feasible(x, I.sizes)
                assert abs(ref_U(I, x)[0] - ref_U(I, XF(I)).max()) < 1e-9


def test_metamorphic_relations_hold_for_correct_encoder():
    for s in SUBJ:
        for (m, k) in GRID:
            for seed in range(3):
                I = make_instance(s, m, k, seed); enc = Encoder(); mod = enc(I)
                x = exact_min(mod)[0]; y = y_hat(mod, x); rng = np.random.default_rng(seed)
                for name in MRS_EXT:
                    for _ in range(5):
                        r = mr_followup(name, I, rng)
                        if r is None: continue
                        I2, info = r; m2 = enc(I2); x2 = exact_min(m2)[0]
                        assert mr_relation(name, y, y_hat(m2, x2), info, x, x2, m2), (s, m, k, seed, name)


def test_penalty_certificate_implies_feasible_minimiser():
    for seed in range(5):
        I = make_instance("S2", 3, 3, seed)
        for scale in (0.05, 0.3, 0.6, 1.0):
            mod = Encoder(pen_scale=scale)(I)
            if certified(mod):
                X = Xall(I.n); e = mod.E(X); ok = e <= e.min() + 1e-9
                assert feasible_rows(X[ok], I.sizes).all()


def test_every_nonequivalent_mutant_is_killed_by_full_quentra():
    for s in SUBJ:
        I = make_instance(s, 3, 3, 11); mod0 = Encoder()(I)
        for op, site, cfg in mutant_sites(I, 11):
            mm = Encoder(**cfg)(I)
            if equivalent(mod0, mm, I): continue
            assert psc_exhaustive_kill(mm, I) or not eco_pass(mm, I), (s, op, site)
