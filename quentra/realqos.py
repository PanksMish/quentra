"""Real-QoS instances from WS-DREAM dataset 1 (Zheng et al., ICWS'10): rtMatrix.txt, tpMatrix.txt, wslist.txt, userlist.txt.
Per task block: k services sampled without replacement from the 5825; QoS = (RT [cost], TP [benefit]) as measured by one real user;
rows with -1 (failed invocation) are excluded. Compatibility on dependency edges: 1.0 same country, 0.5 otherwise (from wslist)."""
import os, numpy as np
from .core import Inst, COST, BENEFIT
DATA = os.environ.get("WSDREAM_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "wsdream"))
_cache = {}
def _load():
    if _cache: return _cache
    rt = np.loadtxt(os.path.join(DATA, "rtMatrix.txt")); tp = np.loadtxt(os.path.join(DATA, "tpMatrix.txt"))
    country = []
    with open(os.path.join(DATA, "wslist.txt"), encoding="utf-8", errors="ignore") as f:
        lines = [l.rstrip("\n").split("\t") for l in f]
    hdr = next(i for i, l in enumerate(lines) if l and l[0].strip().isdigit())
    for l in lines[hdr:]: country.append(l[-1].strip() if len(l) > 3 else "?")
    country = np.array(country + ["?"] * (rt.shape[1] - len(country)))[:rt.shape[1]]
    _cache.update(rt=rt, tp=tp, country=country); return _cache
def make_real_instance(subject, m, k, seed):
    d = _load(); rng = np.random.default_rng(seed); u = int(rng.integers(d["rt"].shape[0]))
    ok = np.where((d["rt"][u] > 0) & (d["tp"][u] > 0))[0]
    idx = rng.choice(ok, m * k, replace=False); n = m * k
    v = np.column_stack([d["rt"][u, idx], d["tp"][u, idx]]); ctry = d["country"][idx]
    Dg = [(i, i + 1) for i in range(m - 1)]; c = np.zeros((n, n))
    for (i, j) in Dg:
        blk = np.where(ctry[i*k:(i+1)*k, None] == ctry[None, j*k:(j+1)*k], 1.0, 0.5)
        c[i*k:(i+1)*k, j*k:(j+1)*k] = blk; c[j*k:(j+1)*k, i*k:(i+1)*k] = blk.T
    return Inst([k] * m, v, [COST, BENEFIT], np.zeros(n), c, Dg, 0.0, 1.0, 0.3, rng.dirichlet(np.ones(2)))
