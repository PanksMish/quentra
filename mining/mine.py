"""RQ1 step 1: retrieve candidate fault-fixing commits from local clones (issue trackers are not reachable from this environment)."""
import subprocess, re, csv, sys, os

# Directory holding local clones of the five libraries, one per "owner/name" path.
# Override with QUENTRA_REPOS, e.g. QUENTRA_REPOS=~/clones python3 mining/mine.py
CLONES = os.environ.get("QUENTRA_REPOS", os.path.expanduser("~/clones"))
OUT = os.environ.get("QUENTRA_MINE_OUT", "coding/candidates.csv")
REPOS = ["qiskit-community/qiskit-optimization", "dwavesystems/dimod", "recruit-communications/pyqubo", "entropicalabs/openqaoa", "jpmorganchase/qokit"]
TERMS = r"penalty|constraint|qubo|ising|coefficient|offset|sign|one-hot|onehot|slack|normali[sz]|hamiltonian|energy|bqm|binary quadratic|equality|inequality"
FIX = r"\b(fix|fixes|fixed|bug|wrong|incorrect|incorrectly|error|mistake|issue|regression|broken)\b"
rows = []
for r in REPOS:
    out = subprocess.run(["git", "-C", os.path.join(CLONES, r), "log", "--no-merges", "--format=%H%x1f%ad%x1f%s%x1f%b%x1e", "--date=short"], capture_output=True, text=True).stdout
    for rec in out.split("\x1e"):
        p = rec.strip("\n").split("\x1f")
        if len(p) < 4: continue
        h, d, s, b = p[0].strip(), p[1], p[2], p[3]
        txt = (s + " " + b).lower()
        if re.search(FIX, txt) and re.search(TERMS, txt):
            rows.append(dict(repo=r, sha=h[:10], date=d, subject=s[:160]))
    print(r, sum(1 for x in rows if x["repo"] == r), file=sys.stderr)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["repo", "sha", "date", "subject"]); w.writeheader(); w.writerows(rows)
print(len(rows))
