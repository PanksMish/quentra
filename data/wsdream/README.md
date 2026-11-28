# Real QoS data — WS-DREAM dataset 1 (Zheng et al., ICWS 2010)

Put these four files in this directory (or set WSDREAM_DIR):
  rtMatrix.txt   339 x 5825 response time (s), -1 = failed invocation
  tpMatrix.txt   339 x 5825 throughput (kbps), -1 = failed
  wslist.txt     5825 services: ID, WSDL, provider, country
  userlist.txt   339 users: ID, IP, country, lon, lat

Download: https://github.com/wsdream/wsdream-dataset  ->  dataset1  (mirror: https://zenodo.org/record/1133476)
License: GPL, research use; cite Zheng, Zhang, Lyu, "Distributed QoS Evaluation for Real-World Web Services", ICWS 2010, pp. 83-90.

Then:  python3 scripts/run_real.py     (writes results/real_wsdream.csv)

Mapping to a composition instance (quentra/realqos.py):
- one real user u per instance; m task blocks x k candidate services sampled from the 5825 that u invoked successfully
- QoS vector per service = (response time [COST], throughput [BENEFIT]) as measured by u
- compatibility on chain dependency edges = 1.0 if the two services are hosted in the same country (wslist), else 0.5
- alpha=0, beta=1, gamma=0.3; attribute weights omega ~ Dirichlet(1,1) per instance
Seeds 1500000+ keep this suite disjoint from the design and held-out suites.
