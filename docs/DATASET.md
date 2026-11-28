# Dataset provenance — for the paper's experimental setup section

## Source

Zibin Zheng, Yilei Zhang, Michael R. Lyu. "Distributed QoS Evaluation for Real-World Web Services."
*Proceedings of the 8th International Conference on Web Services (ICWS 2010)*, Miami, Florida, USA,
July 5–10, 2010, pp. 83–90. (Best Student Paper Award)

```bibtex
@inproceedings{zheng2010distributed,
  title     = {Distributed QoS Evaluation for Real-World Web Services},
  author    = {Zheng, Zibin and Zhang, Yilei and Lyu, Michael R.},
  booktitle = {Proc. 8th Int. Conf. on Web Services (ICWS)},
  pages     = {83--90},
  year      = {2010}
}
```

Distribution: <https://github.com/wsdream/wsdream-dataset> (dataset1). GPL, research use, no redistribution.

## Contents

339 service users distributed over the public internet invoked 5825 real web services, giving 1,974,675
response-time and throughput measurements, plus user and service geography (country, autonomous system,
latitude/longitude). `-1` marks a failed invocation; those entries are excluded here. It is the standard
QoS benchmark in the web-service QoS prediction and composition literature.

## How it becomes a composition instance

Implemented in `quentra/realqos.py`. For a seed:

1. Draw one user `u` uniformly from the 339.
2. Take the services `u` invoked successfully (`rt > 0` and `tp > 0`).
3. Draw `m · k` of them without replacement; service `j` of block `i` is a candidate for task `i`.
4. QoS vector of each candidate = (response time, throughput) **as measured by that user** — response time
   treated as a cost attribute, throughput as a benefit attribute.
5. Attribute weights ω ~ Dirichlet(1,1); α=0, β=1, γ=0.3.
6. Dependency graph: a chain over the `m` tasks.
7. Compatibility between candidates of dependent tasks: 1.0 when both services are hosted in the same country
   (from `wslist.txt`), 0.5 otherwise.

## What is real and what is not — state this in the paper

**Real:** the QoS values, their distributions and correlations, their heavy tails, the failed invocations, the
per-user variation, and the service hosting geography.

**Our construction:** steps 5–7. WS-DREAM is a QoS *measurement* dataset, not a composition benchmark. It
carries no task decomposition, no dependency structure, and no compatibility scores, so the chain graph,
the Dirichlet weights, the α/β/γ values and the country-match compatibility rule are ours. The country rule is
a stand-in for real co-deployment affinity and has no empirical backing in the dataset.

**Limitation to disclose:** two QoS attributes only, against the nine of the QWS subject. So this experiment
shows the oracles work on realistically distributed QoS values; it does not show they work on a
real composition workload, because no public dataset of that kind exists.

## Alternatives considered

| dataset | why not used |
|---|---|
| QWS (Al-Masri & Mahmoud) | 2507 services, 9 attributes, but no user dimension and distribution access is now unreliable; the S2 subject already models its nine attributes synthetically |
| WS-DREAM dataset 2 | 142 × 4500 × 64 time slices, but no geography, so no basis for compatibility |
| Azure/Alibaba traces | VM and container telemetry, not service-level QoS; no candidate-per-task structure |
