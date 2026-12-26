# Advanced literature validation

This targeted review asks which guarantees carry over from unitary compiler
rewriting to dynamic circuits and which measured gains carry over from cheap
fidelity prediction to tail-risk optimization. The evidence supports separate
channel, instrument, and resource claims. It does not establish priority for
combining the ingredients used in Q-CASCADE.

## Semantics and compiler search

Davies and Lewis formalize instruments as operations indexed by measurement
events. Choi characterizes complete positivity for linear maps. These results
motivate comparing a matrix for each classical outcome, including its action
on arbitrary input coherences. A final probability vector discards the output
quantum state. For example, an extra `X` after a measurement can preserve
outcome probabilities and change the postmeasurement channel. [Davies and
Lewis](https://link.springer.com/article/10.1007/BF01647093) · [Choi](https://doi.org/10.1016/0024-3795(75)90075-0)

Burgholzer and Wille describe schemes to handle nonunitaries in equivalence
checking. Hong and colleagues formulate dynamic-circuit equivalence through
classical-quantum semantics. The Q-CASCADE reference enumerates outcome maps
directly. This makes the supported contract easy to inspect at small widths,
with a different scaling profile from symbolic approaches. [Handling
Non-Unitaries](https://arxiv.org/abs/2106.01099) · [Equivalence Checking of
Dynamic Quantum Circuits](https://arxiv.org/abs/2106.01658)

Duncan and colleagues use graph transformations and gFlow to extract
simplified circuits from ZX diagrams. Peham and colleagues examine the
verification scope and limits of ZX reduction, including ancillas. Quartz
generates verified gate transformations and explores their equivalence
classes through cost-based search. Q-CASCADE's bounded local search proves
smaller substitutions and explicitly restores wire permutations. The
current archive evaluates a pinned PyZX baseline on four circuits with
exact semantic checks and common post-extraction routing. [ZX simplification](https://quantum-journal.org/papers/q-2020-06-04-279/) ·
[IEEE ZX verification](https://doi.org/10.1109/JETCAS.2022.3202204) ·
[Quartz](https://arxiv.org/abs/2204.09033) · [QUESO](https://arxiv.org/abs/2211.09691)

## Hardware, noise, and learning

Experimental noise spectroscopy distinguishes cross-correlations by frequency
and by underlying noise mechanism. A synthetic OU or shared-endpoint model
is useful for controlled sensitivity studies. It does not reproduce every
mechanism in spectroscopy data. Q-CASCADE records one historical IBM fake
backend snapshot as calibration-informed simulation and keeps it separate
from synthetic scenarios and physical jobs. [Qiu et al.](https://doi.org/10.1103/PRXQuantum.1.010305) ·
[Spatial correlations in a Si/SiGe device](https://doi.org/10.1103/PhysRevB.101.235133) ·
[IBM coupling graph](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.transpiler.CouplingMap)

Quarl studies policy-guided logical optimization. QuEst and Q-fid provide
precedents for graph/sequence modeling of quantum circuit performance.
Metrics, observability and cost differ across their studies. Q-CASCADE's
predictors consume synthetic noise histories and are evaluated under a
simulator scoring budget. A predictive MAE difference alone cannot establish
that a compiler produces better circuits. [Quarl](https://doi.org/10.1145/3649831) ·
[QuEst](https://arxiv.org/abs/2210.16724) · [Q-fid](https://doi.org/10.1002/qute.202500022)

## Multifidelity and nested risk

Giles describes telescoping multilevel estimates and cost-aware allocation.
Giles and Haji-Ali treat risk estimates with inner conditional expectations.
Peherstorfer and colleagues optimize allocations across surrogate fidelities.
Han and colleagues generalize approximate control variates to distribution
estimation. In Q-CASCADE the three-level estimator uses a finite-trajectory
tail score as a control whose expectation cancels. The exact density-matrix
block determines the target. Independent calibration and reference samples
separate coefficient selection from error measurement. [Giles](https://doi.org/10.1287/opre.1070.0496) ·
[Giles and Haji-Ali](https://arxiv.org/abs/1802.05016) ·
[Peherstorfer et al.](https://doi.org/10.1137/15M1046472) ·
[Han et al.](https://doi.org/10.1137/23M1584307)

## Search and access record

- SciSpace screened focused queries for instrument semantics, compiler search,
  and multilevel risk. IEEE, ACM, APS, Springer, arXiv, institutional mirrors,
  Crossref and OpenAlex supplied targeted publisher, full-text or metadata
  records. [Crossref and OpenAlex output](../references/advanced_crossref_audit.json)
- Open versions supplied method excerpts for the ZX, Quartz, nested risk,
  spectroscopy and dynamic-circuit sections. Some publisher pages expose only
  metadata or abstracts without authenticated library access. The open
  version is linked in those cases where it was consulted. This screening
  did not exhaust the publishers' proprietary full-text collections.
- Targeted VIT checks found the historical QUICK’26 conference notice and its
  March 19–20, 2026 event dates. A current applicable call and submission
  template were not verified. [Official brochure](https://chennai.vit.ac.in/files/quick26/Conference-Brochure.pdf)
