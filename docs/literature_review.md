# Focused literature review

## Scope and evidence status

This review asks whether prior work already combines equivalence-preserving
quantum circuit rewriting, explicitly spatiotemporal correlated noise, paired
counterfactual rewrite attribution, and direct distributionally robust
lower-tail RL. Searches were performed on 2026-12-25 using SciSpace and public
publisher, author, institutional, DBLP, arXiv, and journal records. The planned
SciSpace full research-agent review stopped for insufficient account credits;
therefore coverage is focused rather than systematic and novelty remains
unverified.

## Learning-based circuit optimization and mapping

Quarl uses reinforcement learning and graph-based circuit representations to
select semantics-preserving rewrites over a large variable action space. It is
the closest overlap on learned rewriting, but the verified record does not
establish a worst-case CVaR objective or paired spatiotemporal attribution.
CARL instead targets crosstalk-aware mapping and routing with fidelity-aware RL.
The Saravanan--Saeed method combines RL mapping with a GNN reliability
predictor. These works mean that neither RL quantum compilation, graph encoders,
nor crosstalk awareness can be claimed as novel in isolation.

## Noise-aware and context-aware compilation

Murali et al. established that changing calibration data and spatial hardware
variation can materially affect mapping. QuantumNAS co-searches a variational
circuit and qubit mapping for device noise. Seif et al. explicitly characterize
correlated coherent errors arising from spatial and temporal instruction
context and introduce context-aware suppression. Consequently, correlated or
time-varying noise-aware compilation is also established prior art. The open
question is narrower: whether a compiler should learn rewrite decisions using a
validated stochastic physical-time model and evaluate individual rewrites with
paired shared noise histories.

## Robust objectives and counterfactual credit

He et al. formulate distributionally robust parameter optimization for VQAs
under shifted noise and solve it using robust Bayesian optimization; this is
not an RL circuit-rewriting method. Barkoutsos et al. use CVaR to aggregate VQA
measurement outcomes for combinatorial optimization; this does not by itself
establish lower-tail robust compiler training. Castellini et al. develop
difference-reward policy gradients for multi-agent credit assignment and warn
that partial observability can invalidate theoretical guarantees. This supports
careful use of counterfactual differences, but it is not evidence that a
rewrite-specific baseline is unbiased.

## Evidence-bounded conclusion

The dated follow-up screened related exact-rewrite, pass-selection and
ZX-calculus RL records. The closest comparisons differ in the decision
variable and objective. [Quarl](https://www.wisdom.weizmann.ac.il/~padon/quarl-oopsla2024.pdf)
learns which local equivalent transform to apply for circuit cost.
[CARL](https://ira.lib.polyu.edu.hk/handle/10397/120543) learns crosstalk-aware
placement and routing for execution fidelity.
[He et al.](https://doi.org/10.1109/TQE.2024.3409309) use distributionally robust
Bayesian optimization of continuous ansatz parameters. [Seif et al.](https://doi.org/10.1109/ISCA59077.2024.00031)
use instruction context to compensate correlated errors. Q-CASCADE tests a
different combination: discrete verified rewrites, same-field alternative
rollouts, and direct worst-scenario tail-fidelity policy updates. Its candidate
contribution is the evidence for that combination, conditional on replication
and a broader search. Both previously preprint-only candidate records now have
verified 2024 publication identifiers.

The focused search found strong partial overlap in every individual component.
It did **not** verify one work combining all four components in the scoped form.
That absence is an inferred gap, not proof of novelty. A defensible contribution
must therefore be framed as an evaluated integration and estimator design, with
ablation evidence, rather than as the first use of RL, GNNs, correlated noise,
CVaR, or robust optimization in quantum computing.

## Limitations

Database access was incomplete; some IEEE/ACM records were metadata-only, the
SciSpace agent could not finish, and post-2026 indexing may change. Candidate
preprints may have later peer-reviewed versions. A systematic search protocol,
deduplication log, backward/forward citation search, and full-text screening are
still required before Phase 0 acceptance.

