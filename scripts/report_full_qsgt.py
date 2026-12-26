"""Build tables and phase reports from archived results without manual numbers."""

from collections import defaultdict
import json

import numpy as np

from generate_full_qsgt import ROOT

ART = ROOT/"artifacts"


def read(name):
    return json.loads((ART/name/"results.json").read_bytes())


def generate():
    data = read("full_qsgt_data")
    analytical = read("full_qsgt_analytical")["metrics"]
    gpu = read("full_qsgt_training")
    dev = read("full_qsgt_freeze")
    locked = read("full_qsgt_locked")
    wide = read("full_qsgt_scale")
    groups = defaultdict(list)
    phase = ROOT/"reports/phases/V3_FULL_HYBRID_REPORT.md"
    for run in gpu["runs"]:
        groups[run["name"],run["regime"]].append(run)
    loop_seconds = sum(run["gpu_training_wall"] for run in gpu["runs"])
    exposures = sum(run["exposure"] for run in gpu["runs"])
    peak = max(run["peak_allocated_mib"] for run in gpu["runs"])
    md = ["# Expanded V3 hybrid reports", "", "## I–III. Literature, dataset and graphs", "",
          "Prior GNN, sequence and multifidelity work overlaps substantially. "
          "The scoped contribution is the measured coupling of equivalent rewrite selection, paired conditional tail correction and bounded adverse training.",
          "See [literature and method](../../docs/v3_method.md), [traceability](../../docs/requirements_traceability.md), "
          "and the [frozen protocol](../../docs/full_qsgt_protocol.md).", "",
          f"Generated {data['splits']['train']['labels']:,} training and {data['splits']['development']['labels']:,} development labels "
          f"across {data['splits']['train']['roots']} and {data['splits']['development']['roots']} roots. "
          f"Cost was {data['actual_labels']:,} exact label calls, {data['adverse_selection_calls']} separate adverse-selection calls, "
          f"and {data['wall_seconds']:.1f} seconds. The records include verified paired labels, QASM and immutable field seeds.", "",
          "## IV–V. CUDA models, four-head architecture and architectural ablations", "",
          f"Backend: {gpu['hardware']}, PyTorch {gpu['torch']}, CUDA {gpu['cuda']}.",
          f"Device-wide utilization samples: {len(gpu['measurements'])}. "
          "Device-wide sampling can include other desktop workloads. Tensor allocations below are process-specific.", "",
          f"The 57 model runs recorded {loop_seconds:.2f} summed measured training-loop seconds, "
          f"{exposures:,} exposed rows, and a maximum {peak:.1f} MiB allocated. "
          "Validation, pause/recovery intervals, and workstation overhead fall outside summed training-loop time.", "",
          "| Model | Regime | Seeds | Trainable / total | Updates | Exposure | Loop s | Peak MiB | Forward ms / row | MAE | RMSE | R² | Rank acc. | Spearman | Tail MAE |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrr}", r"\toprule", r"Model & MAE & tail MAE\\", r"\midrule"]
    for (name, regime), rows in sorted(groups.items()):
        def m(key):
            return float(np.mean([r["metrics"][key] for r in rows]))
        forward_ms = 1000*np.mean([r["metrics"]["forward_seconds"]/(2*r["metrics"]["candidate_labels"]) for r in rows])
        md.append(f"| {name} | {regime} | {len(rows)} | {rows[0]['trainable_parameters']}/{rows[0]['parameters']} | "
                  f"{np.mean([r['steps'] for r in rows]):.1f} | {np.mean([r['exposure'] for r in rows]):.0f} | "
                  f"{np.mean([r['gpu_training_wall'] for r in rows]):.2f} | {max(r['peak_allocated_mib'] for r in rows):.1f} | "
                  f"{forward_ms:.3f} | "
                  f"{m('mae'):.5f} | {m('rmse'):.5f} | {m('r2'):.4f} | {m('rank_accuracy'):.4f} | "
                  f"{m('spearman'):.4f} | {m('tail_mae'):.5f} |")
        if regime=="steps_exposure" and (name=="qsgt" or not name.startswith("no_")):
            label=name.replace("_", r"\_")
            tex.append(f"{label} & {m('mae'):.5f} & {m('tail_mae'):.5f} " + r"\\")
    md.extend(["", f"The existing static analytical estimator used the same {analytical['candidate_labels']:,} candidate labels. "
               f"Its MAE was {analytical['mae']:.5f}, RMSE {analytical['rmse']:.5f}, Spearman {analytical['spearman']:.4f}, "
               f"paired rank accuracy {analytical['rank_accuracy']:.4f}, and lower-tail MAE {analytical['tail_mae']:.5f}. "
               "It predicts one value per circuit and scenario and uses zero new exact calls.", "",
               "Wall comparisons use the post-profiling vectorized feature builder and microbatching. "
               "The earliest fixed-step timings use the initial feature builder; compare their equal-exposure quality separately. "
               "Forward time is synchronized CUDA inference per parent or candidate row, with inputs already on device. "
               "Model fitting used fresh initializations. Checkpoint selection used development MAE without locked cases. "
               "Each run's JSON retains component losses, the validation trace, and device-memory measurements.", "",
               "## VI–VII. Adverse refinement and risk correction", "",
               f"The alternating routine completed {dev['refinement']['gpu_steps']} optimization updates and used "
               f"{dev['refinement']['exact_calls']} exact calls. Candidate and noise selections used training roots only. "
               f"Risk calibration and repeated evaluation used {dev['risk_calls']:,} exact calls.", "",
               "| Development trace | Rule | MSE vs reference | Variance | Mean error | Coverage vs estimated target |",
               "|---|---|---:|---:|---:|---:|"])
    allocations = []
    for probe in dev["risk"]:
        for name, row in probe["statistics"].items():
            md.append(f"| {probe['family']} | {name} | {row['mse']:.6f} | {row['variance']:.6f} | "
                      f"{row['mean_error']:+.6f} | {row['reference_coverage']:.3f} |")
        allocation=probe["allocation"]
        allocations.append(f"{probe['family']} calibrated allocation: {allocation['high']} high, "
                           f"{allocation['cheap']} independent cheap, coefficient {allocation['coefficient']:.4f}. "
                           f"Mean observed call-loop time was {np.mean([r['adaptive_seconds'] for r in probe['replications']]):.4f} s "
                           f"for the adaptive rule and {np.mean([r['exact_seconds'] for r in probe['replications']]):.4f} s for exact. "
                           "Both methods used the same leading field seeds and started with an empty field cache.")
    md.extend(["", *allocations, ""])
    probe=dev["trajectory_probe"]
    md.extend([f"The low-level quantum comparison used {probe['exact_calls']} coherent histories and "
               f"{probe['micro_draws']} Pauli paths per history. Conditional mean error: {probe['mean_error']:+.5f}; "
               f"empirical tail discrepancy: {probe['tail_error']:+.5f}. A trajectory mean is unbiased per field, "
               "but a nonlinear tail score of a finite trajectory average is not guaranteed unbiased.",
               "Threshold estimation used independent reference fields. Candidate and scenario selection use extrema "
               "of noisy scores and can introduce selection bias. The confirmatory evaluation independently scores "
               "the selected circuits on new histories across the declared scenarios.",
               "", "## VIII–XIII. Compiler, benchmarks, scaling and locked study", "",
               "| Baseline | Raw-start CVaR | Qiskit-start CVaR |", "|---|---:|---:|"])
    stats = locked["statistics"]
    for name,value in sorted(stats["mean_cvar"].items()):
        preoptimized = [x["cvar"] for row in locked["rows"] if row["initialization"] == "qiskit"
                        for x in row["outcomes"] if x["method"] == name]
        md.append(f"| {name} | {value:.6f} | {np.mean(preoptimized):.6f} |")
    ci, costs=stats["paired_interval"],stats["cost_interval"]
    raw = [r for r in locked["rows"] if r["initialization"] == "raw"]
    compiler = sum(sum(x["actual_calls"] for x in r["outcomes"]) for r in locked["rows"])
    evaluation = sum(r["evaluation_actual"] for r in locked["rows"])
    md.extend(["", "| Raw-start method | Mean online seconds with preparation | Candidates admitted | Selection calls | Discarded calls |",
               "|---|---:|---:|---:|---:|"])
    for name in sorted(stats["mean_cvar"]):
        methods = [next(out for out in row["outcomes"] if out["method"] == name) for row in raw]
        online = np.mean([out["seconds"] + (row["preparation_seconds"] if "admitted" in out else 0)
                          for row, out in zip(raw, methods, strict=True)])
        admitted = sum(out.get("admitted", 0) for out in methods) if "admitted" in methods[0] else "—"
        discarded = sum(out.get("discarded_calls", 0) for out in methods) if "discarded_calls" in methods[0] else "—"
        md.append(f"| {name} | {online:.4f} | {admitted} | {sum(out['actual_calls'] for out in methods)} | {discarded} |")
    passes_gain = ci[0] > .01
    passes_cost = ci[0] > -.01 and costs[1] < .8
    md.extend(["", f"Full-QSGT minus exact-beam CVaR was {stats['delta']:+.6f} "
               f"(paired 95% interval [{ci[0]:+.6f}, {ci[1]:+.6f}]). "
               f"The paired online cost ratio was {stats['cost_ratio']:.3f} "
               f"(95% interval [{costs[0]:.3f}, {costs[1]:.3f}]).",
               "The superiority threshold is +0.01. The efficiency condition needs a lower CVaR bound above −0.01 "
               "and an upper cost bound below 0.80. At this scale the tail sample size limits generalization.", "",
               f"Preregistered superiority criterion: {'met' if passes_gain else 'not met'}. "
               f"Preregistered efficiency with noninferiority: {'met' if passes_cost else 'not met'}. "
               f"Across both starts, observed selection and evaluation used {compiler:,} and {evaluation:,} reference calls. "
               f"The locked run took {locked['wall_seconds']:.1f} s and peaked at {locked['peak_working_set_mib']:.1f} MiB CPU working set.", "",
               "The 10–16-qubit local CNOT experiment used conditional fidelity means. "
               "It has no large-width confirmation of lower-tail fidelity. Calibration and circuit optimization overhead are "
               "included in the records; offline neural training is reported separately.", ""])
    for row in wide["rows"]:
        md.append(f"- {row['width']} qubits: {row['trial_count']} statevector paths, "
                  f"paired mean delta {row['paired_mean_delta']:+.5f}, SE {row['circuit_path_standard_error']:.5f}.")
    md.extend(["", "## XIV–XV. Figures, reproducibility and publication", "",
               "The figure atlas uses archived benchmarks and a replay of checkpoint attention. "
               "The capsule manuscript and Overleaf source accompany the research archive. "
               "The original study and V3 validation tags remain separate. "
               "See the traceability matrix for pending venue, broader baselines, and nonunitary and hardware scope.", ""])
    phase.write_text("\n".join(md),encoding="utf-8",newline="\n")
    destination=ROOT/"manuscript/full_qsgt"
    destination.mkdir(parents=True,exist_ok=True)
    macros = [f"\\newcommand{{\\LockedDelta}}{{{stats['delta']:+.6f}}}",
              f"\\newcommand{{\\LockedCI}}{{[{ci[0]:+.6f},{ci[1]:+.6f}]}}",
              f"\\newcommand{{\\CostRatio}}{{{stats['cost_ratio']:.3f}}}",
              f"\\newcommand{{\\CostCI}}{{[{costs[0]:.3f},{costs[1]:.3f}]}}",
              f"\\newcommand{{\\FullCVaR}}{{{stats['mean_cvar']['B13_full']:.6f}}}",
              f"\\newcommand{{\\ExactCVaR}}{{{stats['mean_cvar']['B14_exact_beam']:.6f}}}",
              f"\\newcommand{{\\ModelRuns}}{{{len(gpu['runs'])}}}",
              f"\\newcommand{{\\TrainLabels}}{{{data['splits']['train']['labels']:,}}}"]
    (destination/"measured.tex").write_text("\n".join(macros)+"\n",encoding="ascii",newline="\n")
    tex.extend([r"\bottomrule", r"\end{tabular}"])
    (destination/"model_table.tex").write_text("\n".join(tex)+"\n",encoding="ascii",newline="\n")


if __name__=="__main__":
    generate()
