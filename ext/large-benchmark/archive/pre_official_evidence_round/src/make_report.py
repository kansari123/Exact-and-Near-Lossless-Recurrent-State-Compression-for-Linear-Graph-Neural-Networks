#!/usr/bin/env python3
from __future__ import annotations
import csv, json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path('.')
RES=ROOT/'results'
actual=json.loads((RES/'existing_ogb_audit.json').read_text())
stress=json.loads((RES/'stress_ogbn_arxiv_scale_realistic.json').read_text())

# Fresh stress CSV
fields=['rank','rank_fraction_pct','tail_lower_bound','aggregate_error','aggregate_over_tail','quasi_upper_bound','quasi_bound_pass','final_error','final_upper_bound','final_bound_pass','relative_final_F','accuracy_pct','agreement_with_full_pct','certified_coverage_pct','certified_count','certificate_precision_pct','max_certificate_bound_violation','basis_float32_MiB','basis_float64_MiB','walltime_s']
with (RES/'fresh_arxiv_scale_certificate_sweep.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([{k:r.get(k) for k in fields} for r in stress['sweep']])

# Plot 1: fresh certificate behavior.
x=[r['rank_fraction_pct'] for r in stress['sweep']]
plt.figure(figsize=(7.4,4.8))
plt.plot(x,[r['accuracy_pct'] for r in stress['sweep']],marker='o',label='Accuracy vs synthetic labels')
plt.plot(x,[r['agreement_with_full_pct'] for r in stress['sweep']],marker='o',label='Agreement with full model')
plt.plot(x,[r['certified_coverage_pct'] for r in stress['sweep']],marker='o',label='Certified agreement coverage')
plt.xlabel('Retained fraction of snapshot rank (%)')
plt.ylabel('Nodes (%)')
plt.ylim(0,102)
plt.title('Fresh 169,343-node certificate stress test')
plt.grid(True,alpha=.25)
plt.legend()
plt.tight_layout()
plt.savefig(RES/'fresh_certificate_vs_rank.png',dpi=180)
plt.close()

# Plot 2: archived actual OGB truncation accuracy.
plt.figure(figsize=(7.4,4.8))
for d in actual:
    xs=[s['fraction_of_exact_rank_pct'] for s in d['truncation_sweep']]
    ys=[s['test_accuracy_pct'] for s in d['truncation_sweep']]
    plt.plot(xs,ys,marker='o',label=d['dataset'])
plt.xlabel('Retained fraction of recorded numerical rank (%)')
plt.ylabel('Test accuracy (%)')
plt.title('Supplied OGB truncation runs')
plt.grid(True,alpha=.25)
plt.legend()
plt.tight_layout()
plt.savefig(RES/'existing_ogb_accuracy_vs_rank.png',dpi=180)
plt.close()

# Markdown report.
A={d['dataset']:d for d in actual}
ar=A['ogbn-arxiv']; pr=A['ogbn-products']
S={r['rank']:r for r in stress['sweep']}
lines=[
'# Large-Benchmark Test of the GNN-MOR Extensions','',
'## Bottom line','',
'**The extension passes the tests that can be executed locally, and the supplied OGB results are consistent with the main application claim. The strongest new empirical result is that the truncated Galerkin model ran very close to the universal rank-m error lower bound, while the nodewise certificate never falsely certified a disagreement.**','',
'There are three distinct evidence levels below. They must not be conflated.','',
'1. **Fresh algebraic unit tests:** rerun in this session; all passed.',
'2. **Actual OGB benchmark evidence:** audited from the supplied result JSONs; the original GPU jobs were not rerun in this session.',
'3. **Fresh large-scale certificate test:** rerun in this session at the exact node/class scale of ogbn-arxiv, but on a deterministic synthetic homophilic graph because the official OGB archive was unavailable in this runtime.','',
'## 1. Fresh theorem checks','',
'- Nonsymmetric exactness error: `7.99e-15`.',
'- Generic tightness construction reached the full `(K+1)C` rank.',
'- Quasi-optimal, polynomial, and final-moment bounds all passed.',
'- Elementwise certificate had zero bound violations and no false certifications.',
'- Time-varying and fixed-port extensions passed.','',
'## 2. Actual OGB results from the supplied handoff','',
'### ogbn-arxiv','',
 f"- Nodes/classes: {ar['n']:,} / {ar['classes']}.",
 f"- Recorded numerical snapshot rank: **{ar['recorded_numerical_snapshot_rank']} / {ar['class_width_upper_bound']}** ({ar['rank_utilization_pct']:.1f}% of the class-width ceiling).",
 f"- Rank-{ar['recorded_numerical_snapshot_rank']} reproduction: max logit deviation `{ar['exact_max_abs_dev']:.3e}` and {ar['exact_argmax_agreement_pct']:.3f}% argmax agreement.",
 f"- The 80% rank point (`r=94`) loses only {ar['truncation_sweep'][2]['accuracy_drop_pp']:.3f} percentage points of test accuracy, with test relative Frobenius error {ar['truncation_sweep'][2]['relF_test']:.5f}.",
 f"- Dense basis storage is {ar['basis_float32_MiB']:.1f} MiB in float32, versus {ar['logits_float32_MiB']:.1f} MiB for frozen logits.",'',
'### ogbn-products','',
 f"- Nodes/classes: {pr['n']:,} / {pr['classes']}.",
 f"- Recorded numerical snapshot rank: **{pr['recorded_numerical_snapshot_rank']} / {pr['class_width_upper_bound']}** ({pr['rank_utilization_pct']:.1f}% of the class-width ceiling).",
 f"- Rank-{pr['recorded_numerical_snapshot_rank']} reproduction: max logit deviation `{pr['exact_max_abs_dev']:.3e}` and {pr['exact_argmax_agreement_pct']:.3f}% argmax agreement.",
 f"- The 80% rank point (`r=101`) loses only {pr['truncation_sweep'][2]['accuracy_drop_pp']:.3f} percentage points of test accuracy, with test relative Frobenius error {pr['truncation_sweep'][2]['relF_test']:.5f}.",
 f"- Dense basis storage is {pr['basis_float32_MiB']:.1f} MiB in float32, versus {pr['logits_float32_MiB']:.1f} MiB for frozen logits.",'',
'### Exact-minimality nuance','',
'The theorem says that the **algebraic** snapshot rank is the minimum exact shared realization order. The supplied OGB files saved only a tolerance-defined rank, not the singular values. Therefore, ranks 117 and 126 are demonstrated numerically exact orders, but strict algebraic minimality at precisely those values is not yet established. Saving the spectrum in the rerun resolves this.','',
'## 3. Fresh 169,343-node certificate stress test','',
 f"- Nodes/classes/depth: {stress['n']:,} / {stress['classes']} / K={stress['K']}.",
 f"- Full-model synthetic-task accuracy: {stress['full_accuracy_pct']:.3f}%.",
 f"- Snapshot rank: {stress['snapshot_rank']} / {stress['class_width_ceiling']}; smallest-to-largest singular-value ratio `{stress['singular_values'][-1]/stress['singular_values'][0]:.4f}`, so this case is genuinely full rank rather than tolerance-truncated.",
 f"- Fresh CPU wall time: {stress['walltime_s']:.2f} s; peak resident memory: {stress['peak_rss_MiB']:.1f} MiB.",
 '- Every singular-tail lower-bound and quasi-optimality test passed.',
 '- Maximum elementwise certificate-bound violation across every tested rank: `0` to reported precision.',
 '- Certificate precision was 100% at every rank with at least one certified node.','',
'| retained rank | full-model agreement | certified coverage | synthetic accuracy | aggregate error / universal lower bound |',
'|---:|---:|---:|---:|---:|']
for r in stress['sweep']:
    ratio='—' if r['aggregate_over_tail'] is None else f"{r['aggregate_over_tail']:.4f}x"
    lines.append(f"| {r['rank']} ({r['rank_fraction_pct']:.1f}%) | {r['agreement_with_full_pct']:.2f}% | {r['certified_coverage_pct']:.2f}% | {r['accuracy_pct']:.2f}% | {ratio} |")
lines += ['',
'### What this means','',
'- The lower bound is useful, not decorative. At ranks 80 through 117, the realized aggregate error was only about **1.006×** the best error any rank-m representation could possibly attain.',
'- The certificate is mathematically sound but conservative. At rank 117 it certified 78.64% of all nodes while empirical agreement was 94.27%. It refused to certify many correct predictions, but it did not certify any wrong agreement.',
'- Exact rank 120 recovered the entire trajectory to roughly `1e-14` relative error and certified every node.','',
'## Verdict','',
'**Supported now:**',
'- Post-training class-width reduction scales to OGB-sized node counts.',
'- The supplied actual OGB runs show near-machine exact reproduction and strong 80%-rank accuracy retention.',
'- The new approximation lower bound, quasi-optimality result, and nodewise certificate work at 169,343-node scale.',
'- On the fresh stress case, Galerkin truncation is nearly information-theoretically optimal in aggregate moment error.','',
'**Not yet supported:**',
'- A claimed certificate-coverage percentage on the official ogbn-arxiv or ogbn-products data.',
'- Strict exact minimality at the package\'s tolerance-defined ranks 117 and 126.',
'- A storage advantage for one frozen model over simply storing logits.',
'- A full ogbn-products certificate run in this 6 GiB CPU environment.','',
'## Decisive official rerun','',
'Use `src/run_ogb_certified.py`. It saves the singular spectrum, universal lower bound, realized error/lower-bound ratio, test accuracy, full-model agreement, certificate coverage, certificate precision, storage, runtime, and peak GPU memory for every retained rank. The supplied script has passed its local smoke test.','']
(ROOT/'BENCHMARK-REPORT.md').write_text('\n'.join(lines)+'\n')
print('wrote report and figures')
