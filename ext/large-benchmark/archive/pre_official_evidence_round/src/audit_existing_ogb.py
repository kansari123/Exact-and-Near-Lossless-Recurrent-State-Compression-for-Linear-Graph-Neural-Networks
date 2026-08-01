#!/usr/bin/env python3
from __future__ import annotations
import csv, json, math
from pathlib import Path

K=2
ROOT=Path('gnn_mor_work/results')
OUT=Path('results')
OUT.mkdir(parents=True, exist_ok=True)

def mib(x): return x/(1024**2)
def gib(x): return x/(1024**3)

rows=[]
full=[]
for p in sorted(ROOT.glob('gnn_mor_ogbn_*_result.json')):
    d=json.loads(p.read_text())
    n=int(d['n']); C=int(d['classes']); r=int(d['s1']['rank']); pmax=(K+1)*C
    rec={
      'dataset':d['name'],'n':n,'classes':C,'K':K,
      'recorded_numerical_snapshot_rank':r,
      'strict_exact_minimal_order_verified':False,
      'verification_gap':'singular values/tail were not saved; discarded directions may be tiny rather than algebraically zero',
      'class_width_upper_bound':pmax,
      'rank_utilization_pct':100*r/pmax,
      'exact_max_abs_dev':d['s1']['max_abs_dev'],
      'exact_argmax_agreement_pct':100*d['s1']['agreement'],
      'reported_n_over_r':d['s1']['compression'],
      'full_test_accuracy_pct':100*d['sgc']['test'],
      'basis_float32_MiB':mib((n*r+r*r+r*C)*4),
      'basis_float64_MiB':mib((n*r+r*r+r*C)*8),
      'logits_float32_MiB':mib(n*C*4),
      'logits_float64_MiB':mib(n*C*8),
      'moment_table_float32_MiB':mib(n*pmax*4),
      'moment_table_float64_MiB':mib(n*pmax*8),
      'basis_to_logits_ratio':(n*r+r*r+r*C)/(n*C),
      'basis_to_moment_table_ratio':(n*r+r*r+r*C)/(n*pmax),
      'walltime_s_reported':d.get('walltime_s'),
      'device_reported':d.get('meta',{}).get('gpu',d.get('meta',{}).get('device')),
      'dtype_reported':d.get('meta',{}).get('dtype'),
      'fresh_execution_this_session':False,
    }
    sweeps=[]
    for s in d['s2']['sweep']:
      ss={
        'r':int(s['r']),
        'fraction_of_exact_rank_pct':100*int(s['r'])/r,
        'test_accuracy_pct':100*s['test_acc'],
        'accuracy_drop_pp':100*(d['sgc']['test']-s['test_acc']),
        'relF_test':s['relF_test'],
      }
      sweeps.append(ss)
      rows.append({'dataset':d['name'],**ss})
    rec['truncation_sweep']=sweeps
    full.append(rec)

(OUT/'existing_ogb_audit.json').write_text(json.dumps(full,indent=2))
with (OUT/'existing_ogb_truncation.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

lines=['# Audit of the Existing OGB Runs','',
       'These are deterministic calculations from the result JSON files in the supplied handoff. The OGB jobs themselves were executed previously, not rerun in this session.','']
for x in full:
    lines += [f"## {x['dataset']}", '',
      f"- Nodes/classes: {x['n']:,} / {x['classes']}.",
      f"- Recorded snapshot rank: **{x['recorded_numerical_snapshot_rank']}** out of the class-width ceiling {x['class_width_upper_bound']} ({x['rank_utilization_pct']:.1f}%).",
      f"- The rank-{x['recorded_numerical_snapshot_rank']} basis reproduces the recorded model to near-machine precision. Strict algebraic minimality at that exact order is **not yet verified**, because the singular values below the package's 1e-10 cutoff were not saved.",
      f"- Recorded exactness: max logit error {x['exact_max_abs_dev']:.3e}; argmax agreement {x['exact_argmax_agreement_pct']:.3f}%.",
      f"- Dense exact basis storage: {x['basis_float32_MiB']:.1f} MiB in float32 or {x['basis_float64_MiB']:.1f} MiB in float64.",
      f"- Frozen-logit baseline: {x['logits_float32_MiB']:.1f} MiB in float32; the basis is {x['basis_to_logits_ratio']:.2f}x larger.",
      f"- Full 3-moment table: {x['moment_table_float32_MiB']:.1f} MiB in float32; the basis is {x['basis_to_moment_table_ratio']:.3f}x its size.",
      '', '| rank | exact-rank fraction | test accuracy | drop from full | test relF |',
      '|---:|---:|---:|---:|---:|']
    for s in x['truncation_sweep']:
        lines.append(f"| {s['r']} | {s['fraction_of_exact_rank_pct']:.1f}% | {s['test_accuracy_pct']:.3f}% | {s['accuracy_drop_pp']:.3f} pp | {s['relF_test']:.5f} |")
    lines.append('')
lines += ['## Immediate interpretation','',
          '- The recorded numerical order is near the generic class-width ceiling on both datasets, so there is little additional numerically exact rank compression beyond replacing feature width by class width.',
          '- The 80% rank truncations preserve test accuracy closely in the recorded runs, but the new singular-tail lower bound and nodewise certificates cannot be reconstructed from these JSONs because singular values, bases, and logits were not saved.',
          '- The reported `n/r` number is a state-dimension ratio, not an end-to-end storage ratio. A frozen-logit table is smaller than the dense basis for one fixed model.']
(OUT/'existing_ogb_audit.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(full,indent=2))
