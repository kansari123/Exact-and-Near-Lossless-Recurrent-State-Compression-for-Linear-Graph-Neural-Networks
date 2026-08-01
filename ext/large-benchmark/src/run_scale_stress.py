#!/usr/bin/env python3
"""Fresh OGB-scale stress test for GNN-MOR minimality/truncation certificates.

This uses a deterministic homophilic sparse graph with the same node/class scale
as a requested benchmark. It is NOT a substitute for the OGB dataset;
it tests numerical scaling and all new theorem/certificate metrics in a runtime
where the dataset archive is unavailable.
"""
from __future__ import annotations
import argparse, json, os, resource, time
from pathlib import Path
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

SEED=434343
K=2

def rss_mib():
    # Linux returns KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0

def timer(): return time.perf_counter()

def make_graph(n:int,C:int,within_offsets:int=3,cross_edges_per_node:int=1,seed:int=SEED):
    rng=np.random.default_rng(seed)
    y=np.arange(n,dtype=np.int32)%C
    rng.shuffle(y)
    groups=[np.flatnonzero(y==c).astype(np.int64) for c in range(C)]
    rows=[]; cols=[]
    for g in groups:
        for off in range(1,within_offsets+1):
            d=np.roll(g,-off)
            rows += [g,d]
            cols += [d,g]
    src=np.arange(n,dtype=np.int64)
    for _ in range(cross_edges_per_node):
        dst=rng.permutation(n).astype(np.int64)
        rows += [src,dst]
        cols += [dst,src]
    rows.append(src); cols.append(src)
    rr=np.concatenate(rows); cc=np.concatenate(cols)
    A=sp.coo_matrix((np.ones(rr.size,dtype=np.float64),(rr,cc)),shape=(n,n)).tocsr()
    A.sum_duplicates(); A.data[:]=1.0
    deg=np.asarray(A.sum(axis=1)).ravel()
    di=1.0/np.sqrt(deg)
    A=sp.diags(di,format='csr')@A@sp.diags(di,format='csr')
    A.sort_indices()
    return A,y

def make_scores(y:np.ndarray,C:int,signal:float,noise:float,seed:int=SEED+1):
    rng=np.random.default_rng(seed)
    Z=rng.normal(0.0,noise,size=(len(y),C)).astype(np.float64)
    Z[np.arange(len(y)),y]+=signal
    # Add small class-correlated secondary structure without changing labels.
    Z[np.arange(len(y)),(y+1)%C]+=0.12*signal
    return Z

def tall_svd_from_gram(M:np.ndarray):
    G=M.T@M
    vals,V=la.eigh(G,check_finite=False,driver='evd')
    order=np.argsort(vals)[::-1]
    vals=np.maximum(vals[order],0.0); V=V[:,order]
    s=np.sqrt(vals)
    nz=s>max(1e-14,1e-12*s[0])
    U=np.zeros((M.shape[0],len(s)),dtype=np.float64)
    U[:,nz]=(M@V[:,nz])/s[nz]
    # Normalize individually to remove accumulated Gram roundoff.
    norms=np.linalg.norm(U[:,nz],axis=0)
    U[:,nz]/=norms
    s[nz]*=norms
    return U,s,V

def hfactor(rho=1.0,K=2):
    H=np.zeros((K+1,K+1))
    for i in range(K+1):
        for j in range(i+1): H[i,j]=rho**(i-j)
    return float(np.linalg.norm(H,2))

def cert_metrics(A,Q,Z,full,y,s,m):
    n,C=Z.shape
    AQ=A@Q
    T=Q.T@AQ
    E=Q.T@Z
    X0=E
    X1=T@X0
    X2=T@X1
    M0=Q@X0; M1=Q@X1; M2=Q@X2
    # Residual certificate.
    R0=A@M0-M1
    R1=A@M1-M2
    B=np.abs(Z-M0)
    B=A@B+np.abs(R0)
    B=A@B+np.abs(R1)
    true_abs=np.abs(full[2]-M2)
    max_violation=float(np.max(true_abs-B))

    pred=M2.argmax(axis=1); full_pred=full[2].argmax(axis=1)
    win=M2[np.arange(n),pred]
    bw=B[np.arange(n),pred]
    upper=M2+B
    upper[np.arange(n),pred]=-np.inf
    certified=(win-bw)>upper.max(axis=1)
    cert_count=int(certified.sum())
    cert_precision=float(np.mean(pred[certified]==full_pred[certified])) if cert_count else 1.0

    agg=float(np.sqrt(sum(np.linalg.norm(full[k]-M,'fro')**2 for k,M in enumerate((M0,M1,M2)))))
    final=float(np.linalg.norm(full[2]-M2,'fro'))
    tau=float(np.sqrt(np.sum(s[m:]**2)))
    hf=hfactor(1.0,K)
    final_factor=np.sqrt(K+1)
    rec={
      'rank':int(m),
      'rank_fraction_pct':100*m/int(np.sum(s>1e-10*s[0])),
      'tail_lower_bound':tau,
      'aggregate_error':agg,
      'aggregate_over_tail':None if tau==0 else agg/tau,
      'quasi_upper_bound':hf*tau,
      'quasi_bound_pass':bool(agg <= hf*tau + 2e-7*max(1.0,agg)) if tau>0 else bool(agg<2e-7*np.linalg.norm(np.hstack(full))),
      'final_error':final,
      'final_upper_bound':final_factor*tau,
      'final_bound_pass':bool(final <= final_factor*tau + 2e-7*max(1.0,final)) if tau>0 else bool(final<2e-7*np.linalg.norm(full[2])),
      'relative_final_F':float(final/np.linalg.norm(full[2],'fro')),
      'accuracy_pct':100*float(np.mean(pred==y)),
      'agreement_with_full_pct':100*float(np.mean(pred==full_pred)),
      'certified_coverage_pct':100*float(np.mean(certified)),
      'certified_count':cert_count,
      'certificate_precision_pct':100*cert_precision,
      'max_certificate_bound_violation':max(0.0,max_violation),
      'basis_float32_MiB':(n*m+m*m+m*C)*4/(1024**2),
      'basis_float64_MiB':(n*m+m*m+m*C)*8/(1024**2),
    }
    return rec

def run(args):
    t0=timer(); stages={}
    ta=timer(); A,y=make_graph(args.n,args.classes,args.within_offsets,args.cross_edges,args.seed); stages['graph_s']=timer()-ta
    ta=timer(); Z=make_scores(y,args.classes,args.signal,args.noise,args.seed+1); stages['scores_s']=timer()-ta
    ta=timer(); M0=Z; M1=A@M0; M2=A@M1; full=[M0,M1,M2]; Kmat=np.hstack(full); stages['moments_s']=timer()-ta
    full_pred=M2.argmax(axis=1); full_acc=float(np.mean(full_pred==y))
    ta=timer(); U,s,_=tall_svd_from_gram(Kmat); stages['svd_s']=timer()-ta
    rank=int(np.sum(s>args.rank_tol*s[0]))
    requested=args.ranks or [max(args.classes,rank//3),rank//2,int(np.ceil(.8*rank)),int(np.ceil(.9*rank)),rank]
    ranks=sorted(set(max(1,min(rank,int(r))) for r in requested))
    sweep=[]
    for m in ranks:
        ta=timer(); rec=cert_metrics(A,U[:,:m],Z,full,y,s,m); rec['walltime_s']=timer()-ta; rec['peak_rss_MiB_after']=rss_mib(); sweep.append(rec)
        print(json.dumps({'rank_done':m,'coverage':rec['certified_coverage_pct'],'agreement':rec['agreement_with_full_pct'],'relF':rec['relative_final_F'],'rss_MiB':rec['peak_rss_MiB_after']}),flush=True)
    out={
      'kind':'fresh_synthetic_ogb_scale_stress_test',
      'not_official_dataset':True,
      'n':args.n,'classes':args.classes,'K':K,
      'graph':{'within_offsets':args.within_offsets,'cross_edges_per_node':args.cross_edges,'nnz':int(A.nnz),'homophilic_construct':True},
      'score_signal':args.signal,'score_noise':args.noise,
      'full_accuracy_pct':100*full_acc,
      'snapshot_rank':rank,
      'class_width_ceiling':(K+1)*args.classes,
      'rank_utilization_pct':100*rank/((K+1)*args.classes),
      'singular_values':s.tolist(),
      'horizon_quasi_factor_rho1':hfactor(1.0,K),
      'sweep':sweep,
      'stage_times_s':stages,
      'walltime_s':timer()-t0,
      'peak_rss_MiB':rss_mib(),
      'seed':args.seed,
      'numpy':np.__version__,
      'scipy':__import__('scipy').__version__,
    }
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--n',type=int,default=169343)
    ap.add_argument('--classes',type=int,default=40)
    ap.add_argument('--within-offsets',type=int,default=3)
    ap.add_argument('--cross-edges',type=int,default=1)
    ap.add_argument('--signal',type=float,default=3.0)
    ap.add_argument('--noise',type=float,default=0.45)
    ap.add_argument('--rank-tol',type=float,default=1e-10)
    ap.add_argument('--ranks',type=int,nargs='*')
    ap.add_argument('--seed',type=int,default=SEED)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    out=run(args)
    Path(args.output).write_text(json.dumps(out,indent=2))
    print('WROTE',args.output,'walltime_s',out['walltime_s'],'peak_MiB',out['peak_rss_MiB'])
if __name__=='__main__': main()
