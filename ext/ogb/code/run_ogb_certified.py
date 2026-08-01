#!/usr/bin/env python3
"""Certified post-training GNN-MOR benchmark for OGB node datasets.

Run examples:
  python run_ogb_certified.py --dataset smoke --output smoke.json
  python run_ogb_certified.py --dataset ogbn-arxiv --output arxiv_certified.json
  python run_ogb_certified.py --dataset ogbn-products --output products_certified.json

The OGB modes require `pip install ogb` and substantial RAM/GPU memory. The
pipeline matches the supplied handoff: symmetric normalized adjacency with
self-loops, K=2 SGC, deterministic L-BFGS softmax, float64 reduction.
"""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
import torch

SEED=434343
K=2
RANK_TOL=1e-10
WD=1e-4
MAXITER=300
DT=torch.float64

def build_a_hat(edge_index,n):
    A=sp.coo_matrix((np.ones(edge_index.shape[1]),(edge_index[0],edge_index[1])),shape=(n,n)).tocsr()
    A=A+A.T; A.data[:]=1.0; A.setdiag(0); A.eliminate_zeros(); A=A+sp.eye(n,format='csr')
    d=np.asarray(A.sum(axis=1)).ravel(); di=1.0/np.sqrt(d)
    return sp.csr_matrix(sp.diags(di)@A@sp.diags(di))

def smoke_data(n=5000,C=8,dfeat=32):
    rng=np.random.default_rng(SEED)
    y=np.arange(n,dtype=np.int64)%C; rng.shuffle(y)
    rows=[]; cols=[]
    groups=[np.flatnonzero(y==c) for c in range(C)]
    for g in groups:
        for off in (1,2):
            dst=np.roll(g,-off); rows += [g,dst]; cols += [dst,g]
    src=np.arange(n); dst=rng.permutation(n); rows += [src,dst]; cols += [dst,src]
    ei=np.vstack([np.concatenate(rows),np.concatenate(cols)])
    centers=rng.normal(size=(C,dfeat))
    X=centers[y]+0.8*rng.normal(size=(n,dfeat))
    perm=rng.permutation(n); nt=max(20,C*20); nv=max(100,n//10)
    itr=np.sort(perm[:nt]); iva=np.sort(perm[nt:nt+nv]); ite=np.sort(perm[nt+nv:])
    return n,C,X,y,ei,itr,iva,ite

def load_data(name):
    if name=='smoke': return smoke_data()
    from ogb.nodeproppred import NodePropPredDataset
    ds=NodePropPredDataset(name=name)
    graph,labels=ds[0]; split=ds.get_idx_split()
    n=int(graph['num_nodes']); y=labels.reshape(-1).astype(np.int64)
    X=np.asarray(graph['node_feat'],dtype=np.float64)
    C=int(y.max()+1)
    return n,C,X,y,graph['edge_index'],np.asarray(split['train']),np.asarray(split['valid']),np.asarray(split['test'])

def train_softmax_np(F,y,idx,C,wd=WD,maxiter=MAXITER):
    Ftr=np.asarray(F[idx],dtype=np.float64)
    scale=float(np.sqrt((Ftr**2).mean())) or 1.0; Ftr=Ftr/scale
    m,d=Ftr.shape; yl=y[idx]
    Yoh=np.zeros((m,C)); Yoh[np.arange(m),yl]=1
    def obj(w):
        W=w.reshape(d,C); Z=Ftr@W; Z-=Z.max(axis=1,keepdims=True)
        E=np.exp(Z); P=E/E.sum(axis=1,keepdims=True)
        loss=-np.log(P[np.arange(m),yl]+1e-300).mean()+0.5*wd*np.sum(W*W)
        G=Ftr.T@(P-Yoh)/m+wd*W
        return loss,G.ravel()
    start = time.perf_counter()
    res=minimize(obj,np.zeros(d*C),jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-15,'gtol':1e-10})
    metadata = {
      'success': bool(res.success),
      'status': int(res.status),
      'message': str(res.message),
      'iterations': int(res.nit),
      'function_calls': int(res.nfev),
      'final_objective': float(res.fun),
      'feature_rms_scale': scale,
      'walltime_s': time.perf_counter()-start,
    }
    if not res.success: print('WARNING optimizer:',res.message,flush=True)
    return res.x.reshape(d,C)/scale, metadata

def hfactor(rho=1.0,K=2):
    H=np.zeros((K+1,K+1))
    for i in range(K+1):
        for j in range(i+1): H[i,j]=rho**(i-j)
    return float(np.linalg.norm(H,2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',choices=['smoke','ogbn-arxiv','ogbn-products'],default='smoke')
    ap.add_argument('--output',required=True)
    ap.add_argument('--device',default=None)
    ap.add_argument('--fractions',type=float,nargs='*',default=[.25,.5,.67,.8,.9,.975,1.0])
    args=ap.parse_args()
    np.random.seed(SEED); torch.manual_seed(SEED); torch.use_deterministic_algorithms(True,warn_only=True)
    dev=torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    n,C,X,y,ei,itr,iva,ite=load_data(args.dataset)
    A=build_a_hat(ei,n)
    A_t=torch.sparse_csr_tensor(torch.from_numpy(A.indptr).long(),torch.from_numpy(A.indices).long(),torch.from_numpy(A.data),size=(n,n),dtype=DT,device=dev)
    def spmm(M): return torch.matmul(A_t,M)
    X_t=torch.from_numpy(X).to(dev,DT)
    P=X_t
    for _ in range(K): P=spmm(P)
    W,optimizer=train_softmax_np(P.detach().cpu().numpy(),y,itr,C)
    W_t=torch.from_numpy(W).to(dev,DT)
    Lfull=P@W_t
    Z0=X_t@W_t
    M0=Z0; M1=spmm(M0); M2=spmm(M1)
    Kmat=torch.cat([M0,M1,M2],dim=1)
    U,s,_=torch.linalg.svd(Kmat,full_matrices=False)
    rank=int((s>RANK_TOL*s[0]).sum().item())
    full_pred=Lfull.argmax(1)
    y_t=torch.from_numpy(y).to(dev)
    def acc(idx,L):
        ii=torch.from_numpy(np.asarray(idx)).to(dev); return float((L[ii].argmax(1)==y_t[ii]).double().mean().item())
    out={
      'dataset':args.dataset,'n':n,'classes':C,'K':K,'rank':rank,'class_width_ceiling':(K+1)*C,
      'rank_utilization_pct':100*rank/((K+1)*C),'singular_values':s.detach().cpu().tolist(),
      'full_accuracy':{'train':acc(itr,Lfull),'valid':acc(iva,Lfull),'test':acc(ite,Lfull)},
      'horizon_quasi_factor_rho1':hfactor(1.0,K),'sweep':[],'seed':SEED,
      'device':str(dev),'gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else None,
      'dtype':'float64','fresh_execution':True,'optimizer':optimizer,
    }
    ranks=sorted(set(max(1,min(rank,int(math.ceil(f*rank)))) for f in args.fractions))
    full_norm=torch.linalg.norm(Lfull)
    for m in ranks:
        ts=time.perf_counter(); Q=U[:,:m]
        AQ=spmm(Q); T=Q.T@AQ; E=Q.T@Z0
        X0=E; X1=T@X0; X2=T@X1
        H0=Q@X0; H1=Q@X1; H2=Q@X2
        R0=spmm(H0)-H1; R1=spmm(H1)-H2
        B=torch.abs(Z0-H0); B=spmm(B)+torch.abs(R0); B=spmm(B)+torch.abs(R1)
        true_abs=torch.abs(M2-H2)
        violation=float(torch.clamp((true_abs-B).max(),min=0).item())
        pred=H2.argmax(1)
        rows=torch.arange(n,device=dev)
        lower=H2[rows,pred]-B[rows,pred]
        upper=H2+B; upper[rows,pred]=-torch.inf
        cert=lower>upper.max(1).values
        cert_n=int(cert.sum().item())
        cert_precision=float((pred[cert]==full_pred[cert]).double().mean().item()) if cert_n else 1.0
        agreement=float((pred==full_pred).double().mean().item())
        agg=torch.sqrt(sum(torch.linalg.norm(F-H)**2 for F,H in ((M0,H0),(M1,H1),(M2,H2))))
        final=torch.linalg.norm(M2-H2); tau=torch.linalg.norm(s[m:])
        tau_f=float(tau.item()); agg_f=float(agg.item()); final_f=float(final.item())
        hf=out['horizon_quasi_factor_rho1']
        aggregate_upper=hf*tau_f; final_upper=math.sqrt(K+1)*tau_f
        aggregate_strict=bool(agg_f<=aggregate_upper); final_strict=bool(final_f<=final_upper)
        aggregate_roundoff=bool(agg_f<=aggregate_upper+2e-7*max(1,agg_f,float(torch.linalg.norm(Kmat).item())))
        final_roundoff=bool(final_f<=final_upper+2e-7*max(1,final_f,float(full_norm.item())))
        full_numerical_rank=bool(m==rank)
        rec={
          'rank':m,'rank_fraction_pct':100*m/rank,
          'tail_lower_bound':tau_f,'aggregate_error':agg_f,
          'aggregate_over_tail':None if full_numerical_rank or tau_f==0 else agg_f/tau_f,
          'quasi_upper_bound':aggregate_upper,'quasi_bound_pass':aggregate_strict,
          'quasi_bound_pass_with_recorded_roundoff_tolerance':aggregate_roundoff,
          'final_error':final_f,'final_upper_bound':final_upper,
          'final_bound_pass':final_strict,
          'final_bound_pass_with_recorded_roundoff_tolerance':final_roundoff,
          'theorem_bound_check_included':not full_numerical_rank,
          'bound_check_status':('full tolerance-defined rank: excluded from theorem-bound validation' if full_numerical_rank else ('strict stored-value inequalities pass' if aggregate_strict and final_strict else 'strict stored-value inequality failure')),
          'relative_final_F':final_f/float(torch.linalg.norm(M2).item()),
          'accuracy':{'train':acc(itr,H2),'valid':acc(iva,H2),'test':acc(ite,H2)},
          'agreement_with_full_pct':100*agreement,
          'certified_coverage_pct':100*float(cert.double().mean().item()),
          'certified_count':cert_n,'certificate_precision_pct':100*cert_precision,
          'max_certificate_bound_violation':violation,
          'basis_float32_MiB':(n*m+m*m+m*C)*4/(1024**2),
          'basis_float64_MiB':(n*m+m*m+m*C)*8/(1024**2),
          'rank_walltime_s':time.perf_counter()-ts,
        }
        out['sweep'].append(rec); print(json.dumps(rec),flush=True)
        del Q,AQ,T,E,X0,X1,X2,H0,H1,H2,R0,R1,B,true_abs,pred,upper,cert
        if dev.type=='cuda': torch.cuda.empty_cache()
    out['walltime_s']=time.perf_counter()-t0
    out['peak_gpu_MiB']=torch.cuda.max_memory_allocated()/1024**2 if dev.type=='cuda' else None
    Path(args.output).write_text(json.dumps(out,indent=2))
    print('WROTE',args.output,flush=True)
if __name__=='__main__': main()
