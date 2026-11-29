"""Conformal calibration with DISJOINT calibration proteins (answers the circularity concern).
For every outer fold the training proteins are split into proper-training and calibration proteins.
Base learners + meta-learner are fitted on proper-training proteins only; isotonic calibration, the decision
threshold and all conformal quantiles use the calibration proteins only; every metric is measured on the outer held-out proteins."""
import argparse, math, time, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.isotonic import IsotonicRegression
from afdbvp.models import base_models, GroupStack, _mcc
BANDS=[-1,50,70,90,1001]; BNAMES=['<50','50-70','70-90','>=90']
def band(pl): return pd.cut(pl,BANDS,labels=BNAMES,right=False).astype(str)   # [0,50) [50,70) [70,90) [90,100]
def qhat(s,alpha):
    n=len(s)
    if n<10: return np.inf
    k=math.ceil((n+1)*(1-alpha)); return np.inf if k>n else np.sort(s)[k-1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/features.csv.gz'); ap.add_argument('--out',default='results')
    ap.add_argument('--repeats',type=int,default=3); ap.add_argument('--n_est',type=int,default=300); ap.add_argument('--alpha',type=float,default=0.10)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    df=pd.read_csv(a.data).reset_index(drop=True)
    cols=[c for c in df.columns if c.startswith(('conf_','geo_','graph_','sub_','prot_'))]; cols=[c for c in cols if df[c].nunique(dropna=True)>1]
    X=df[cols].values.astype(float); y=df.y.values.astype(int); g=df.acc.values; pl=df.conf_plddt.values; bd=band(pl)
    rows=[]; t0=time.time()
    for r in range(a.repeats):
        outer=StratifiedGroupKFold(5,shuffle=True,random_state=100+r)
        for k,(tr,te) in enumerate(outer.split(X,y,g)):
            inner=StratifiedGroupKFold(4,shuffle=True,random_state=200+r*10+k)
            pt,cal=next(iter(inner.split(X[tr],y[tr],g[tr]))); pt,cal=tr[pt],tr[cal]       # proper-train / calibration proteins
            assert not (set(g[pt])&set(g[cal])) and not (set(g[tr])&set(g[te]))
            ms=base_models(seed=r*10+k)
            for nm,pn in [('RF','randomforestclassifier'),('ET','extratreesclassifier')]: ms[nm].set_params(**{pn+'__n_estimators':a.n_est})
            st=GroupStack(ms,n_inner=5,seed=r*10+k).fit(X[pt],y[pt],g[pt])
            sc={'stack':(st.predict_raw(X[cal]),st.predict_raw(X[te])),'ET':(st.fitted_['ET'].predict_proba(X[cal])[:,1],st.fitted_['ET'].predict_proba(X[te])[:,1])}
            rec=pd.DataFrame({'variant_id':df.variant_id.values[te],'acc':g[te],'y':y[te],'repeat':r,'fold':k,'plddt':pl[te],'band':bd[te]})
            for name,(pc,pt_) in sc.items():
                iso=IsotonicRegression(y_min=0,y_max=1,out_of_bounds='clip').fit(pc,y[cal])
                cc=np.clip(iso.predict(pc),1e-3,1-1e-3); tt=np.clip(iso.predict(pt_),1e-3,1-1e-3)
                grid=np.linspace(.05,.95,91); thr=float(grid[int(np.argmax([_mcc(y[cal],(cc>=t).astype(int)) for t in grid]))])
                rec['p_'+name+'_raw']=pt_; rec['p_'+name]=tt; rec['thr_'+name]=thr
                # Conformal sets use the continuous RAW score (no isotonic plateaus => no tied scores); the isotonic-calibrated score is also kept (suffix c).
                for tag,(ps_cal,ps_te) in {'':(pc,pt_),'c':(cc,tt)}.items():
                    qa={c:qhat((1-ps_cal[y[cal]==1]) if c==1 else ps_cal[y[cal]==0],a.alpha) for c in (0,1)}
                    qb={(c,b):qhat(((1-ps_cal) if c==1 else ps_cal)[(y[cal]==c)&(bd[cal]==b)],a.alpha) for c in (0,1) for b in BNAMES}
                    rec[f'in1{tag}_{name}_class']=(1-ps_te)<=qa[1]; rec[f'in0{tag}_{name}_class']=ps_te<=qa[0]
                    rec[f'in1{tag}_{name}_band']=[(1-p)<=qb[(1,b)] for p,b in zip(ps_te,bd[te])]; rec[f'in0{tag}_{name}_band']=[p<=qb[(0,b)] for p,b in zip(ps_te,bd[te])]
            rows.append(rec); print(f'repeat {r} fold {k} done {time.time()-t0:.0f}s',flush=True)
            pd.concat(rows).to_csv(os.path.join(a.out,'clean_predictions.csv'),index=False)
if __name__=='__main__': main()
