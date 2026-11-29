"""Summarise one replicate (one protein-sampling seed) from the disjoint-calibration predictions.
Usage: python 07_replicate_summary.py --preds results_s1/clean_predictions.csv --out results_s1/replicate_summary.json"""
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
BN=['<50','50-70','70-90','>=90']
def strat_auc(y,s,dec):
    num=den=0.0
    for d in np.unique(dec):
        m=dec==d; yy=y[m]; n1=int(yy.sum()); n0=int(len(yy)-n1)
        if n1>=3 and n0>=3: w=n1*n0; num+=w*roc_auc_score(yy,s[m]); den+=w
    return num/den
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--preds',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
    C=pd.read_csv(a.preds); R={'n_variants':int(C.variant_id.nunique()),'n_proteins':int(C.acc.nunique())}
    A=C.groupby('variant_id').agg(y=('y','first'),pl=('plddt','first'),ps=('p_stack_raw','mean'),pe=('p_ET_raw','mean')).reset_index()
    y=A.y.values; pl=A.pl.values; dec=pd.qcut(pl,10,labels=False,duplicates='drop').astype(int)
    R['prevalence']=float(y.mean())
    for nm,s in [('pLDDT',pl),('Stack',A.ps.values),('ExtraTrees',A.pe.values)]:
        R[nm]={'auroc':float(roc_auc_score(y,s)),'matched_auroc':float(strat_auc(y,s,dec))}
    R['spearman_stack_vs_plddt']=float(spearmanr(A.ps.values,pl)[0])
    for nm in ['stack','ET']:
        out={}
        for meth in ['class','band']:
            res={}
            for b in BN+['All']:
                pa,be,mg,sg=[],[],[],[]
                for r,s in C.groupby('repeat'):
                    i1=s[f'in1_{nm}_{meth}'].values; i0=s[f'in0_{nm}_{meth}'].values; yy=s.y.values; ok=np.where(yy==1,i1,i0)
                    m=(s.band==b).values if b!='All' else np.ones(len(s),bool)
                    if (m&(yy==1)).sum(): pa.append(ok[m&(yy==1)].mean())
                    if (m&(yy==0)).sum(): be.append(ok[m&(yy==0)].mean())
                    mg.append(ok[m].mean()); sg.append((i0^i1)[m].mean())
                res[b]={'path':float(np.mean(pa)) if pa else None,'ben':float(np.mean(be)) if be else None,'marginal':float(np.mean(mg)),'single_class':float(np.mean(sg))}
            out[meth]=res
        R['coverage_'+nm]=out
    json.dump(R,open(a.out,'w'),indent=1); print(json.dumps({k:R[k] for k in ['n_variants','n_proteins','pLDDT','Stack','ExtraTrees','spearman_stack_vs_plddt']},indent=1))
    c=R['coverage_stack']['class']; print('class-cond path<50: %.3f  ben>=90: %.3f  marginal: %.3f'%(c['<50']['path'],c['>=90']['ben'],c['All']['marginal']))
    b=R['coverage_stack']['band']; print('band-cond min/max cell:',min(min(v['path'],v['ben']) for k,v in b.items() if k!='All' and v['path'] is not None and v['ben'] is not None),max(max(v['path'],v['ben']) for k,v in b.items() if k!='All' and v['path'] is not None and v['ben'] is not None))
main()
