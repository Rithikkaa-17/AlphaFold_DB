"""Common-variant benchmark of AFDB-VP against external predictors (AlphaMissense, and any other score table such as REVEL/SIFT/PolyPhen-2).
The sandbox that produced the manuscript could not reach the AlphaMissense download, so this script is run LOCALLY by the authors.

  AlphaMissense table (public, CC BY 4.0):  AlphaMissense_aa_substitutions.tsv.gz   (columns: uniprot_id, protein_variant, am_pathogenicity, am_class)
  Other predictors: a CSV with column variant_id (acc_REFposALT, as in labels.csv) plus one column per predictor (higher = more pathogenic;
                    use --invert NAME for scores where low = damaging, e.g. SIFT).

  python 06_benchmark_external.py --am AlphaMissense_aa_substitutions.tsv.gz [--external other_scores.csv --invert SIFT] --data data --preds results/predictions.csv
All comparisons use IDENTICAL variants (those with a score from every predictor), protein-cluster bootstrap, pLDDT-matched AUROC and band-conditional
conformal coverage with disjoint protein-level calibration/test splits (fixed predictors need no training)."""
import argparse, json, math, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
BANDS=[-1,50,70,90,1001]; BN=['<50','50-70','70-90','>=90']; band=lambda x: pd.cut(x,BANDS,labels=BN,right=False).astype(str)
def strat(yv,sv,bv):
    num=den=0.0
    for k in np.unique(bv):
        m=bv==k; n1=yv[m].sum(); n0=m.sum()-n1
        if n1>=3 and n0>=3: w=n1*n0; num+=w*roc_auc_score(yv[m],sv[m]); den+=w
    return num/den if den else float('nan')
def qhat(s,a):
    n=len(s)
    if n<10: return np.inf
    k=math.ceil((n+1)*(1-a)); return np.inf if k>n else np.sort(s)[k-1]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--am'); ap.add_argument('--external'); ap.add_argument('--invert',nargs='*',default=[])
    ap.add_argument('--data',default='data'); ap.add_argument('--preds',default='results/predictions.csv'); ap.add_argument('--out',default='results'); ap.add_argument('--boot',type=int,default=1000)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    f=pd.read_csv(os.path.join(a.data,'features.csv.gz'))[['variant_id','acc','y','ref','pos','alt','conf_plddt']]
    P=pd.read_csv(a.preds).groupby('variant_id').p_stack.mean().rename('AFDB-VP').reset_index(); D=f.merge(P,on='variant_id')
    if a.am:
        keep=set(f.acc); parts=[]
        for ch in pd.read_csv(a.am,sep='\t',comment='#',usecols=['uniprot_id','protein_variant','am_pathogenicity'],chunksize=2_000_000):
            parts.append(ch[ch.uniprot_id.isin(keep)])
        am=pd.concat(parts).rename(columns={'uniprot_id':'acc','am_pathogenicity':'AlphaMissense'})
        D['protein_variant']=D.ref+D.pos.astype(int).astype(str)+D.alt; D=D.merge(am,on=['acc','protein_variant'],how='left').drop(columns='protein_variant')
    if a.external:
        ex=pd.read_csv(a.external); 
        for c in ex.columns:
            if c!='variant_id' and c in a.invert: ex[c]=-ex[c]
        D=D.merge(ex,on='variant_id',how='left')
    names=['AFDB-VP']+[c for c in D.columns if c not in ('variant_id','acc','y','ref','pos','alt','conf_plddt','AFDB-VP')]
    n0=len(D); D=D.dropna(subset=names).reset_index(drop=True); print(f'{len(D)} of {n0} variants scored by every predictor'); y=D.y.values; g=D.acc.values; pl=D.conf_plddt.values; bd=band(pl).values if hasattr(band(pl),'values') else band(pl)
    dec=pd.qcut(pl,10,labels=False,duplicates='drop'); prots=np.unique(g); idx={k:np.where(g==k)[0] for k in prots}; rng=np.random.default_rng(1)
    boots=[np.concatenate([idx[k] for k in rng.choice(prots,len(prots),replace=True)]) for _ in range(a.boot)]
    R={'n_variants':int(len(D)),'n_proteins':int(len(prots)),'coverage_of_labels':len(D)/n0,'predictors':{}}
    for nme in names:
        s=D[nme].values; bt=np.array([(roc_auc_score(y[i],s[i]),strat(y[i],s[i],dec[i])) for i in boots])
        d=dict(auc=roc_auc_score(y,s),auc_ci=[float(np.percentile(bt[:,0],2.5)),float(np.percentile(bt[:,0],97.5))],matched=strat(y,s,dec),matched_ci=[float(np.percentile(bt[:,1],2.5)),float(np.percentile(bt[:,1],97.5))])
        d['auc_by_band']={b:(roc_auc_score(y[bd==b],s[bd==b]) if len(np.unique(y[bd==b]))==2 else None) for b in BN}
        if nme!='AFDB-VP':
            ref=D['AFDB-VP'].values; dd=np.array([roc_auc_score(y[i],ref[i])-roc_auc_score(y[i],s[i]) for i in boots]); d['auc_diff_AFDBVP_minus_this']=[float(roc_auc_score(y,ref)-roc_auc_score(y,s)),float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))]
        # conformal on a rank-normalised score in [0,1] (fixed predictor: random protein halves, 300 splits)
        r=pd.Series(s).rank(pct=True).values; cov={m:{b:{'path':[],'ben':[]} for b in BN} for m in ('class','band')}
        for it in range(300):
            gs=rng.permutation(prots); cal_set=set(gs[:len(gs)//2]); incal=np.array([k in cal_set for k in g]); cal=np.where(incal)[0]; te=np.where(~incal)[0]
            for m in ('class','band'):
                q={(c,b):qhat(((1-r) if c==1 else r)[cal][(y[cal]==c)&((bd[cal]==b) if m=='band' else True)],0.1) for c in (0,1) for b in BN}
                for b in BN:
                    mb=bd[te]==b; ok=np.array([((1-r[i])<=q[(1,b if m=='band' else BN[0])]) if y[i]==1 else (r[i]<=q[(0,b if m=='band' else BN[0])]) for i in te[mb]]); yy=y[te][mb]
                    cov[m][b]['path'].append(ok[yy==1].mean() if (yy==1).any() else np.nan); cov[m][b]['ben'].append(ok[yy==0].mean() if (yy==0).any() else np.nan)
        d['coverage']={m:{b:{k:float(np.nanmean(v)) for k,v in cov[m][b].items()} for b in BN} for m in cov}
        R['predictors'][nme]=d; print(nme,round(d['auc'],3),round(d['matched'],3))
    json.dump(R,open(os.path.join(a.out,'benchmark_external.json'),'w'),indent=1)
if __name__=='__main__': main()
