import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, average_precision_score
U='/mnt/user-data/uploads/alphafold/afdb_vp_code/'; O='/home/claude/rev/'
f=pd.read_csv(U+'data/features.csv.gz'); P=pd.read_csv(U+'results/predictions.csv')
BANDS=[-1,50,70,90,1001]; BN=['<50','50-70','70-90','>=90']
band=lambda x: pd.cut(x,BANDS,labels=BN,right=False).astype(str)
P=P.merge(f[['variant_id','conf_plddt','geo_rsa']],on='variant_id'); P['band']=band(P.conf_plddt); P['yh']=(P.p_stack>=P.thr).astype(int)
R={}
# ---- band counts & Table 10 (per-repeat then mean)
cnt=f.assign(band=band(f.conf_plddt)).groupby('band').y.agg(['size','sum']); R['band_n']={b:[int(cnt.loc[b,'size']),int(cnt.loc[b,'sum'])] for b in BN}
t10=[]
for b in BN:
    a=[];fn=[];fp=[]
    for r,s in P[P.band==b].groupby('repeat'):
        a.append(roc_auc_score(s.y,s.p_stack)); fn.append(((s.yh==0)&(s.y==1)).sum()/(s.y==1).sum()); fp.append(((s.yh==1)&(s.y==0)).sum()/(s.y==0).sum())
    n=R['band_n'][b]; t10.append(dict(band=b,n=n[0],n_path=n[1],pf=n[1]/n[0],auc=float(np.mean(a)),fnr=float(np.mean(fn)),fpr=float(np.mean(fp))))
R['table10']=t10
# ---- original pipeline conformal sets by band (per repeat, mean)
oc={}
for b in BN:
    pr=[];be=[];bo=[];sg=[]
    for r,s in P[P.band==b].groupby('repeat'):
        ok=np.where(s.y==1,s.set_1,s.set_0); pr.append(ok[s.y==1].mean()); be.append(ok[s.y==0].mean()); bo.append((s.set_0&s.set_1).mean()); sg.append((s.set_0^s.set_1).mean())
    oc[b]=dict(path=float(np.mean(pr)),ben=float(np.mean(be)),both=float(np.mean(bo)),sing=float(np.mean(sg)))
R['orig_cc']=oc
ok=np.where(P.y==1,P.set_1,P.set_0); R['orig_marginal']=float(ok.mean())
# ---- prevalence analysis (averaged OOF probabilities and per-repeat operating point)
cm=[]
for r,s in P.groupby('repeat'):
    tp=((s.y==1)&(s.yh==1)).sum(); tn=((s.y==0)&(s.yh==0)).sum(); fp=((s.y==0)&(s.yh==1)).sum(); fn=((s.y==1)&(s.yh==0)).sum(); cm.append((tp/(tp+fn),tn/(tn+fp)))
sens,spec=np.mean(cm,axis=0); R['sens']=float(sens); R['spec']=float(spec)
avg=P.groupby('variant_id').agg(y=('y','first'),p=('p_stack','mean')).reset_index(); y=avg.y.values; p=avg.p.values; pi0=y.mean(); R['pi0']=float(pi0)
def wece(y,p,w,nb=10):
    b=np.minimum((p*nb).astype(int),nb-1); e=0; W=w.sum()
    for k in range(nb):
        m=b==k
        if m.sum(): e+=w[m].sum()/W*abs(np.average(y[m],weights=w[m])-np.average(p[m],weights=w[m]))
    return e
lg=lambda q: np.log(q/(1-q)); sg=lambda z:1/(1+np.exp(-z))
prev=[]
for pi in [0.01,0.05,0.10,0.30,0.50,pi0]:
    ppv=sens*pi/(sens*pi+(1-spec)*(1-pi)); npv=spec*(1-pi)/(spec*(1-pi)+(1-sens)*pi)
    w=np.where(y==1,pi/pi0,(1-pi)/(1-pi0)); ap=average_precision_score(y,p,sample_weight=w)
    p2=np.clip(sg(lg(np.clip(p,1e-4,1-1e-4))+lg(pi)-lg(pi0)),1e-4,1-1e-4)
    prev.append(dict(pi=float(pi),ppv=float(ppv),npv=float(npv),auprc=float(ap),ece_raw=float(wece(y,p,w)),ece_shift=float(wece(y,p2,w)),brier_raw=float(np.average((p-y)**2,weights=w)),brier_shift=float(np.average((p2-y)**2,weights=w))))
R['prevalence']=prev
# ---- robustness over protein subsamples (stability within the 276 available proteins; not independent samples)
S=avg.merge(f[['variant_id','acc','conf_plddt']],on='variant_id'); dec=pd.qcut(S.conf_plddt,10,labels=False,duplicates='drop').values
def strat(yv,sv,bv):
    num=den=0
    for k in np.unique(bv):
        m=bv==k; n1=yv[m].sum(); n0=m.sum()-n1
        if n1>=3 and n0>=3: w=n1*n0; num+=w*roc_auc_score(yv[m],sv[m]); den+=w
    return num/den
rng=np.random.default_rng(11); prots=S.acc.unique(); rows=[]
Pb=P.copy()
for it in range(200):
    sub=set(rng.choice(prots,200,replace=False)); m=S.acc.isin(sub).values
    yy=S.y.values[m]; pp=S.p.values[m]; pl=S.conf_plddt.values[m]; dd=dec[m]
    sp=Pb[Pb.acc.isin(sub)]; okk=np.where(sp.y==1,sp.set_1,sp.set_0)
    rows.append(dict(auc=roc_auc_score(yy,pp),auc_pl=roc_auc_score(yy,pl),m_pl=strat(yy,pl,dd),m_stack=strat(yy,pp,dd),
        cov_lo_path=okk[(sp.band=='<50')&(sp.y==1)].mean(),cov_hi_ben=okk[(sp.band=='>=90')&(sp.y==0)].mean(),marg=okk.mean()))
rb=pd.DataFrame(rows); R['robust']={c:[float(rb[c].mean()),float(rb[c].quantile(.025)),float(rb[c].quantile(.975))] for c in rb.columns}
json.dump(R,open(O+'R06a.json','w'),indent=1)
print(json.dumps(R,indent=1)[:5000])
