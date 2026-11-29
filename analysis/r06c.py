import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import spearmanr
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
U='/mnt/user-data/uploads/alphafold/afdb_vp_code/'; O='/home/claude/rev/'
f=pd.read_csv(U+'data/features.csv.gz').reset_index(drop=True); P=pd.read_csv(U+'results/predictions.csv')
BANDS=[-1,50,70,90,1001]; BN=['<50','50-70','70-90','>=90']; band=lambda x: pd.cut(x,BANDS,labels=BN,right=False).astype(str)
cols=[c for c in f.columns if c.startswith(('conf_','geo_','graph_','sub_','prot_'))]; cols=[c for c in cols if f[c].nunique(dropna=True)>1]
y=f.y.values; grp=f.acc.values; pl=f.conf_plddt.values; bands=band(pl); dec=pd.qcut(pl,10,labels=False,duplicates='drop')
PL_DER=[c for c in cols if c.startswith('conf_plddt') or c in('conf_lowfrac_w11','conf_dist_lowconf_3d','conf_dist_lowconf_seq','graph_nb_plddt10','prot_lowfrac','prot_mean_plddt')]
CONF=[c for c in dict.fromkeys([c for c in cols if c.startswith('conf_')]+['graph_nb_plddt10','prot_lowfrac','prot_mean_plddt']) if c in cols]
PROT=[c for c in cols if c.startswith('prot_')]
def balw(ytr,pltr):
    b=pd.qcut(pltr,10,labels=False,duplicates='drop'); w=np.ones(len(ytr))
    for k in np.unique(b):
        m=b==k; n1=ytr[m].sum(); n0=m.sum()-n1
        if n1>0 and n0>0: w[m&(ytr==1)]=m.sum()/(2*n1); w[m&(ytr==0)]=m.sum()/(2*n0)
    return w
def run(feats,balanced,reps=2,seed=0):
    X=f[feats].values; oof=np.zeros((reps,len(f)))
    for r in range(reps):
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed+r).split(X,y,grp):
            imp=SimpleImputer(strategy='median').fit(X[tr]); sw=balw(y[tr],pl[tr]) if balanced else None
            m=ExtraTreesClassifier(300,min_samples_leaf=3,max_features='sqrt',class_weight=None if balanced else 'balanced_subsample',n_jobs=-1,random_state=seed+r).fit(imp.transform(X[tr]),y[tr],sample_weight=sw)
            oof[r,te]=m.predict_proba(imp.transform(X[te]))[:,1]
    return oof.mean(0)
def strat(yv,sv,bv):
    num=den=0.0
    for k in np.unique(bv):
        m=bv==k; n1=yv[m].sum(); n0=m.sum()-n1
        if n1>=3 and n0>=3: w=n1*n0; num+=w*roc_auc_score(yv[m],sv[m]); den+=w
    return num/den
V={'Full':(cols,False),'No pLDDT-derived':([c for c in cols if c not in PL_DER],False),'No confidence':([c for c in cols if c not in CONF],False),
   'Full, balanced':(cols,True),'No confidence, balanced':([c for c in cols if c not in CONF],True),'Protein-level features only':(PROT,False)}
oofs={k:run(ft,b) for k,(ft,b) in V.items()}; np.save(O+'oofs.npy',np.array(list(oofs.values())))
prots=np.unique(grp); idx={g:np.where(grp==g)[0] for g in prots}; rng=np.random.default_rng(5)
def boot(fn,B=400):
    return np.array([fn(np.concatenate([idx[g] for g in rng.choice(prots,len(prots),replace=True)])) for _ in range(B)])
ci=lambda v:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
M={}
for k,sc in oofs.items():
    bt=boot(lambda ii:(roc_auc_score(y[ii],sc[ii]),strat(y[ii],sc[ii],dec[ii])),300)
    fpr,tpr,th=roc_curve(y,sc); t=th[np.argmax(tpr-fpr)]; pred=sc>=t
    d=dict(auc=roc_auc_score(y,sc),auc_ci=ci(bt[:,0]),strat=strat(y,sc,dec),strat_ci=ci(bt[:,1]),rho=float(spearmanr(sc,pl)[0]),sens=float(pred[y==1].mean()),spec=float((~pred)[y==0].mean()))
    for b in BN: m=bands==b; d['fpr_'+b]=float(pred[m&(y==0)].mean()); d['fnr_'+b]=float((~pred)[m&(y==1)].mean())
    M[k]=d; print(k,round(d['auc'],3),round(d['strat'],3),flush=True)
def pair(a,b,B=1000):
    d=np.array([strat(y[ii],oofs[a][ii],dec[ii])-strat(y[ii],oofs[b][ii],dec[ii]) for ii in [np.concatenate([idx[g] for g in rng.choice(prots,len(prots),replace=True)]) for _ in range(B)]])
    obs=strat(y,oofs[a],dec)-strat(y,oofs[b],dec); p=min(1.0,2*min((d<=0).mean(),(d>=0).mean())); return dict(diff=float(obs),ci=ci(d),p=float(max(p,1/B)))
pairs={'Full - No pLDDT-derived':pair('Full','No pLDDT-derived'),'Full - No confidence':pair('Full','No confidence'),'Balanced - Full':pair('Full, balanced','Full')}
ps=sorted(pairs.items(),key=lambda kv:kv[1]['p']); run_max=0
for i,(k,v) in enumerate(ps): adj=min(1,v['p']*(len(ps)-i)); run_max=max(run_max,adj); pairs[k]['p_holm']=float(run_max)
R={'models':M,'pairs':pairs}
# trust map with consistent bands (original pipeline averaged predictions)
avg=P.groupby('variant_id').agg(p=('p_stack','mean')).reset_index().merge(f[['variant_id','y','conf_plddt','geo_rsa']],on='variant_id')
rb=pd.cut(avg.geo_rsa,[-1,.1,.4,10],labels=['Buried','Intermediate','Exposed']).astype(str); bb=band(avg.conf_plddt)
A=np.full((3,4),np.nan); PF=np.full((3,4),np.nan); N=np.zeros((3,4),int)
for i,r_ in enumerate(['Buried','Intermediate','Exposed']):
    for j,b in enumerate(BN):
        m=((rb==r_)&(bb==b)).values; N[i,j]=m.sum()
        if m.sum(): PF[i,j]=avg.y.values[m].mean()
        if avg.y.values[m].sum()>=10 and (1-avg.y.values[m]).sum()>=10: A[i,j]=roc_auc_score(avg.y.values[m],avg.p.values[m])
R['trust']={'N':N.tolist(),'auc':np.where(np.isnan(A),None,A).tolist(),'pf':np.where(np.isnan(PF),None,PF).tolist()}
fig,ax=plt.subplots(1,2,figsize=(8.4,3.2))
for a,Mx,tt,cm,vm in [(ax[0],A,'Within-cell AUROC of the stack','YlGnBu',(.5,.9)),(ax[1],PF,'Pathogenic fraction (base rate)','RdPu',(0,1))]:
    im=a.imshow(Mx,cmap=cm,vmin=vm[0],vmax=vm[1],aspect='auto'); a.set_xticks(range(4)); a.set_xticklabels(BN); a.set_yticks(range(3)); a.set_yticklabels(['Buried','Intermediate','Exposed']); a.set_xlabel('Site pLDDT band'); a.set_title(tt,fontsize=9)
    for i in range(3):
        for j in range(4): v=Mx[i,j]; a.text(j,i,('n/a' if np.isnan(v) else f'{v:.2f}')+f'\n(n={N[i,j]})',ha='center',va='center',fontsize=7.5)
    for s_ in a.spines.values(): s_.set_visible(False)
    plt.colorbar(im,ax=a,fraction=.04)
fig.tight_layout(); fig.savefig(O+'fig_trust_v2.png',dpi=300); plt.close(fig)
json.dump(R,open(O+'R06c.json','w'),indent=1,default=float); print(json.dumps(pairs,indent=1)); print(np.round(PF,2).tolist()); print(N.tolist(),np.round(A,2).tolist())
