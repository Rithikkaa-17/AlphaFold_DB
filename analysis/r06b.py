import pandas as pd, numpy as np, json, warnings, math; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
U='/mnt/user-data/uploads/alphafold/afdb_vp_code/'; O='/home/claude/rev/'
BANDS=[-1,50,70,90,1001]; BN=['<50','50-70','70-90','>=90']; band=lambda x: pd.cut(x,BANDS,labels=BN,right=False).astype(str)
R={}
# ============ A. clean (disjoint-calibration) summary
C=pd.read_csv('/home/claude/clean/results/clean_predictions.csv'); R['clean_rows']=int(len(C)); R['clean_repeats']=int(C.repeat.nunique())
def ece(y,p,nb=10):
    b=np.minimum((p*nb).astype(int),nb-1); e=0
    for k in range(nb):
        m=b==k
        if m.sum(): e+=m.mean()*abs(y[m].mean()-p[m].mean())
    return e
def mcc(y,yh):
    tp=((y==1)&(yh==1)).sum(); tn=((y==0)&(yh==0)).sum(); fp=((y==0)&(yh==1)).sum(); fn=((y==1)&(yh==0)).sum(); d=math.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))); return (tp*tn-fp*fn)/d if d else 0
perf={}
for name in ['stack','ET']:
    rows=[]
    for r,s in C.groupby('repeat'):
        y=s.y.values
        for col,lab in [('p_'+name,'cal'),('p_'+name+'_raw','raw')]:
            p=s[col].values; yh=(s['p_'+name]>=s['thr_'+name]).astype(int).values if lab=='cal' else (p>=.5).astype(int)
            rows.append(dict(repeat=r,kind=lab,auc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=float(np.mean((p-y)**2)),ece=ece(y,p),mcc=mcc(y,yh),sens=yh[y==1].mean(),spec=1-yh[y==0].mean()))
    d=pd.DataFrame(rows); perf[name]={k:{c:[float(v[c].mean()),float(v[c].std(ddof=1))] for c in ['auc','auprc','brier','ece','mcc','sens','spec']} for k,v in d.groupby('kind')}
R['perf']=perf
def cov_tables(name,tag=''):
    out={}
    for meth in ['class','band']:
        res={b:{'path':[],'ben':[],'both':[],'sing':[],'n':0} for b in BN+['All']}
        for r,s in C.groupby('repeat'):
            i1=s[f'in1{tag}_{name}_{meth}'].values; i0=s[f'in0{tag}_{name}_{meth}'].values; y=s.y.values; ok=np.where(y==1,i1,i0)
            for b in BN+['All']:
                m=(s.band==b).values if b!='All' else np.ones(len(s),bool)
                res[b]['path'].append(ok[m&(y==1)].mean()); res[b]['ben'].append(ok[m&(y==0)].mean()); res[b]['both'].append((i0&i1)[m].mean()); res[b]['sing'].append((i0^i1)[m].mean()); res[b]['n']=int(m.sum()/C.repeat.nunique())
            res['All'].setdefault('marg',[]).append(ok.mean())
        out[meth]={b:{k:(v if k=='n' else [float(np.mean(v)),float(np.std(v,ddof=1))]) for k,v in res[b].items()} for b in res}
    return out
R['cov']={n:cov_tables(n) for n in ['stack','ET']}; R['cov_iso']={n:cov_tables(n,'c') for n in ['stack','ET']}
R['band_counts_test']={b:[int((C[(C.repeat==0)].band==b).sum()),int(((C.repeat==0)&(C.band==b)&(C.y==1)).sum())] for b in BN}
# figure
fig,ax=plt.subplots(1,2,figsize=(8,3.7),sharey=True)
for a,(cl,lab) in zip(ax,[('path','Pathogenic variants'),('ben','Benign variants')]):
    x=np.arange(4)
    for off,meth,colr,lb in [(-.2,'class','#7B3FA0','Calibrated per class'),(.2,'band','#2E8B57','Calibrated per class and pLDDT band')]:
        v=[R['cov']['stack'][meth][b][cl] for b in BN]; a.bar(x+off,[t[0] for t in v],.4,yerr=[t[1] for t in v],color=colr,label=lb,capsize=2)
    a.axhline(.9,color='k',ls='--',lw=.9); a.set_xticks(x); a.set_xticklabels(BN); a.set_xlabel('Site pLDDT band'); a.set_title(lab,fontsize=10); a.set_ylim(0,1.05)
ax[0].set_ylabel('Coverage on held-out proteins (target 0.90)'); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,.08,1,1)); fig.savefig(O+'fig_clean_cov.png',dpi=300); plt.close(fig)
json.dump(R,open(O+'R06b.json','w'),indent=1); print(json.dumps({k:R[k] for k in ['perf']},indent=1)); print(json.dumps(R['cov']['stack'],indent=1)[:3500])
