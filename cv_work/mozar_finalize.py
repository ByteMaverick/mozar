"""Run from Mozar root with .venv/bin/python cv_work/mozar_finalize.py.
Read saved predictions only; no GPU, model fitting, or source edits.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'cv_work/results_both'
OUT=ROOT/'cv_work/submission_assets'
OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(D/'predictions.csv',dtype={'pair_id':str})
models={'trufor_raw':'TruFor (raw)','flame_raw':'FLAME (raw)','trufor':'TruFor (cal.)','flame':'FLAME (cal.)','history':'History','trufor+history':'TruFor + history','flame+history':'FLAME + history','visual_ensemble':'Visual ensemble','full_fusion':'Full fusion'}
assert len(df)==1986 and df.post_id.is_unique and df.img.nunique()==1976
assert df.y.sum()==99 and set(df.y)=={0,1} and set(df.fold)==set(range(5))
assert df[['author','img','group','fold']].notna().all().all()
for col in ['author','img','group','pair_id']:
    valid=df[col].notna() & df[col].astype(str).str.strip().ne('')
    assert df.loc[valid].groupby(col).fold.nunique().max()==1, f'Fold overlap: {col}'
for _,d in df.groupby('fold'): assert d.y.nunique()==2
Y=df.y.to_numpy(); P=np.column_stack([df[n+'_prediction'].to_numpy(float) for n in models])
assert np.isfinite(P).all() and ((P>=0)&(P<=1)).all()
metrics=lambda y,p: np.array([roc_auc_score(y,p),average_precision_score(y,p)])
point=np.array([metrics(Y,p) for p in P.T]); saved=pd.read_csv(D/'summary.csv').set_index('model').loc[list(models),['AUROC','AP']].to_numpy()
np.testing.assert_allclose(point,saved,atol=1e-8,rtol=0)
print('Verified cohort, fold isolation and all nine reported metrics.')
# Cluster bootstrap, aligned predictions; uncertainty conditional on fitted models.
mem=list(df.groupby('group',sort=True).indices.values()); rng=np.random.default_rng(42); vals=[]
for _ in range(1000):
    idx=np.concatenate([mem[k] for k in rng.integers(len(mem),size=len(mem))]); y=Y[idx]
    if np.unique(y).size==2: vals.append([metrics(y,p[idx]) for p in P.T])
B=np.asarray(vals); assert len(B)>0
rows=[]
for k,n in enumerate(models):
    for j,m in enumerate(['AUROC','AP']):
        lo,hi=np.percentile(B[:,k,j],[2.5,97.5]); rows.append((n,m,point[k,j],lo,hi,len(B)))
pd.DataFrame(rows,columns=['model','metric','estimate','low','high','draws']).to_csv(OUT/'individual_ci.csv',index=False)
comparisons=[('trufor','trufor+history'),('flame','flame+history'),('visual_ensemble','full_fusion'),('trufor_raw','trufor+history'),('trufor+history','full_fusion'),('history','flame+history'),('trufor_raw','flame_raw')]
rows=[]
for a,b in comparisons:
    i,j=list(models).index(a),list(models).index(b)
    for k,m in enumerate(['AUROC','AP']):
        lo,hi=np.percentile(B[:,j,k]-B[:,i,k],[2.5,97.5]); rows.append((a,b,m,point[j,k]-point[i,k],lo,hi,len(B)))
pd.DataFrame(rows,columns=['baseline','comparison','metric','delta','low','high','draws']).to_csv(OUT/'additional_paired.csv',index=False)
# Produce a legible two-panel figure using actual saved predictions.
fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for n in ['trufor_raw','flame_raw','trufor','history','trufor+history','full_fusion']:
    k=list(models).index(n); p=P[:,k]; fpr,tpr,_=roc_curve(Y,p); pr,rec,_=precision_recall_curve(Y,p)
    axes[0].plot(fpr,tpr,label=f'{models[n]} ({point[k,0]:.3f})'); axes[1].plot(rec,pr,label=f'{models[n]} ({point[k,1]:.3f})')
axes[0].plot([0,1],[0,1],ls='--',color='gray',label='Chance'); axes[1].axhline(Y.mean(),ls='--',color='gray',label='Prevalence')
for ax,title,x,y in [(axes[0],'ROC','False positive rate','True positive rate'),(axes[1],'Precision–recall','Recall','Precision')]:
    ax.set(title=title,xlabel=x,ylabel=y,xlim=(0,1),ylim=(0,1.02)); ax.legend(fontsize=7,loc='best'); ax.grid(alpha=.18)
fig.savefig(OUT/'forensic_curves.pdf',bbox_inches='tight'); plt.close(fig)
print(pd.read_csv(OUT/'additional_paired.csv').to_string(index=False)); print('Saved submission assets:',OUT)
