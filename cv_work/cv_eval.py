"""Nested grouped evaluation of frozen detector scores and historical features."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

HIST = ['n_posts','n_comments','n_subreddits','subreddit_entropy','share_image_posts','days_observed','posts_per_day','n_prior_pool_posts','prior_repost_share']

def groups(df, image_links=()):
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for r in df.itertuples():
        keys=['a:'+str(r.author),'i:'+str(r.img)]
        if pd.notna(r.pair_id) and str(r.pair_id).strip(): keys.append('p:'+str(r.pair_id))
        for k in keys[1:]: parent[root(k)]=root(keys[0])
    for a,b in image_links:
        parent[root("i:"+str(a))]=root("i:"+str(b))
    return np.array([root('a:'+str(a)) for a in df.author])

def splits(y,g,k):
    for seed in range(30):
        ss=list(StratifiedGroupKFold(k,shuffle=True,random_state=seed).split(y,y,g))
        if all(len(np.unique(y[a]))==2 and len(np.unique(y[b]))==2 for a,b in ss):
            assert all(not set(g[a]) & set(g[b]) for a,b in ss)
            return ss
    raise ValueError(f'Cannot construct {k} grouped folds with both classes')

def model(): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def evaluate(df,detectors):
    y=(df.label=='manipulated').astype(int).to_numpy(); g=groups(df)
    X={n:df[[n]].to_numpy(float) for n in detectors}
    X['history']=np.log1p(df[HIST].to_numpy(float))
    if not all(np.isfinite(a).all() for a in X.values()): raise ValueError('Nonfinite feature values')
    combos={n+'+history':[n,'history'] for n in detectors}
    if len(detectors)>1:
        combos['visual_ensemble']=detectors; combos['full_fusion']=detectors+['history']
    out={n+'_raw':df[n].to_numpy(float) for n in detectors}
    out.update({n:np.full(len(y),np.nan) for n in list(X)+list(combos)})
    fold=np.full(len(y),-1)
    for f,(tr,te) in enumerate(splits(y,g,5)):
        fold[te]=f; inner=splits(y[tr],g[tr],3)
        ztr={}; zte={}
        for n,a in X.items():
            p=np.full(len(tr),np.nan)
            for it,iv in inner: p[iv]=model().fit(a[tr[it]],y[tr[it]]).predict_proba(a[tr[iv]])[:,1]
            q=model().fit(a[tr],y[tr]).predict_proba(a[te])[:,1]
            ztr[n]=logit(p); zte[n]=logit(q); out[n][te]=q
        for n,keys in combos.items():
            out[n][te]=model().fit(np.column_stack([ztr[k] for k in keys]),y[tr]).predict_proba(np.column_stack([zte[k] for k in keys]))[:,1]
    assert all(np.isfinite(p).all() for p in out.values())
    return y,g,fold,out

def bootstrap(y,g,out,comparisons,n=1000):
    rng=np.random.default_rng(42); members=[np.flatnonzero(g==v) for v in np.unique(g)]
    vals={c:[] for c in comparisons}
    for _ in range(n):
        i=np.concatenate([members[j] for j in rng.integers(len(members),size=len(members))]); yy=y[i]
        if len(np.unique(yy))<2: continue
        for a,b in comparisons:
            vals[a,b].append([roc_auc_score(yy,out[b][i])-roc_auc_score(yy,out[a][i]),average_precision_score(yy,out[b][i])-average_precision_score(yy,out[a][i])])
    rows=[]
    for (a,b),v in vals.items():
        if not v: raise ValueError('No valid bootstrap draws')
        for j,(name,metric) in enumerate([('AUROC',roc_auc_score),('AP',average_precision_score)]):
            lo,hi=np.percentile(np.asarray(v)[:,j],[2.5,97.5]); rows.append(dict(baseline=a,comparison=b,metric=name,delta=metric(y,out[b])-metric(y,out[a]),low=lo,high=hi,draws=len(v)))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--features',default='data/features.csv'); p.add_argument('--trufor',default='results/m0_scores.csv'); p.add_argument('--flame'); p.add_argument('--out',default='results/strict_cv'); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--pairs',required=True,help='Full diff.csv for related-image grouping'); p.add_argument('--allow-missing',action='store_true'); a=p.parse_args()
    df=pd.read_csv(a.features,dtype={'pair_id':str}); assert df.post_id.is_unique
    if df[['author','img','label']].isna().any().any(): raise ValueError('Missing grouping/label data')
    if not set(df.label)<= {'manipulated','authentic_matched','authentic_fresh','authentic_ordinary','authentic'}: raise ValueError(f'Unexpected labels: {df.label.unique()}')
    detectors=['trufor']+(['flame'] if a.flame else []); total=len(df)
    # Compute connected components before filtering, retaining transitive links through missing scores.
    pairs=pd.read_csv(a.pairs)
    links=pairs.loc[pairs.kind.isin(['repost','edit','caption']),['img_a','img_b']].dropna()
    df['original_group']=groups(df,links.itertuples(index=False,name=None))
    for n,path in [('trufor',a.trufor),('flame',a.flame)]:
        if not path: continue
        s=pd.read_csv(path)[['img','score']].drop_duplicates()
        if not s.img.is_unique: raise ValueError(f'Conflicting duplicate {n} scores')
        if not s.score.between(0,1).all(): raise ValueError(f'Invalid {n} scores')
        df=df.merge(s.rename(columns={'score':n}),on='img',how='left',validate='many_to_one')
    df=df.dropna(subset=detectors).reset_index(drop=True)
    if len(df)!=total and not a.allow_missing: raise ValueError(f'Missing detector scores: {total-len(df)} posts')
    if a.bootstrap<1: raise ValueError('Bootstrap draws must be positive')
    print(f'Complete-case cohort: {len(df)}/{total} posts; labels: {df.label.value_counts().to_dict()}')
    # Preserve original connected components by using an equivalent grouping author key internally.
    work=df.copy(); work['author']=work.original_group
    y,g,fold,out=evaluate(work,detectors)
    d=Path(a.out); d.mkdir(parents=True,exist_ok=True)
    summary=pd.DataFrame([dict(model=n,AUROC=roc_auc_score(y,s),AP=average_precision_score(y,s)) for n,s in out.items()]); summary.to_csv(d/'summary.csv',index=False)
    df.assign(group=g,fold=fold,y=y,**{n+'_prediction':s for n,s in out.items()}).to_csv(d/'predictions.csv',index=False)
    comparisons=[(n,n+'+history') for n in detectors]
    if a.flame: comparisons.append(('visual_ensemble','full_fusion'))
    ci=bootstrap(y,g,out,comparisons,a.bootstrap); ci.to_csv(d/'paired_bootstrap.csv',index=False)
    print(summary.to_string(index=False)); print(ci.to_string(index=False))
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import RocCurveDisplay,PrecisionRecallDisplay
    for cls,name in [(RocCurveDisplay,'roc'),(PrecisionRecallDisplay,'pr')]:
        fig,ax=plt.subplots(figsize=(8,6))
        for n,s in out.items(): cls.from_predictions(y,s,name=n,ax=ax)
        if name=='pr': ax.axhline(y.mean(),ls='--',color='gray',label='Prevalence'); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(d/(name+'.png'),dpi=160); plt.close(fig)
if __name__=='__main__': main()
