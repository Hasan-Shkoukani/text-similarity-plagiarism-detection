import sys; sys.path.insert(0,'.')
import itertools, numpy as np, pandas as pd
from scipy.stats import binomtest
from evaluate import cv_predict, llm_majority, to_idx
emb=pd.read_csv('results/embedding_scores.csv'); y=to_idx(emb.label)
P={m:pd.Series(cv_predict(emb[m].values,y,5,0),index=emb.pair_id) for m in ['tfidf','word2vec','bert','sbert']}
def lm(f,n):
    l=pd.read_csv(f);c=[x for x in l.columns if x.startswith('llm_label_')]
    P[n]=pd.Series(to_idx(l.apply(llm_majority,axis=1,cols=c)),index=l.pair_id)
lm('results/llm_labels.csv','GPT')
for m in ['haiku','sonnet','opus']: lm(f'results/rerun3/claude_{m}.csv',m)
yy=pd.Series(y,index=emb.pair_id); rows=[]
for a,b in itertools.combinations(P,2):
    ca=(P[a]==yy).values; cb=(P[b]==yy).values
    x=int((ca&~cb).sum()); z=int((~ca&cb).sum())
    rows.append([a,b,x,z,1.0 if x+z==0 else binomtest(x,x+z,.5).pvalue])
d=pd.DataFrame(rows,columns=['method_a','method_b','a_only','b_only','p_raw'])
o=d.p_raw.argsort().values; m=len(d); h=np.zeros(m); run=0
for i,j in enumerate(o): run=max(run,(m-i)*d.p_raw[j]); h[j]=min(1,run)
d['p_holm']=h; d.round(4).to_csv('../extra_results/mcnemar_n300_nofable.csv',index=False)
print((d.p_holm<.05).sum(),'of',m); print(d[d.p_holm>=.05].round(4).to_string())
