import re, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R='results/nofable/'
f=pd.read_csv(R+'full_n300_table.csv').set_index('method'); pc=pd.read_csv(R+'per_category_breakdown.csv')
names={'Claude sonnet':'Claude Sonnet','Claude opus':'Claude Opus','Claude haiku':'Claude Haiku','tfidf':'TF-IDF','sbert':'Sentence-BERT','bert':'BERT (mean)','GPT (majority of 3 runs)':'OpenAI GPT','word2vec':'Word2Vec'}
def f1(m): a=re.match(r'([\d.]+) \[([\d.]+), ([\d.]+)\]',f.loc[m,'f1']).groups(); return tuple(map(float,a))
order=sorted(names,key=lambda m:-f1(m)[0])
col=lambda m:'#2ca27f' if m.startswith('Claude') else ('#d95f02' if m.startswith('GPT') else '#5b87b5')
# Fig 1
fig,ax=plt.subplots(figsize=(10.235,5.86),dpi=200)
for k,m in enumerate(order):
    v,lo,hi=f1(m); ax.barh(k,v,color=col(m),height=.6,alpha=.9)
    ax.errorbar(v,k,xerr=[[v-lo],[hi-v]],color='k',capsize=4,lw=1.5); ax.text(hi+.015,k,f'{v:.3f}',va='center',fontweight='bold',fontsize=12)
ax.set_yticks(range(len(order))); ax.set_yticklabels([names[m] for m in order],fontsize=12); ax.invert_yaxis(); ax.set_xlim(0,1.12)
ax.set_xlabel('Macro-Averaged F1 Score (with 95% Bootstrap CI)',fontweight='bold',fontsize=12); ax.grid(axis='x',ls='--',alpha=.4); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#2ca27f',label='Claude LLM Judges'),Patch(color='#5b87b5',label='Embedding / Statistical'),Patch(color='#d95f02',label='OpenAI GPT Judge')],loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False)
fig.tight_layout(); fig.savefig('image2.png'); plt.close(fig)
# Fig 2
fig,ax=plt.subplots(figsize=(10.23,5.52),dpi=200); w=.26
cl={'unrelated':('#7f9f9f','Unrelated'),'paraphrased':('#d95f02','Paraphrased'),'plagiarized':('#2e3f57','Plagiarized (Verbatim)')}
for j,(c,(cc,lab)) in enumerate(cl.items()):
    ys=[pc[(pc.method==m)&(pc['class']==c)].f1.iloc[0] for m in order]
    ax.bar([i+(j-1)*w for i in range(len(order))],ys,w,color=cc,label=lab)
    if c=='paraphrased':
        for i,y in enumerate(ys): ax.text(i,y+.015,f'{y:.2f}',ha='center',color='#b34700',fontweight='bold',fontsize=10)
ax.set_xticks(range(len(order))); ax.set_xticklabels([names[m] for m in order],rotation=25,ha='right',fontsize=11)
ax.set_ylabel('Class-Level F1 Score (n = 300)',fontweight='bold',fontsize=12); ax.set_ylim(0,1.12); ax.grid(axis='y',ls='--',alpha=.4); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.legend(loc='upper right',ncol=3,fontsize=11); fig.tight_layout(); fig.savefig('image3.png'); plt.close(fig)
