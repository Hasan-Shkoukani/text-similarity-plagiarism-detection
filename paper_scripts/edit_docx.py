import re, sys, shutil, zipfile, numpy as np, pandas as pd
from html import escape
sys.path.insert(0,'/home/hasan/AIE511/pan_pipeline')
from evaluate import metrics, to_idx, llm_majority
SRC='/home/hasan/Downloads/953e4a3e-26_Nov-_Hasan_20255293.docx'
OUT='/home/hasan/AIE511/AIE511_final_for_advisor.docx'
R='/home/hasan/AIE511/pan_pipeline/results/'
HL='<w:highlight w:val="yellow"/>'
z=zipfile.ZipFile(SRC); d=z.read('word/document.xml').decode('utf8')
ms=list(re.finditer(r'<w:p[ >].*?</w:p>',d,re.S)); P=[m.group() for m in ms]
txt=lambda p:''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>',p))
T=[txt(p) for p in P]
repl={}   # idx -> paragraph xml (may be multiple paragraphs)
def cur(i): return repl.get(i,P[i])
def setcell(i,new):
    p=cur(i); assert '<w:t' in p
    p=re.sub(r'(<w:t[^>]*>)[^<]*(</w:t>)',lambda m:m.group(1)+escape(new)+m.group(2),p,count=1)
    if HL not in p: p=p.replace('</w:rPr>',HL+'</w:rPr>',1)
    repl[i]=p
RUN=re.compile(r'<w:r(?: [^>]*)?>(<w:rPr/>|<w:rPr>(?:(?!</w:rPr>).)*</w:rPr>)?<w:t[^>]*>([^<]*)</w:t></w:r>',re.S)
def sub(i,old,new):
    p=cur(i); eo=escape(old,{"'":"'"}).replace('&#x27;',"'")
    runs=list(RUN.finditer(p)); joined=''.join(m.group(2) for m in runs)
    k=joined.find(eo)
    if k<0: raise SystemExit(f'FAIL sub para {i}: {old[:60]}')
    e=k+len(eo); pos=0; out=[]; last=0; placed=False
    mk=lambda s_,r:f'<w:r>{r}<w:t xml:space="preserve">{s_}</w:t></w:r>' if s_ else ''
    for m in runs:
        t=m.group(2); s0,s1=pos,pos+len(t); pos=s1
        rpr=m.group(1) or ''
        if rpr=='<w:rPr/>': rpr=''
        if s1<=k or s0>=e: continue
        out.append(p[last:m.start()])
        pre=t[:max(0,k-s0)]; post=t[max(0,e-s0):]
        out.append(mk(pre,rpr))
        if not placed:
            rh=rpr.replace('</w:rPr>',HL+'</w:rPr>') if rpr and HL not in rpr else (rpr or '<w:rPr>'+HL+'</w:rPr>')
            out.append(mk(escape(new),rh)); placed=True
        out.append(mk(post,rpr)); last=m.end()
    out.append(p[last:]); repl[i]=''.join(out)
def newp(text,like=None,hl=True):
    ppr=re.search(r'<w:pPr>.*?</w:pPr>',P[like],re.S).group() if like is not None and '<w:pPr>' in P[like] else '<w:pPr><w:jc w:val="both"/></w:pPr>'
    return f'<w:p>{ppr}<w:r><w:rPr>{HL}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
# ---- numbers
full=pd.read_csv(R+'nofable/full_n300_table.csv').set_index('method')
def ci(s):  # "0.929 [0.901, 0.955]" -> "0.929 (0.901–0.955)"
    a=re.match(r'([\d.]+) \[([\d.]+), ([\d.]+)\]',s).groups(); return f'{a[0]} ({a[1]}–{a[2]})'
emb=pd.read_csv(R+'embedding_scores.csv'); y=to_idx(emb.label)
conf={};
for m in ['haiku','sonnet','opus']:
    l=pd.read_csv(R+f'rerun3/claude_{m}.csv'); c=[x for x in l.columns if x.startswith('llm_label_')]
    p=to_idx(l.apply(llm_majority,axis=1,cols=c)); conf[m]=np.bincount(y*4+p,minlength=12).reshape(3,4)[:,:3]
pc=pd.read_csv(R+'nofable/per_category_breakdown.csv')
lab={'haiku':'LLM: Claude Haiku','sonnet':'LLM: Claude Sonnet','opus':'LLM: Claude Opus'}
# Table 3
done3=set()
for i,t in enumerate(T):
    for m,l in lab.items():
        if t==l and re.match(r'^\d\.\d{3} \(',T[i+1]) and m not in done3:
            row=full.loc['Claude '+m]; assert 'precision' in full.columns
            for k,col in enumerate(['precision','recall','f1','accuracy']): setcell(i+1+k,ci(row[col]))
            done3.add(m)
assert done3=={'haiku','sonnet','opus'},done3
# Table 4 (20 pairs): only Sonnet changes
s20=pd.read_csv(R+'nofable/summary_table.csv').set_index('method').loc['LLM claude-sonnet']
for i,t in enumerate(T):
    if t==lab['sonnet'] and T[i+1].startswith('1.000 ['):
        for k,col in enumerate(['precision','recall','f1','accuracy']): setcell(i+1+k,s20[col]); 
        break
else: raise SystemExit('T4 sonnet')
# per-class & confusion
cls=['unrelated','paraphrased','plagiarized']
for i,t in enumerate(T):
    for m,l in lab.items():
        if t==l and T[i+1] in cls:   # per-class block row: label,class,p,r,f1
            r=pc[(pc.method=='Claude '+m)&(pc['class']==T[i+1])].iloc[0]
            setcell(i+2,f'{r.precision:.3f}'); setcell(i+3,f'{r.recall:.2f}'); setcell(i+4,f'{r.f1:.3f}')
        if t==l and T[i+1]=='' and i+2<len(T) and T[i+2].startswith('pred. unrelated'):
            for g in range(3):
                assert T[i+5+4*g].startswith('gold '+cls[g]),(i,T[i+5+4*g])
                for k in range(3): setcell(i+6+4*g+k,str(int(conf[m][g,k])))
# ---- text edits
sub(44,'five LLM zero-shot judges (OpenAI’s gpt-6-luna and four Anthropic Claude models: Haiku, Sonnet, Opus, and Fable)','four LLM zero-shot judges (OpenAI’s gpt-6-luna and three Anthropic Claude models: Haiku, Sonnet, and Opus)')
sub(44,'secondary ten-method comparison alongside the primary nine-method','secondary nine-method comparison alongside the primary eight-method')
sub(44,'for the 20-pair subset only, we additionally test significance','we additionally test significance')
sub(45,'Claude Fable performed best (F1 = 0.980), followed by Opus (0.967), Haiku and Sonnet (0.943 each), and gpt-6-luna (0.672), the weakest of all nine automated methods','Claude Sonnet performed best (F1 = 0.942), followed by Opus (0.931) and Haiku (0.917) (each a three-run majority vote), and gpt-6-luna (0.672), the weakest of all eight automated methods')
sub(289,'five LLM judges','four LLM judges')
sub(301,'the ten sets of methods','the nine sets of methods')
sub(301,'that all four models performed flawlessly','that these models performed flawlessly')
sub(301,'McNemar tests were not used to order the methods within the larger sample size of 300 pairs of comparisons.','On the full 300 pairs, exact McNemar tests with Holm correction were also run (Section 4.2).')
sub(301,'(TF-IDF Sentence-BERT outperforms BERT, Word2Vec and Claude Fable outperforms Claude judges)','(TF-IDF and Sentence-BERT outperform BERT and Word2Vec, and the Claude judges outperform the embedding methods and GPT)')
sub(301,'This means a pure zero-shot comparison cannot be done for Claude Sonnet as a subset of the pairs was handled by an explicit substring-matching rule in the pipeline.','Claude Sonnet was re-run as a pure zero-shot judge with no string-matching rule, so this caveat no longer applies.')
sub(301,'Unlike the three run data type of GPT, the Claude family of models has no data of run-to-run stability, as each Claude model was only used once per pair (non-repeats for each run).','Like GPT, Haiku, Sonnet and Opus were each run three times per pair (majority vote); the three runs agreed on every pair for 266 (Haiku), 290 (Sonnet) and 291 (Opus) of the 300 pairs.')
sub(308,'all ten of the methods','all nine of the methods')
sub(360,'ten-method','nine-method')
sub(419,'all nine automated methods','all eight automated methods')
sub(687,'all nine automated models','all eight automated models')
sub(724,'The top LLM judges (Claude Opus and Fable) were the most consistent on paraphrased pairs, with paraphrase recalls of 0.90 and 0.94 respectively; Haiku and Sonnet had identical scores of 0.83.','The Claude judges were far more consistent on paraphrased pairs, with paraphrase recalls of 0.83 (Sonnet), 0.80 (Opus) and 0.76 (Haiku).')
sub(751,'all four Claude judges','all three Claude judges')
sub(751,'among the four Claude variants','among the three Claude variants')
sub(751,'weakest of the nine automated methods','weakest of the eight automated methods')
sub(751,'Claude Fable, followed by Claude Opus (F1 = 0.967), Claude Haiku, and Claude Sonnet (F1 = 0.943), have the best scores.','Claude Sonnet (F1 = 0.942), followed by Claude Opus (0.931) and Claude Haiku (0.917) (three-run majority votes), have the best scores.')
sub(751,'But the 300-pair data set was not tested for statistical significance of these differences.','On the 300 pairs, exact McNemar tests with Holm correction (Section 4.2) show that every Claude judge is significantly better than every embedding method and GPT, while Haiku, Sonnet and Opus are not significantly different from one another.')
sub(752,'the ranking of Claude Fable and Opus best overall','the ranking of the Claude judges best overall')
sub(752,'To clarify, our finding is not an explicit zero-shot comparison for Claude Sonnet since a portion of states within the Sonnet pipeline applied an explicit string-similarity rule to a subset of pairs across the full 300-pair set (Section 3.2), not only within the 20-pair subset.','Claude Sonnet was re-run as a pure zero-shot judge with no string-matching rule (three runs, majority vote), and these clean results replace the earlier rule-assisted Sonnet results throughout.')
sub(756,'five LLM judges, and seven','four LLM judges, and seven')
sub(756,'Among the five LLM judges, Claude Fable performed best (F1 = 0.980), followed by Opus (0.967), Haiku and Sonnet (0.943 each), and GPT, the weakest of all nine automated methods','Among the four LLM judges, Claude Sonnet performed best (F1 = 0.942), followed by Opus (0.931), Haiku (0.917) and GPT, the weakest of all eight automated methods')
sub(756,'among the ten methods','among the nine methods')
sub(756,'each Claude judge was asked only once per pair, so, unlike GPT’s three-run design, no run-to-run consistency data is available for the Claude judges.','Haiku, Sonnet and Opus were each run three times per pair (majority vote), like GPT.')
sub(756,'No significance testing was performed on the full 300-pair comparison, so its rankings should be read as point estimates rather than statistically proven differences (see Limitations, above).','On the full 300 pairs, exact McNemar tests with Holm correction found 21 of 28 pairwise differences significant (Section 4.2).')
sub(756,'Future work should replicate each LLM judge multiple times per pair, extend McNemar/Holm significance testing to the full 300-pair comparison, report','Future work should report')
sub(417,'the same four Claude judges','the same three Claude judges')
sub(417,'ranges between 0.943 and 0.980','ranges between 0.917 and 0.943')
sub(417,'comparisons of GPT with each of the four Claude judges, for which the p values were 0.70','comparisons of GPT with Haiku and with Opus, for which the p values were 0.56 (GPT versus Sonnet: 1.00)')
m4=re.search(r'There was no significance test conducted on comparing the 300 pairs.*$',T[417]); assert m4
sub(417,m4.group(),'The corresponding tests on the full 300 pairs are reported in the next paragraph.')
repl[417]=cur(417)+newp('Significance on the full 300-pair set. Pairwise exact McNemar tests with Holm correction were run across the eight methods that cover all 300 pairs (28 comparisons; the human majority is excluded because it exists only for the 20-pair subset). 21 of 28 differences were significant at α = 0.05. The seven non-significant comparisons were TF-IDF vs Sentence-BERT (Holm-adjusted p = 1.00), Word2Vec vs BERT (0.20), Word2Vec vs GPT (0.58), BERT vs GPT (1.00), Haiku vs Sonnet (0.84), Haiku vs Opus (1.00) and Sonnet vs Opus (1.00). All three Claude judges were significantly better than TF-IDF, Sentence-BERT, BERT, Word2Vec and GPT. Embedding-method predictions are out-of-fold (5-fold CV thresholds); failed or tied LLM outputs are counted as wrong.',like=417)
repl[294]=newp('LLM judge run details. gpt-6-luna (model identifier as recorded in the project notes; the API response model string was not logged) was called through the OpenAI chat-completions API in three independent runs per pair; the output files were last written on 16 November 2026. The sampling temperature was not set (provider default), and a cap of 600 completion tokens was used, which caused 18 of 900 calls to return empty (counted as wrong). The three Claude judges were not called through the Anthropic API; they were run as Claude Code sub-agent sessions selected by model alias (haiku, sonnet, opus), so a sampling temperature could not be set (environment default) and exact version strings were not logged. Haiku, Sonnet and Opus were each run three times per pair on 27 November 2026 (majority vote; ties counted as wrong); Sonnet was re-run without any string-matching rule. Each agent judged 50 pairs per call and saw only Text A and Text B, never the gold label. The exact prompts are given in Appendix C.',like=294)
repl[295]=newp(' Unlike the four embedding methods, the LLM judges received no per-method threshold tuning and were all run as pure zero-shot judges, so the two groups of methods are not evaluated under an identical protocol.',like=295)
repl[754]=newp('Several limitations qualify these results. The literature search and selection process (Section 2.1) was not a formally documented, reproducible systematic review. The human survey used seven informally recruited, convenience-sampled raters on a 20-pair subset only, which limits statistical power and generalizability. The LLM judges received no threshold tuning, unlike the embedding methods, so the two groups were not compared under a fully identical protocol. The Claude judges were run as Claude Code sub-agent sessions rather than through the API, so sampling temperature could not be controlled or reported. The dataset’s negative (“unrelated”) pairs were constructed by random cross-pairing rather than drawn from topically similar but independently written sources, so detection performance may not generalize to harder, same-topic negatives. A sanity check of the paraphrased class found that only 58 of 100 pairs had a Sentence-BERT cosine similarity of at least 0.5 after both sides were cut to their first 1–3 sentences (maximum 500 characters), and many low-similarity pairs are not recognizable paraphrases (the obfuscated PAN spans are heavily scrambled and the truncation can misalign the two sides), so the paraphrased class likely contains pairs that are effectively unrelated and its recall figures should be read with that in mind. Finally, judge latency and per-call API cost were not systematically measured, limiting the inference-time comparison to wall-clock timing on local, CPU-only runs.',like=754)
# Appendix C after ethics statement
ap=[newp('Appendix C. Judge prompts',like=None)]
gpt='''You are judging a pair of text passages.
Classify their relationship as exactly one of:
- plagiarized: Text B is a verbatim or near-verbatim copy of Text A.
- paraphrased: Text B expresses the same content as Text A in different words.
- unrelated: the passages do not share the same content.

Text A: {a}

Text B: {b}

Reply with only a JSON object: {"reasoning": "<one or two sentences>", "label": "<plagiarized|paraphrased|unrelated>"}'''
cl='''You are a zero-shot judge. Read chunk_k.csv (columns pair_id,text_a,text_b; 50 rows). For EACH pair, judge it yourself by reading both texts. Do NOT write code, scripts, string matching or similarity computations to decide labels. Judge prompt for each pair: "You are judging a pair of text passages. Classify their relationship as exactly one of: - plagiarized: Text B is a verbatim or near-verbatim copy of Text A. - paraphrased: Text B expresses the same content as Text A in different words. - unrelated: the passages do not share the same content." Then write a CSV with header pair_id,label and one row per pair, label being exactly plagiarized, paraphrased or unrelated.'''
ap.append(newp('C.1 gpt-6-luna (exact prompt, one user message per pair):'))
ap+= [newp(l) for l in gpt.split('\n') if l.strip()]
ap.append(newp('C.2 Claude judges (Haiku, Sonnet, Opus; instruction given to each sub-agent, chunk file path omitted). The Claude agents answered with a label only, not the JSON reasoning format used for gpt-6-luna, so the two prompts are not byte-identical:'))
ap.append(newp(cl))
k=[i for i,t in enumerate(T) if t.startswith('Ethics statement.')]; assert len(k)==1
repl[k[0]]=cur(k[0])+''.join(ap)

# ---- #12-14: criteria vs final list (flag, do not invent)
sub(67,'(iii) indexed in IEEE Xplore,','(iii) indexed in IEEE Xplore or ScienceDirect,')
sub(68,'OR not published on IEEE Xplore OR not indexed on IEEE Xplore','OR not published on or indexed in IEEE Xplore or ScienceDirect')
repl[69]=cur(69)+newp('Consistency note on the search record. The search string above contains LLM/GPT terms, but papers [1] and [17] (Word2Vec/GloVe-based plagiarism detection, no LLM component as described in Section 2.3) would not be expected to match it; they entered through the additional, undocumented searches described above. Papers [11] (Journal of King Saud University – Computer and Information Sciences) and [15] (Egyptian Informatics Journal) are ScienceDirect-hosted, which is why criterion (iii) is stated here as IEEE Xplore or ScienceDirect. The date and hit count of the IEEE Xplore search were not recorded, so they cannot be reported; the search should be re-run and documented, and a Scopus or Web of Science search added, before this section can be called a reproducible systematic search.',like=69)
sub(214,'Reliability','Reliability notes (scored in Table 2b)')
# ---- #25: quality assessment (scored from this manuscript's own description of each study)
Y,N,U='✓','✗','?'
QA={1:(Y,U,U,N,Y),2:(Y,Y,U,N,Y),3:(Y,Y,U,N,Y),4:(N,U,U,U,N),6:(Y,N,N,U,N),7:(Y,Y,U,U,N),8:(Y,Y,U,U,N),9:(Y,Y,U,U,N),
10:(N,U,N,U,Y),11:(U,Y,U,Y,Y),12:(Y,Y,U,Y,Y),13:(U,N,N,U,Y),14:(Y,U,N,Y,Y),15:(Y,Y,Y,U,Y),16:(Y,Y,N,U,Y),17:(Y,Y,N,Y,Y),19:(Y,Y,U,U,Y),20:(Y,Y,N,N,Y)}
def tc(w,t,b=False,sz=20):
    return f'<w:tc><w:tcPr><w:tcW w:type="dxa" w:w="{w}"/></w:tcPr><w:p><w:pPr><w:spacing w:after="0"/><w:jc w:val="left"/></w:pPr><w:r><w:rPr>{"<w:b/>" if b else ""}<w:sz w:val="{sz}"/>{HL}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r></w:p></w:tc>'
W=[700,1400,1400,1400,1400,1400,1371]
def tr(cells,hdr=False,sz=20): return '<w:tr><w:trPr><w:cantSplit/>'+('<w:tblHeader/>' if hdr else '')+'</w:trPr>'+''.join(tc(w,t,hdr,sz) for w,t in zip(W,cells))+'</w:tr>'
rows=[tr(['Ref','Q1 Dataset and size reported (n ≥ 100)','Q2 Baseline comparison','Q3 Validation beyond one split (CV, repeats, significance, cross-dataset)','Q4 Reported metrics internally consistent','Q5 Plagiarism/paraphrase ground truth','Score (✓ of 5)'],True,16)]
for r in range(1,21):
    if r in QA: rows.append(tr([f'[{r}]',*QA[r],str(sum(x==Y for x in QA[r]))]))
    else: rows.append(tr([f'[{r}]','n/a','n/a','n/a','n/a','n/a','survey (not scored)']))
tbl='<w:tbl><w:tblPr><w:tblW w:type="auto" w:w="0"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblBorders>'+''.join(f'<w:{x} w:val="single" w:sz="4" w:space="0" w:color="000000"/>' for x in ('top','left','bottom','right','insideH','insideV'))+'</w:tblBorders></w:tblPr><w:tblGrid>'+''.join(f'<w:gridCol w:w="{w}"/>' for w in W)+'</w:tblGrid>'+''.join(rows)+'</w:tbl>'
qa_text=[newp('Quality assessment of the reviewed studies. To make the reliability column objective, each empirical study was checked against five fixed criteria: Q1 the evaluation dataset and its size are reported and not trivially small (n ≥ 100 items); Q2 the proposed method is compared with at least one baseline; Q3 the result is validated beyond a single train/test split (cross-validation, repeated runs, significance testing or cross-dataset evaluation); Q4 the reported precision, recall, F1 and accuracy are internally consistent; Q5 the task has plagiarism or paraphrase ground-truth labels (not AI-text, source-code or graded-similarity proxies). A tick means the criterion is met, a cross means the review text records that it is not met, and a question mark means the review text does not record it (counted as not met in the score). The two surveys, [5] and [18], run no experiments and are not scored.',like=277 if False else 276),
 newp('Table 2b. Quality-assessment scores for the 20 reviewed studies (scored from the study descriptions recorded in this review, not by re-reading the original papers; code availability and human evaluation are not recorded for most studies and are therefore not used as criteria).',like=276), None,
 newp('Reading the table: the highest scores (4 of 5) are [12], [15] and [17]; [4] scores 0 of 5 and [6], [10] and [13] score 1 of 5. Because many cells are unrecorded, scores are lower bounds, and Q3 is the criterion most often unmet or unrecorded.',like=276)]
repl[276]=cur(276)+qa_text[0]+qa_text[1]+tbl+qa_text[3]
# ---- remove Fable rows
n=0
for i,t in enumerate(T):
    if t=='LLM: Claude Fable':
        if T[i+1]=='' :
            assert T[i+5+8]=='gold plagiarized'
            for j in range(i,i+17): repl[j]='<!--DEL-->'
        else: repl[i]='<!--DEL-->'
        n+=1
print('fable rows removed',n)
# ---- rebuild
out=[];pos=0
for i,m in enumerate(ms):
    out.append(d[pos:m.start()]); out.append(repl.get(i,m.group())); pos=m.end()
out.append(d[pos:]); nd=''.join(out)
nd=re.sub(r'<w:tr(?: [^>]*)?>((?!</w:tr>).)*<!--DEL-->((?!</w:tr>).)*</w:tr>','',nd,flags=re.S)
nd=nd.replace('<!--DEL-->','')
nd=re.sub(r'<w:tbl>((?!</w:tbl>|<w:tr[ >]).)*</w:tbl>','',nd,flags=re.S)
assert '<!--DEL-->' not in nd
zo=zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED)
for it in z.infolist(): zo.writestr(it, nd.encode('utf8') if it.filename=='word/document.xml' else (open('/home/hasan/AIE511/work/'+it.filename.split('/')[-1],'rb').read() if it.filename in ('word/media/image2.png','word/media/image3.png') else z.read(it.filename)))
zo.close()
for t in ('commentRangeStart','commentRangeEnd','commentReference'): print(t,nd.count(t))
print('yellow',nd.count(HL))
