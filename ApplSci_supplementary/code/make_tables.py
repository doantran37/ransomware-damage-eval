"""Tables 4-19 of the main text from the result files in rerun/ (or summary/) -> tables/Table_NN.csv
usage: python make_tables.py [directory with the json files] [output directory]"""
import json,os,re,csv,sys,itertools
import numpy as np
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=sys.argv[1] if len(sys.argv)>1 else HERE+'/summary'; O=sys.argv[2] if len(sys.argv)>2 else HERE+'/tables'; os.makedirs(O,exist_ok=True)
J=lambda n:json.load(open(f'{S}/{n}.json')); R4,PO,X4,C6=J('res4'),J('pol4'),J('ext4'),J('chk6')
NM=dict(gbdt='Gradient boosting',mlp='Multilayer perceptron',rf='Random forest',cnn='Causal CNN',lstm='LSTM',logreg='Logistic regression',cross='Cross-stream rule'); ORD=list(NM); PM=ORD[:6]
BEN=['AESCrypt','Firefox','Idle','Office','SDelete','Zip']; mn=lambda s:s.replace('-','−')
CI=lambda c,f='.1f':mn(f"[{format(c[0],f)}, {format(c[1],f)}]"); sg=lambda x:mn(f'{x:.1f}')
g=lambda p,m,c='strict':R4[f'{p}|{m}|{c}']; E=lambda p,m,c='strict':f"{g(p,m,c)['E']:.1f}"; F=lambda q:f"{q['fp']:.3f}"; SD=lambda r:f"{r['E']:.1f}"+(f" ± {r['sd']:.1f}" if r['n']>1 else ''); MD=lambda r:f"{np.median(r['fam']):.1f}"
def boot(x): x=np.array(x); return np.percentile([x[list(i)].mean() for i in itertools.product(range(6),repeat=6)],[2.5,97.5])
def out(n,h,rows):
    with open(f'{O}/Table_{n:02d}.csv','w',newline='',encoding='utf-8') as f: w=csv.writer(f,lineterminator='\n'); w.writerow(h); w.writerows(rows)
out(4,['Model','Protocol','Train → test, tested pair','AUC','Detection','FP','Crossing (s)','E (MB)'],[[NM[m],p,l,f"{r['auc']:.3f}",f"{r['det']:.2f}",F(r),f"{r['t']:.1f}",SD(r)] for m in('gbdt','mlp','cnn') for p,l in(('fam','i3 → i3, unseen'),('hwonly','i3 → Celeron, seen'),('hw','i3 → Celeron, unseen'),('cel','Celeron → Celeron, unseen')) if f'{p}|{m}|strict' in R4 for r in[g(p,m)]])
PR=('fam','famvar','hw','hwonly','mix','rand'); out(5,['Model',*PR],[[NM[m]]+[E(p,m) for p in PR] for m in ORD])
out(6,['Model','AUC','Detection','FP [95 % CI]','E (MB) [95 % CI]','Median','Fallback'],[[NM[m],f"{r['auc']:.3f}",f"{r['det']:.2f}",F(r)+' '+CI(r['FPci'],'.2f'),SD(r)+' '+CI(r['Eci'],'.0f'),MD(r),f"{int(r['fail'])}/{int(r['nf'])}"] for m in ORD for r in[g('fam',m)]])
out(7,['Model','0 of 10','1 of 10','2 of 10','Strict, 5 % budget'],[[NM[m]]+[SD(dict(X4[f'eq|{m}|{k}'],n=1 if m in('logreg','cross') else 10)) for k in(0,1,2)]+[E('fam',m)] for m in ORD])
out(8,['Model','Conti','Darkside','LockBit','REvil','Ryuk','WannaCry','Difference [95 % CI]','p'],[[NM[m]]+[f'{x:.1f}' for x in g('fam',m)['fam']]+([sg(q['d'])+' '+CI(q['ci'],'.0f'),f"{q['p']:.2f}"] if q else ['reference','—']) for m in ORD for q in[R4.get(f'diff|{m}')]])
out(9,['Model','Protocol','Operations × 4 KB','Actual bytes','Unique blocks','L'],[[NM[m],p]+[f'{q[k]:.1f}' for k in('ops0.9','byt0.9','uni0.9','L')] for m in('gbdt','mlp') for p in('fam','hwonly','hw') for q in[X4[f'units|{m}|{p}']]])
out(10,['Model','Mean E','Mean L','Spearman, 130 runs','Spearman, 6 family means'],[[NM[m],f"{q['E']:.1f}",f"{q['L']:.1f}",f"{q['rho']:.2f}",f"{q['rho6']:.2f}"] for m in ORD for q in[X4[f'el|{m}']]])
fx={}
for l in open(f'{S}/matched_2x2.txt'):
    if not l.startswith(' '): cur=l.split()[0]; continue
    q=re.search(r"family (\w+)\s+benign (\w+) FP ([\d.]+) det ([\d.]+) E ([\d.]+).*fallback (\d+) sd ([\d.]+) E ex-WannaCry ([\d.]+)",l); fx[cur,q[1],q[2]]=q
out(11,['Model','Ransomware family','Benign program','Detection','FP','E (MB)','E without WannaCry','Fallback'],[[NM[m],a,b,q[4],q[3],f'{q[5]} ± {q[7]}',q[8],f'{q[6]}/60'] for m in('gbdt','mlp') for a,b in(('seen','seen'),('unseen','seen'),('seen','unseen'),('unseen','unseen')) for q in[fx[m,a,b]]])
row=lambda l,m,r,o:[*l,f"{r['auc']:.3f}",f"{r['det']:.2f}",F(r)]+([MD(r),SD(r)] if o else [SD(r),MD(r)])
out(12,['Model','Features','AUC','Detection','FP','Median E','E (MB)'],[row((NM[m],l),m,g('fam',m) if not t else R4[f'{t}|{m}'],1) for m in('gbdt','mlp','cnn') if f'nox1_|{m}' in R4 and f'nox2_|{m}' in R4 and f'nox12_|{m}' in R4 for t,l in(('','all 24'),('nox1_','without X₁'),('nox2_','without X₂'),('nox12_','without both'))])
out(13,['Configuration','Model','AUC','Detection','FP','E (MB)','Median E'],[row((l,NM[m]),m,g('fam',m) if not t else R4[f'{t}|{m}'],0) for t,l in(('','All 24 columns, 0.5 s'),('no21_','Without duplicate column 21'),('noent_','Without nine entropy features'),('W0.25_','Window 0.25 s'),('W1.0_','Window 1 s'),('W2.0_','Window 2 s')) for m in('gbdt','mlp')])
out(14,['Model']+[x for b in(1,5,10,20) for x in(f'E, {b} %','FP')],[[NM[m]]+[x for b in('0.01','0.05','0.1','0.2') for q in[R4[f'b{b}|{m}|strict']] for x in(f"{q['E']:.1f}",F(q))] for m in ORD])
out(15,['Model','AUC','Out-of-fold: E','FP','Strict: E','FP','Fallback folds','Strict, fallback folds left out: E'],[[NM[m],f"{g('fam',m)['auc']:.3f}",E('fam',m,'oof'),F(g('fam',m,'oof')),E('fam',m),F(g('fam',m)),f"{int(g('fam',m)['fail'])}/{int(g('fam',m)['nf'])}",f"{R4[f'b0.05|{m}|strict|drop']['E']:.1f}"] for m in ORD])
out(16,['Model',*BEN],[[NM[m]]+[round(100*x) for x in g('fam',m)['ben']] for m in ORD])
PL=lambda m,c,k='strict':PO[f'{m}|{k}|{c}']; C3=(('None|0.05','terminate 5 %'),('0.1|0.01','arm 10 %, terminate 1 %'),('0.2|0.01','arm 20 %, terminate 1 %'))
out(17,['Model','Response','L (MB)','False termination','SD','Max.','Attacks acted on','Attacks not terminated','Storage, benign (MB)'],[[NM[m],l,f"{r['L']:.1f}"+(f" ± {r['Lsd']:.1f}" if m!='logreg' else ''),f"{r['term']:.1f} %",f"{r['tsd']:.1f} %" if m!='logreg' else '—',f"{r['tmax']:.1f} %",f"{r['stop']:.2f}",f"{100*(1-r['kill']):.1f} %",f"{r['disk']:.{2 if 0<r['disk']<1 else 1}f}"] for m in PM for c,l in C3 for r in[PL(m,c)]])
out(18,['Model','Calibration','ΔL, executions weighted equally (MB) [95 % CI]','ΔL, families weighted equally (MB) [95 % CI]','Δ false termination (points) [95 % CI]','Added storage (MB) [95 % CI]'],[[NM[m],{'strict':'strict','oof':'out-of-fold'}[c],sg(q['L'])+' '+CI(q['Lci']),sg(w['fam'])+' '+CI(w['famci']),sg(q['term'])+' '+CI(q['tci']),f"{r['disk']:.{1 if r['disk']>=1 else 2}f} "+CI(r['dci'],'.0f' if r['disk']>=1 else '.2f')] for m in PM for c in(('strict','oof') if m in('gbdt','mlp','cnn') else('strict',)) for q,r,w in[(PO[f'{m}|{c}|0.1|0.01|delta'],PL(m,'0.1|0.01',c),C6[f'dl|{m}|{c}|0.1|0.01'])]])
out(19,['Model','Response',*BEN],[[NM[m],l]+[f"{100*x/(10 if m=='logreg' else 100):.0f}" for x in PL(m,c)['prog']] for m in PM for c,l in(('None|0.05','terminate 5 %'),('0.1|0.01','10 % / 1 %'))])
print('16 tables ->',O)
