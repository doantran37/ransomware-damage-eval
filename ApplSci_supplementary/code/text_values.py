"""Values quoted in the text of the paper that are not in a table -> tables/Text_values.csv
usage: python text_values.py [directory with the json files] [output directory]"""
import json,os,sys,csv
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S=sys.argv[1] if len(sys.argv)>1 else HERE+'/summary'; O=sys.argv[2] if len(sys.argv)>2 else HERE+'/tables'; os.makedirs(O,exist_ok=True)
J=lambda n:json.load(open(f'{S}/{n}.json')); R4,PO,C7,C8,D7=J('res4'),J('pol4'),J('chk7'),J('chk8'),J('dr7'); r=[]
add=lambda sec,what,v,u,src:r.append([sec,what,v,u,src])
for c,l,b in(('oof','out-of-fold','0.05'),('strict','strict','0.05'),('oof','out-of-fold','0.01')):
    q=R4[f'b{b}|gbdt|{c}']; add('4.6',f'gradient boosting, {l}, budget {float(b)*100:.0f} %: E',f"{q['E']:.1f}",'MB','res4b.py'); add('4.6',f'gradient boosting, {l}, budget {float(b)*100:.0f} %: realised false-alarm rate',f"{100*q['fp']:.1f}",'%','res4b.py')
f=C7['fail|mlp']; add('4.6','multilayer perceptron: folds with a fallback threshold',len(f),'of 60','chk7.py'); add('4.6','the same with every observed score as candidate',C7['grid|mlp']['failobs'],'of 60','chk7.py')
add('4.6','benign calibration executions with score 1 in those folds, minimum',int(min(x[0] for x in f)),'of 50','chk7.py'); add('4.6','the same, maximum',int(max(x[0] for x in f)),'of 50','chk7.py')
for m,q in C8.items():
    z=q['1e-12']; add('3.5',f'logit transformation, {m}: test decisions that change in time or outcome',int(z['changed']),f"of {int(q['n'])}",'chk8.py'); add('3.5',f'logit transformation, {m}: E before',f"{q['E']:.2f}",'MB','chk8.py'); add('3.5',f'logit transformation, {m}: E after',f"{z['E']:.2f}",'MB','chk8.py')
for m in('gbdt','mlp','rf','cnn','lstm','logreg'):
    for c,l in(('None|0.05','terminate 5 %'),('0.1|0.01','arm 10 %, terminate 1 %')): add('4.8.1',f'{m}, {l}: attacks never terminated',f"{100*(1-PO[f'{m}|strict|{c}']['kill']):.1f}",'%','res4b.py')
    add('4.8.1',f'{m}: attacks that only arm the snapshot',f"{100*C7[f'miss|{m}|0.1|0.01']['snaponly']:.1f}",'%','chk7.py')
c=D7['cnn|0.2']; p=D7['per|30.0']
for l,q,L in(('CNN, arm 20 %, terminate 1 %',c,PO['cnn|strict|0.2|0.01']['L']),('periodic snapshots, 30 s',p,p['L'])): add('4.8.2',l+': storage per benign execution',f"{q['ben']:.1f}",'MB','dr7.py (precomputed from the traces)'); add('4.8.2',l+': storage per attack',f"{q['atk']:.1f}",'MB','dr7.py (precomputed from the traces)'); add('4.8.2',l+': L',f'{L:.1f}','MB','res4b.py, per4.py')
with open(O+'/Text_values.csv','w',newline='',encoding='utf-8') as f: w=csv.writer(f,lineterminator='\n'); w.writerow(['Section','Quantity','Value','Unit','Script']); w.writerows(r)
for x in r: print(*x[:4],sep=' | ')
