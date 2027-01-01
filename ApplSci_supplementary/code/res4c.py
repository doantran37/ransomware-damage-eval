"""Adds the cel protocol and the feature-removal/window-length runs (env WIN selects the window length) to res4.json"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys,os; os.environ['M']='gbdt,mlp'; from res4b import *
W=os.environ.get('WIN')
if W: 
    for m in have: R4[f'W{float(W)}_|{m}']=pack('fam',m,tag=f'W{float(W)}_')
else:
    for m in have:
        for c in('strict','oof'): R4[f'cel|{m}|{c}']=pack('cel',m,mode=c)
        for t in('noent_','no21_'): R4[f'{t}|{m}']=pack('fam',m,tag=t)
for k,r in R4.items():
    if k.startswith(('cel','noent','no21','W')): print(k,r['n'],{a:round(r[a],3) for a in('auc','det','fp','E','sd','med','fail')})
json.dump(R4,open(ROOT+'/res4.json','w'))
