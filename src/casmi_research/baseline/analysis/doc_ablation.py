# Provenance: original.
import sys; sys.argv=[sys.argv[0],'out/main7/val_table.parquet']
exec(open('src/casmi_research/baseline/analysis/ranker_cv.py',encoding='utf8').read().split("if __name__")[0])
DOCF=[c for c in BASE if c.startswith('doc_') or c=='in_pc']
print('doc features:', DOCF)
print('all', cv(BASE))
print('no doc', cv([c for c in BASE if c not in DOCF]))
print('only np/in_pc/lotus', cv([c for c in BASE if c not in DOCF]+['doc_np','in_pc','doc_lotus_refs']))
t=VAL[VAL.y==1]; d=VAL[VAL.y==0]
for c in ('doc_pop','doc_lsid','doc_lpmid','doc_np','in_pc'):
    print(c, 'truth mean %.2f decoy mean %.2f'%(t[c].mean(), d[c].mean()))
