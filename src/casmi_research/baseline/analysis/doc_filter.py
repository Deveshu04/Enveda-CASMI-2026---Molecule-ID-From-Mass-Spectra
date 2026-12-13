# Provenance: original.
import sys; sys.argv=[sys.argv[0],'out/main7/val_table.parquet']
exec(open('src/casmi_research/baseline/analysis/ranker_cv.py',encoding='utf8').read().split("if __name__")[0])
t = VAL[VAL.y == 1].set_index('mol')
impossible = t[(t.in_pc == 0) & (t.coco == 0) & (t.n_lib == 0)].index
print('molecules whose truth is in neither PubChem, COCONUT nor the library:', len(impossible), 'of', VAL.mol.nunique())
VAL = VAL[~VAL.mol.isin(impossible)].reset_index(drop=True)
DOCF=[c for c in BASE if c.startswith('doc_') or c=='in_pc']
print('filtered, all features', cv(BASE))
print('filtered, no doc', cv([c for c in BASE if c not in DOCF]))
print('filtered, doc without in_pc', cv([c for c in BASE if c != 'in_pc']))
