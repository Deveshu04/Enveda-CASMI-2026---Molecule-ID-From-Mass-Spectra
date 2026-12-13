# Provenance: original.
import json, sys, re
parts = sys.argv[2:]
cells = []
for p in parts:
    src = open(p, encoding='utf8').read()
    for blk in re.split(r'^# %%', src, flags=re.M)[1:]:
        md = blk.startswith(' [markdown]')
        body = blk[len(' [markdown]'):] if md else blk
        body = body.strip('\n')
        if md:
            body = '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))
        if not body.strip(): continue
        cells.append({'cell_type': 'markdown' if md else 'code', 'metadata': {}, 'source': body.splitlines(True),
                      **({} if md else {'outputs': [], 'execution_count': None})})
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
      'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
json.dump(nb, open(sys.argv[1], 'w', encoding='utf8'), indent=1)
print(len(cells), 'cells')
