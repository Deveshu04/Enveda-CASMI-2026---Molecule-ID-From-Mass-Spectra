"""Provenance: original.

The notebook's insertion rule replayed on class3_gate*.json, with the answer at rank 1 of the community list.

Database situation: the 25-list is the answer followed by 24 window structures (the 24 best by contrastive score, or
24 random ones); generated structures are inserted by the rule of the novel-structure insertion cell, and the loss is 1 - 1/rank of the
answer. Novel situation: the list holds 24 window structures only and the answer can enter from the channel.
Generated structures are scored cs + b * log(number of producing parents).

    python src/casmi_research/isomers/novel_structures/analysis/class3_gate_rule.py <class3_gate_own_k40.json>
"""
import sys, json, numpy as np

D = json.load(open(sys.argv[1])); rng = np.random.default_rng(0)


def insert(list_cs, gens, delta, nmax):
    sc = list(list_cs); tags = list(range(len(sc)))
    for g, tag in sorted(gens, key=lambda x: -x[0])[:nmax]:
        pos = sum(c > g - delta for c in sc)
        if pos >= 25: continue
        sc = sc[:pos] + [g - delta] + sc[pos:]; tags = tags[:pos] + [tag] + tags[pos:]
    return tags[:25]


print(f'{len(D)} molecules, answer generated {np.mean([m["truth_generated"] for m in D]):.3f}')
print('b, delta, max: database loss (top-24 / random-24 window) | novel MRR (top / random)')
for b in (0.0, 0.05, 0.1):
    for delta in (0.10, 0.15, 0.20, 0.25):
        for nmax in (3, 5):
            res = {}
            for mode in ('top', 'rand'):
                cost, gain = [], []
                for m in D:
                    win = [s for _, s in m['window']]
                    others = sorted(win, reverse=True)[:24] if mode == 'top' else (list(rng.choice(win, min(24, len(win)), replace=False)) if win else [])
                    gen = [(s + b * np.log(n), 'g') for _, s, p, n in m['generated']]
                    tags = insert([m['truth_score']] + others, gen, delta, nmax)
                    r = tags.index(0) + 1 if 0 in tags else 99
                    cost.append(1 - (1 / r if r <= 25 else 0))
                    g2 = gen + ([(m['truth_score'] + b * np.log(m['truth_parent'][1]), 'T')] if m['truth_generated'] else [])
                    tags = insert(others, g2, delta, nmax)
                    gain.append(1 / (tags.index('T') + 1) if 'T' in tags else 0.0)
                res[mode] = (np.mean(cost), np.mean(gain))
            print(f'b {b:.2f} delta {delta:.2f} max {nmax}: loss {res["top"][0]:.3f} / {res["rand"][0]:.3f} | novel {res["top"][1]:.3f} / {res["rand"][1]:.3f}')
