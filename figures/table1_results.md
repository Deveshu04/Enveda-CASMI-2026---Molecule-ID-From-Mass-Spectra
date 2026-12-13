| Stage | Configuration | Base | MRR@25 | Base MRR@25 | Gain |
|---|---|---|---|---|---|
| Own pipeline | Retrieval with learned re-ranking | | 0.250 | | |
| Own pipeline | PubChem candidates and fingerprint network | | 0.269 | | |
| Own pipeline | Contrastive model and fragment evidence | | 0.331 | | |
| Own pipeline | Contrastive ensemble and simulator re-scoring | | 0.359 | | |
| Own pipeline | Post-hoc documentation prior | | 0.373 | | |
| Integration | Contrastive re-scoring of ranks 2-25 | C1 | 0.456 | 0.456 | +0.000 |
| Integration | Contrastive ensemble vote | C2 | 0.466 | 0.466 (published) | +0.000 |
| Integration | Contrastive ensemble vote | C3 | 0.469 | 0.467 (published) | +0.002 |
| Integration | Same-formula overlay, strength 1.0 | C4 | 0.476 | 0.472 (published) | +0.004 |
| Integration | Same-formula overlay | C5 | 0.481 | 0.477 (published) | +0.004 |
| Integration | Overlay and MIST re-sorting | C6 | 0.486 | 0.479 (published) | +0.007 |
| Integration | Same-formula overlay | C7 | 0.477 | 0.480 (published) | -0.003 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C8 | 0.495 | 0.487 | +0.008 |
| Integration | Swap rules and PubChem-isomer insertion | C9 | 0.501 | 0.492 (published) | +0.009 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C10 | 0.504 | 0.500 (published) | +0.004 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C11 | 0.509 | 0.505 (published) | +0.004 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C12 | 0.506 | 0.506 (published) | +0.000 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C13 | 0.513 | 0.509 (published) | +0.004 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C14 | 0.513 | 0.509 (published) | +0.004 |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C15 | 0.515 | 0.511 (published) | +0.004 |
| Integration | GLACIER isomer swap rules | C16 | 0.531 | 0.531 | +0.000 |
| Integration | Swap rules, arm b, 30 lists | C17 | 0.532 | 0.532 | +0.000 |
