| Stage | Configuration | Base | Public | Private | Base public | Base private |
|---|---|---|---|---|---|---|
| Own pipeline | Retrieval with learned re-ranking | | 0.250 | 0.256 | | |
| Own pipeline | PubChem candidates and fingerprint network | | 0.269 | 0.265 | | |
| Own pipeline | Contrastive model and fragment evidence | | 0.331 | 0.313 | | |
| Own pipeline | Contrastive ensemble and simulator re-scoring | | 0.359 | 0.351 | | |
| Own pipeline | Post-hoc documentation prior | | 0.373 | 0.364 | | |
| Integration | Contrastive re-scoring of ranks 2-25 | C1 | 0.456 | 0.361 | 0.456 | 0.357 |
| Integration | Contrastive ensemble vote | C2 | 0.466 | 0.355 | 0.466* |  |
| Integration | Contrastive ensemble vote | C3 | 0.469 | 0.356 | 0.467* |  |
| Integration | Same-formula overlay, strength 1.0 | C4 | 0.476 | 0.35 | 0.472* |  |
| Integration | Same-formula overlay | C5 | 0.481 | 0.35 | 0.477* |  |
| Integration | Overlay and MIST re-sorting | C6 | 0.486 | 0.353 | 0.479* |  |
| Integration | Same-formula overlay | C7 | 0.477 | 0.354 | 0.480* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C8 | 0.495 | 0.354 | 0.487 | 0.358 |
| Integration | Swap rules and PubChem-isomer insertion | C9 | 0.501 | 0.346 | 0.492* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C10 | 0.504 | 0.365 | 0.500* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C11 | 0.509 | 0.362 | 0.505* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C12 | 0.506 | 0.36 | 0.506* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C13 | 0.513 | 0.36 | 0.509* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C14 | 0.513 | 0.354 | 0.509* |  |
| Integration | Isomer swap rules E:gl, O:gl>0.1 | C15 | 0.515 | 0.36 | 0.511* |  |
| Integration | GLACIER isomer swap rules | C16 | 0.531 | 0.362 | 0.531 | 0.364 |
| Integration | Swap rules, arm b, 30 lists | C17 | 0.532 | 0.377 | 0.532 | 0.370 |
