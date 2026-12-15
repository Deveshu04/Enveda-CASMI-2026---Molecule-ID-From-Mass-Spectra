# 1. Problem and evaluation

## Task

Given the tandem mass spectra (MS/MS) of one small molecule, return up to 25 candidate 2D structures as SMILES, best first.
The molecules come from complex biological extracts, mostly natural products, and many have never been described before.
This is the CASMI 2026 challenge [[Healey2026]](references.md#healey2026), which revives the Critical Assessment of Small
Molecule Identification [[Schymanski2013]](references.md#schymanski2013).

## Data

All data is the challenge data, licensed by Enveda for non-commercial and academic use; none of it is in this repository.

| Set | Instrument | Chemistry | Use here |
|---|---|---|---|
| `enveda-180` (about 183,000 structures) | timsTOF, as the test set | mostly synthetic screening compounds | training, held-out validation |
| public spectral libraries (MassBank, MoNA, MS-DIAL, RIKEN, Pluskal, Spectraverse) | Orbitrap, QTOF | includes natural products | training, library search |
| `enveda-np-examples` (250 structures) | timsTOF | natural products | the one set that matches the test set on both instrument and chemistry |
| hidden test set | timsTOF | natural products, known and novel | evaluation only |

Properties of the hidden test set, from the challenge description and our own measurements: about 400 molecules and about
1,500 spectra (1 to 16 per molecule), neutral masses 157 to 1,159 Da (median 348), ten adduct types including
`[M-2H2O+H]+` and `[M-H2O-H]-`. The challenge describes three kinds of molecule: (1) structures with public reference
spectra, (2) structures in PubChem [[Kim2023]](references.md#kim2023) or COCONUT [[Sorokina2021]](references.md#sorokina2021)
without public spectra, and (3) structures in neither database. Their mix is not disclosed.

## Metric

Mean reciprocal rank at 25:

    MRR@25 = (1/U) Σ_u 1 / rank_u

where `rank_u` is the position of the first correct structure in the list for molecule `u`, and a molecule scores 0 when no
listed structure is correct. A prediction is correct when the first block of its InChIKey (the InChIKey14, which ignores
stereochemistry) equals that of the answer after RDKit [[RDKit]](references.md#rdkit) tautomer canonicalisation.

## How results were measured

Every score in this repository is MRR@25 of a complete notebook run on the challenge's hidden test set, on one of two splits:

- the **public split**, about 31% of the set (roughly 130 molecules), scored throughout the competition and the only thing
  any selection could use. One molecule moved to rank 1 is worth about 0.008 there, so a difference of 0.001 to 0.003 is
  one molecule shifting a rank or two.
- the **private split**, the remaining 69%, revealed only after the deadline.

`results/progression.csv` carries both for every configuration we ran. The private ranking was still provisional when these
numbers were taken: the scores themselves are final, and only positions can move, if a team is removed for a rules
violation.

The two splits disagree sharply at the top. Our selected configuration scored 0.532 public and 0.384 private, 293rd of 7,425
teams. The components we added to it were worth nothing on the public split and +0.014 on the private one, and our own
pipeline, abandoned at 0.373 public, scored 0.364 private against 0.370 for the stack that replaced it (Fig. 2, Fig. 7).
Everything below that was measured on the public split should be read with that in mind.

Diagnostic evaluations on the scored part estimated that our best lists held the correct structure at rank 1 for about 62,
at rank 2 for about 8, and nowhere in the list for about 50 of every 127 molecules. Two consequences shape most of the work
that follows:

- A rule that swaps ranks 1 and 2 gains half a molecule for each list it corrects and loses half for each right leader it
  moves down. Because right leaders outnumber answers at rank 2 by about eight to one, the rule pays only if it fires about
  eight times as readily on lists whose answer is at rank 2 as on lists whose leader is right.
- The largest share of the remaining error is structures absent from every list, which only better candidate generation can
  reach.

Offline measurements use held-out training molecules: `enveda-np-examples` for natural products on the test instrument, and
folds of structure clusters (Section 3) or a 1-in-40 InChIKey split for the rest. Each document states which set a number
comes from.
