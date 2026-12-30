# De Sitter vacua of four-dimensional maximal supergravity with SO(3) x SO(3) symmetry are unstable

**Arhan Canli** (Quantavane). Preprint, version 1.0, 30 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

Supergravity in four dimensions with the largest possible amount of supersymmetry (32 supercharges) has 70 scalar fields. A gauging gives them a potential V. A critical point with V > 0 describes a de Sitter universe. All examples that we have found in the literature are unstable. Dall'Agata and Inverso ([arXiv:1211.3414](https://arxiv.org/abs/1211.3414)) found examples in which the instability is as weak as one likes, and asked for a no-go theorem for metastable de Sitter vacua, or for an example.

**Theorem 1.** Take any gauging that is described by an embedding tensor (without a gauging of the trombone symmetry). Let a critical point of the potential have V > 0 and be invariant under the group SO(3) x SO(3) under which the eight gravitini form (2,2) + (2,2). Then the mass matrix has a negative eigenvalue, already on the six invariant scalar fields.

**Theorem 2.** All critical points of this kind with V > 0 are, up to equivalence, those of four families that are given in closed form. They belong to the gauge groups SO(4,4) and SO(5,3).

## In plain words
If a universe with positive vacuum energy in this theory has the symmetry of the examples that we have found in the literature, then it is not stable, whatever the gauge group is. For universes without this symmetry the question is still open.

## The idea
The invariant part of the embedding tensor consists of two 3 x 3 matrices and four vectors. The vectors can be tilted against each other, and the potential is a quadratic polynomial in the tilt. So a critical point with a tilt lies on a line of constant potential, and a second scalar field always tips this line. Without a tilt the potential is a function of one hyperbolic angle, and it has a maximum there.

## What was known, and what is added
- The de Sitter vacua of SO(4,4) and SO(5,3) with the largest symmetry, and their instability, have been known for a long time. The first tilted family is due to Dall'Agata and Inverso ([arXiv:1211.3414](https://arxiv.org/abs/1211.3414)).
- To classify critical points with a given symmetry for all gaugings is an idea of Borghese, Guarino and Roest. They did it for the group G2 ([arXiv:1209.3003](https://arxiv.org/abs/1209.3003)) and for the group considered here together with an additional discrete symmetry ([arXiv:1302.6057](https://arxiv.org/abs/1302.6057)).
- Kodama and Nozawa ([arXiv:1502.01378](https://arxiv.org/abs/1502.01378)) found the potential of the same six scalar fields for SO(4,4) and SO(5,3) in closed form, and looked for critical points by a numerical scan. For SO(4,4) they report the origin and the point of Dall'Agata and Inverso. The family (II) of our paper is a further critical point of their printed potential.
- We have not found Theorem 1, the completeness in Theorem 2 or the family (II) in the literature. The search and its gaps are described in the paper.

## What is not proved
- Anything about critical points without this symmetry, or with other groups SO(3) x SO(3). Not every critical point with V > 0 has this symmetry: in the SO(6,2) theories we found points without it numerically. They are in [a separate preprint](https://github.com/arhancanli/quantavane-maximal-supergravity-so3-sector), which treats SO(3) x Z2 symmetry for the gauge groups SO(8), SO(6,2) and SO(4,4), partly with computer assistance. The general question is open.
- A bound on the size of the instability. By the example of Dall'Agata and Inverso there is none.
- Anything about quantum corrections, higher derivatives or string theory in general.

## Programs
Details are in `programs/README.txt`. The proof of Theorem 1 is by hand, apart from one algebraic list (the quadratic constraint on the 28 invariant components), which is confirmed with exact integers by `sector.py`.

| Program | What it does |
|---|---|
| `sector.py` | the invariant embedding tensors, their potential and constraints, exact integers |
| `proof.py` | the identities of both proofs, exact rational numbers |
| `points.py` | the four families with all 70 scalar fields, and the masses, floating point |
| `published.py` | the families (I) and (II) in the potential printed in arXiv:1502.01378 |
| `search.py` | a search for further points from random starts |
| `e7.py` | the algebra E7(7); used by the others |

## Status
Not peer reviewed. The proofs have not been formalized in a proof assistant. Artificial intelligence was used for assistance. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
