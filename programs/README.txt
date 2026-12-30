Programs for "De Sitter vacua of four-dimensional maximal supergravity with SO(3) x SO(3) symmetry are unstable"
(Arhan Canli, Quantavane), version 1.0
https://github.com/arhancanli/quantavane-four-dimensional-supergravity-de-sitter

Python 3.9 or newer with numpy (python3 -m pip install numpy). Run everything inside this folder.
The last line is RESULT ALL CHECKS PASSED, or RESULT SOME CHECK FAILED and an exit code different from zero.
./run_and_check.sh COMMAND runs a program and fails unless this line is in the output and no check failed.
Each program contains controls: wrong statements that it has to reject. They are marked CONTROL, and "ok" means that they were rejected.

1. python3 sector.py       (about 10 seconds; uses e7.py)
   Lemma 3 of the paper with exact integers: the 28 invariant tensors satisfy the linear constraint, GL(3) acts as stated, the potential
   (1/672)(X X M M M^-1 + 7 X X M) is the formula (1), and the full quadratic constraint is equivalent to the equations of the lemma.

2. python3 proof.py        (a few seconds)
   The identities in the proofs of Theorems 1 and 2, in exact rational arithmetic at random points.

3. python3 points.py       (about 40 seconds; uses e7.py)
   The closed forms of Section 4 in the potential with all 70 scalar fields, in floating point: field equations, quadratic constraint,
   value of V, the constant c, masses (also against the printed formulas of arXiv:1211.3414). It also finds an element of SU(8) that
   maps the SO(4,4) theory with parameter c to the one with (1-c)/(1+c), a fact from arXiv:1405.2437.

4. python3 published.py    (about 30 seconds)
   The potential (3.41), (3.42) of arXiv:1502.01378v3, typed from the paper: the points of the families (I) and (II) are critical points.

5. python3 search.py SEED  (about 1 minute; default seed 1)
   Newton iteration from 24000 random starts for the equations of Section 5. Every solution with V > 0 has to be on the list.

What the programs do not do: they do not prove that the list of cases in the paper is complete. This is proved in the text.
