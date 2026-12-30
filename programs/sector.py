"""Lemma 3 of the paper, with exact integers: the 28 tensors, the action of GL(3), the potential, the quadratic constraint."""
import itertools as it, sys, time
from fractions import Fraction as F
import numpy as np
from e7 import *
t0 = time.time(); ok = True


def say(name, good, text=''):
    global ok; ok &= bool(good); print(('ok      ' if good else 'FAILED  ') + name, text, flush=True)


def in_sl8(m):
    if m[:28, 28:].any() or m[28:, :28].any(): return False
    s = [[int(m[IX[tuple(sorted((a, b)))], IX[tuple(sorted((a, b)))]]) if a != b else 0 for b in range(8)] for a in range(8)]; tot = sum(map(sum, s))
    dg = [F(sum(s[a]), 6) - F(tot, 84) for a in range(8)]
    if any((6 * z).denominator != 1 for z in dg) or sum(dg) != 0: return False
    off = lambda a, c: m[IX[tuple(sorted((c, b)))], IX[tuple(sorted((a, b)))]] * (1 if (c < b) == (a < b) else -1) if (b := [z for z in range(8) if z not in (a, c)][0]) >= 0 else 0
    M = np.array([[int(6 * off(j, i)) if i != j else int(6 * dg[i]) for j in range(8)] for i in range(8)], np.int64); return (L(M) == 6 * m).all()


pairs = list(it.combinations(range(70), 2))[::9]
say('[S,S\'] lies in sl(8) for the four-form generators, all are symplectic', all(in_sl8(br(FOUR[i], FOUR[j])) for i, j in pairs) and all((OM @ s + s.T @ OM == 0).all() for s in FOUR), '%d pairs' % len(pairs))
bad = FOUR[0].copy(); bad[28 + IX[0, 1], IX[2, 3]] += 1
say('CONTROL: a changed four-form generator does not close', not all(in_sl8(br(bad, s)) for s in FOUR))
tomat = lambda M: sum(int(M[k]) * G[k] for k in G if M[k])
say('the eight generators form sl(3) and commute with SO(3)xSO(3) and with t', all((br(G[k], G[l]) == tomat(br(mat3(k), mat3(l)))).all() for k in G for l in G)
    and all(not br(r, g).any() for r in ROT for g in list(G.values()) + [T2]) and all(not br(T2, g).any() for g in G.values()))


def linear(X):
    a = np.einsum('pq,mqn->mpn', OM, X)
    return (a == a.transpose(0, 2, 1)).all() and not (a + a.transpose(1, 2, 0) + a.transpose(2, 0, 1)).any() and not np.einsum('mmn->n', X).any()


f = T28.reshape(28, -1)
say('28 independent tensors, all satisfy the linear constraint and are invariant', np.linalg.matrix_rank((f @ f.T).astype(float)) == 28 and all(linear(z) for z in T28) and not any(delta(r, z).any() for r in ROT for z in T28))
say('CONTROL: a tensor that is not invariant is recognised', delta(ROT[0], Xten(np.diag([1, 0, 0, 0, 0, 0, 0, 0]), np.zeros((8, 8), int))).any())
eq = True; wt = dict(X=-6, a=-2, b=-2, c=2, d=2, Y=6); B = BASIS
for k, g in G.items():
    m = mat3(k)
    for n in 'XY':
        for i, M in enumerate(XB): eq &= (delta(g, B[n][i]) == sum(int(c) * z for c, z in zip(coords(br(m, M)), B[n]))).all()
    for i in range(3):
        for n in 'ac': eq &= (delta(g, B[n][i]) == sum(int(m[j, i]) * B[n][j] for j in range(3))).all()
        for n in 'bd': eq &= (delta(g, B[n][i]) == -sum(int(m[i, j]) * B[n][j] for j in range(3))).all()
for n in wt:
    for z in B[n]: eq &= (delta(T2, z) == wt[n] * z).all()
say('action of GL(3) as in the paper, weights -3,-1,-1,1,1,3 of t', eq)
# ---- potential: V = (X X M M M^-1 + 7 X X M)/672 at the origin, against the closed formula; a = sqrt3 a' and so on, a' integer ----
Gm = f @ f.T + 7 * f @ T28.transpose(0, 1, 3, 2).reshape(28, -1).T


def tens(v): return sum(int(c) * M for c, M in zip(v[:8], XB)), v[8:11], v[11:14], v[14:17], v[17:20], sum(int(c) * M for c, M in zip(v[20:], XB))


def V672(v, mixed=9):
    """672 times the formula of the paper for coordinates (X, a', b', c', d', Y); mixed/12 = coefficient 3/4 of a.b + c.d"""
    X, a, b, c, d, Y = tens(v); n = lambda M: int(((M + M.T) ** 2).sum()); ax = lambda M: np.array([M[1, 2] - M[2, 1], M[2, 0] - M[0, 2], M[0, 1] - M[1, 0]])
    return 42 * (n(X) + n(Y)) - 252 * int(a @ a + b @ b + c @ c + d @ d) + 168 * mixed * int(a @ b + c @ d) + 504 * int(ax(X) @ (d - c) + ax(Y) @ (a - b))


I = np.eye(28, dtype=int); same = lambda w: all(w(I[i]) == Gm[i, i] for i in range(28)) and all(w(I[i] + I[j]) == Gm[i, i] + Gm[j, j] + 2 * Gm[i, j] for i in range(28) for j in range(i))
say('potential = formula (V), as an identity of quadratic forms (406 coefficients)', same(V672))
say('CONTROL: another coefficient of a.b + c.d is rejected', not same(lambda v: V672(v, 8)))
# ---- quadratic constraint: Omega^{MN} Theta_M^alpha Theta_N^beta = 0 for all alpha, beta ----
def entry(a, c): b = [z for z in range(8) if z not in (a, c)][0]; return IX[tuple(sorted((c, b)))], IX[tuple(sorted((a, b)))]


ent = [entry(a, c) for a in range(8) for c in range(8) if a != c] + [(i, i) for i in range(28)] + [(28 + IX[q[0], q[1]], IX[q[2], q[3]]) for q in it.combinations(range(8), 4)]
rk = np.linalg.matrix_rank(np.array([[m[e] for e in ent] for m in [L(E(a, c)) for a in range(8) for c in range(8)] + FOUR], float))
say('the matrix entries that are used separate the generators', rk == 134, 'rank %d = 64 + 70' % rk)
Th = np.array([T28[:, :, p, q] for p, q in ent]).transpose(1, 2, 0); W = np.einsum('mn,jnb->jmb', OM, Th); iu = [(i, j) for i in range(28) for j in range(i, 28)]
R = np.zeros((len(iu), len(ent) ** 2), np.int32)
for n, (i, j) in enumerate(iu): C = Th[i].T @ W[j]; R[n] = (C if i == j else C + Th[j].T @ W[i]).ravel()
R = R[:, abs(R).sum(0) > 0].T; R = np.unique(R, axis=0); R = np.unique(R * np.sign(np.array([r[np.nonzero(r)[0][0]] for r in R]))[:, None] // np.gcd.reduce(R, axis=1)[:, None], axis=0)


def reduce(piv, r):
    while r:
        k = min(r)
        if k not in piv: return r
        z = r[k]
        for a, b in piv[k].items():
            q = r.get(a, 0) - z * b
            if q: r[a] = q
            else: r.pop(a, None)
    return r


def rref(rows):
    piv = {}
    for r in rows:
        r = reduce(piv, {k: F(int(v)) for k, v in enumerate(r) if v})
        if r: k = min(r); z = r[k]; piv[k] = {a: b / z for a, b in r.items()}
    return piv


def equations(v, third=1):
    """(Q1) to (Q5) in the integer coordinates; the factor 1/3 of the paper is cancelled by a = sqrt3 a'"""
    X, a, b, c, d, Y = tens(v); J = np.eye(3, dtype=int); ad = np.outer(a, d) - a @ d * J; x, y = X.ravel(), Y.ravel()
    return [np.concatenate([X @ a, X @ c, Y @ a, Y @ c, X.T @ b, X.T @ d, Y.T @ b, Y.T @ d]), np.concatenate([np.cross(a, c), np.cross(b, d)]), (np.outer(a, d) - np.outer(c, b)).ravel(),
            np.concatenate([(X @ Y - third * ad).ravel(), (Y @ X - third * ad).ravel()]), np.array([x[i] * y[j] - x[j] * y[i] for i in range(9) for j in range(i)])]


def polar(third=1):
    dg = [equations(I[i], third) for i in range(28)]; out = [[] for _ in range(5)]
    for i, j in iu:
        z = dg[i] if i == j else [p - q - r for p, q, r in zip(equations(I[i] + I[j], third), dg[i], dg[j])]
        for k in range(5): out[k].append(z[k])
    return [np.array(p).T for p in out]


pv = rref(R); pol = polar(); inside = lambda rows: all(not reduce(pv, {k: F(int(v)) for k, v in enumerate(r) if v}) for r in rows)
say('number of independent quadratic equations on the 28', len(pv) == 76, len(pv))
say('the equations of the paper lie in their span', all(inside(p) for p in pol)); mine = len(rref(np.concatenate(pol))); four = len(rref(np.concatenate(pol[:4])))
say('and they span all of them (without "X and Y proportional" only 56)', mine == 76 and four == 56, '%d, %d' % (mine, four))
say('CONTROL: with the factor 2/3 instead of 1/3 they do not', not all(inside(p) for p in polar(2)))
print('time %.0f s' % (time.time() - t0)); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT SOME CHECK FAILED'); sys.exit(0 if ok else 1)
