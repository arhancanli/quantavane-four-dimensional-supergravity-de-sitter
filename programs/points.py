"""Theorem 2 of the paper: the critical points in closed form, tested in floating point with all 70 scalar fields and with the
quadratic constraint (for a part of its indices), the table of masses, and the equivalence of the SO(4,4) theories with parameters c and (1-c)/(1+c)."""
import itertools as it, sys, time
import numpy as np
from e7 import *
t0 = time.time(); ok = True


def say(name, good, text=''):
    global ok; ok &= bool(good); print(('ok      ' if good else 'FAILED  ') + name, text, flush=True)


# ---- potential, gradient and masses at the origin ----
gens = [L(E(i, j) + E(j, i)) for i, j in PAIRS] + [L(np.diag([1] * k + [-k] + [0] * (7 - k))) for k in range(1, 8)] + [m + m.T for m in (Sig(q) for q in it.combinations(range(8), 4) if 0 in q)]
gens = np.array([g / np.sqrt((g * g).sum()) for g in gens], float); assert np.allclose(np.einsum('aij,bij->ab', gens, gens), np.eye(70)) and np.allclose(gens, gens.transpose(0, 2, 1))
six = [G[0, 1] + G[1, 0], G[0, 2] + G[2, 0], G[1, 2] + G[2, 1], G[0, 0] - G[1, 1], G[0, 0] + G[1, 1], T2]; SIX = np.array([[(g * h).sum() / np.sqrt((h * h).sum()) for g in gens] for h in six])
K = lambda X: (X + 7 * np.swapaxes(X, -1, -2)) / 672


def dl(X):
    a = np.einsum('apq,mqn->ampn', gens, X, optimize=True); a -= np.einsum('mpq,aqn->ampn', X, gens, optimize=True); a -= np.einsum('anm,npq->ampq', gens, X, optimize=True); return a


def data(X):
    """V, gradient (70), matrix of second derivatives (70 x 70)"""
    W = dl(X).reshape(70, -1); KX = K(X); g = 2 * W @ KX.ravel(); H = 2 * W @ K(W.reshape(70, 56, 56, 56)).reshape(70, -1).T + 2 * dl(KX).reshape(70, -1) @ W.T; return (X * KX).sum(), g, (H + H.T) / 2


def violation(X): return max(abs(X[m] @ X[n] - X[n] @ X[m] + s * np.tensordot(X[m][:, n], X, 1)).max() for m in range(0, 56, 5) for n in range(0, 56, 3) for s in (-1,))


so8 = Xten(np.eye(8), np.zeros((8, 8))); V8, g8, H8 = data(so8); NORM = (-2 / 3) * 6 / np.linalg.eigvalsh(H8)[0]          # m^2/|V| = -2/3 at the SO(8) point
say('SO(8): V = -6, critical, 70 equal masses', abs(V8 + 6) < 1e-9 and abs(g8).max() < 1e-9 and np.ptp(np.linalg.eigvalsh(H8)) < 1e-8)


def point(p, S, T, w, al, ga):
    Z = np.array([[S, T, -(S * w[0] + T * w[1])], [-T, -S, T * w[0] + S * w[1]], [0, 0, 0]]); e = np.array([w[0], w[1], 1.]); f = np.array([0, 0, p])
    return Theta(np.sin(ga) * Z, np.cos(al) * e, np.cos(al) * f, np.sin(al) * e, np.sin(al) * f, -np.cos(ga) * Z)


# ---- the closed forms of the paper: (tensor data, c, V) ----
def famO(c): al = np.arctan(c); return (1., 1 / R3, 0., (0., 0.), al, al), c, 2 / 3
def famF(p):
    al = np.arctan(np.sqrt((3 - p) / (3 * p - 1))); ga = -np.arctan(p * np.sqrt((3 - p) / (3 * p - 1))); return (p, 0., np.sqrt((4 * p - p * p - 1) / 6), (0., 0.), al, ga), np.sqrt(np.sqrt(p) * (3 - p) / (3 * p - 1)), (p + 1)**2 / 8
def famI(x):
    z = (x - 1)**2 / (x * x + 6 * x + 1); p = (3 * x * x - 2 * x + 3) / (6 * x - x * x - 1); c = np.sqrt(max(0, 3 * x * x - 6 * x - 1) / (x * (x * x + 6 * x - 3))); r = np.sqrt((p * p - 1) / 2)
    return (p, np.sqrt(z) * (p + 1) / 2, np.sqrt(z) * (p - 1) / 2, (r, -r), np.arctan(c / np.sqrt(x)), np.arctan(c * x**1.5)), c, p * (z + 1) / 2
def famII(g):
    d = g * g - 1; p = (3 - g * g) / d; N = 4 * (2 - g * g) / d**2; Pi = -4 * g / R3 / d**2; a, b = np.sqrt(max(0, N + Pi)), np.sqrt(N - Pi); u = np.sqrt((3 + 2 * g) / (3 - 2 * g)); h = (g - 1) / (g + 1)
    return (p, R3 / np.sqrt(3 - g * g), g / np.sqrt(3 - g * g), ((a + b) / 2, (a - b) / 2), np.arctan(h * u), np.arctan(u)), h**.75 * u, (5 * g * g - 6) / (2 * d * d)
def origin(q):
    """V at the point with the largest symmetry in the same SO(4,4) theory"""
    p, S, T, w, al, ga = q; return 2 * abs((np.cos(al)**2 * p / 3)**3 * np.cos(ga)**2 * (T * T - S * S))**.25 * (1 + abs(np.tan(al)**3 * np.tan(ga))**.5)


def solve(f, lo, hi, c):
    s = np.sign(f(lo)[1] - c)
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.sign(f(mid)[1] - c) == s: lo = mid
        else: hi = mid
    return (lo + hi) / 2


x0, x1, g0, g1 = 1 + 2 / R3, 3 + 2 * np.sqrt(2), np.sqrt(6 / 5), 2 / R3
def printed(c):
    """V and the four masses (3.11) to (3.13) of arXiv:1211.3414, in units of V"""
    x = max(z.real for z in np.roots([c * c, 3 * (2 * c * c - 1), -3 * (c * c - 2), 1]) if abs(z.imag) < 1e-9 and 1 < z.real < x1) if c else x0; D = x * x - 6 * x + 1; r = np.sqrt(3 - 24 * x + 58 * x**2 - 24 * x**3 + 3 * x**4); s = np.sqrt(33 - 300 * x + 934 * x**2 - 300 * x**3 + 33 * x**4)
    return 3 * (x - 1) * (x + 1)**3 / (x**1.5 * (x * x + 6 * x - 3)) / (2 * (1 + c * c)), [-4 * (x * x - 4 * x + 1) / D, -2 / 3 * (3 - 10 * x + 3 * x * x - 2 * r) / D, -(3 - 2 * x + 3 * x * x - s) / D / 3]


rows = [('O', famO, c, 'c = %.3f' % c) for c in (0., .2, .7)] + [('F', famF, p, 'p = %.1f' % p) for p in (3., 2.2, 1.5, 1.)]
rows += [('I', famI, solve(famI, x0, x1, c), 'c = %.4f' % c) for c in (1e-9, .2, np.tan(.3341), .41)] + [('II', famII, g1, 'c = c1'), ('II', famII, np.sqrt(9 / 7), 'p = 6')]
rows += [('II', famII, solve(famII, g0, g1, np.tan(o)), 'omega = %.4f' % o) for o in (.35, .3341, .262)] + [('II', famII, g0, 'c = c0'), ('II', famII, np.sqrt(1.15), 'V < 0')]
worst = 0; print('family           c        p        V        V/V_origin  the six masses in units of |V| (of the scale q = 1 if V = 0)')
allneg = True; keep = {}
for nm, f, x, txt in rows:
    q, c, v = f(x); X = point(*q); V, g, H = data(X); H = H * NORM; ref = abs(V) if abs(V) > 1e-9 else 1.; m70 = np.linalg.eigvalsh(H) / ref; m6 = np.linalg.eigvalsh(np.linalg.qr(SIX.T)[0].T @ H @ np.linalg.qr(SIX.T)[0]) / ref
    cc = abs(np.tan(q[4])**3 * np.tan(q[5]))**.25; worst = max(worst, abs(V - v) / (1 + abs(v)), abs(g).max(), violation(X), abs(cc - c)); allneg &= m6[0] < -1e-3 and abs(m6[0] - m70[0]) < 1e-6
    keep[nm, txt] = (V / origin(q), m6, m70, V, q[0]); print('%-3s %-14s %.5f %8.4f %8.5f  %s  %s  zero modes of 70: %d' % (nm, txt, c, q[0], V, '%8.5f' % (V / origin(q)) if nm != 'F' else '   -    ', np.round(m6, 4), (abs(m70) < 1e-6).sum()), flush=True)
say('all 70 field equations, the quadratic constraint, V and c as in the paper', worst < 1e-8, 'largest deviation %.1e' % worst); say('the lowest of the 70 masses is negative and lies in the six invariant scalars', allneg)
X = point(*famII(1.12)[0]); X2 = X + .01 * T28[8]; say('CONTROL: a changed tensor violates the constraint and is not critical', violation(X2) > 1e-4 and abs(data(X2)[1]).max() > 1e-4)
dev = 0
for c, txt in ((0., 'c = 0.0000'), (.2, 'c = 0.2000'), (np.tan(.3341), 'c = %.4f' % np.tan(.3341)), (.41, 'c = 0.4100')):
    v, ms = printed(c); r = keep['I', txt]; dev = max([dev, abs(v - r[0])] + [min(abs(r[1] - m)) for m in ms])
say('family (I): V and three masses as printed in arXiv:1211.3414, (3.9) and (3.11) to (3.13)', dev < 1e-5, '%.1e' % dev)
q1, q2 = famI(2 + R3), famII(g1); say('(I) and (II) meet at p = 5, c^2 = (38 - 21 sqrt 3)/11', abs(q1[0][0] - 5) + abs(q2[0][0] - 5) + abs(q1[1] - q2[1]) + abs(q1[1]**2 - (38 - 21 * R3) / 11) < 1e-12, 'c1 = %.7f, c0 = %.7f' % (q2[1], famII(g0)[1]))
dev = 0
for (nm, t), (v, m6, m70, V, p) in keep.items():          # in units of p + 1: 0, 1, -(p-3)/6 and the roots of a cubic
    if nm == 'II': mu = m6 * (abs(V) if abs(V) > 1e-9 else 1) / (p + 1); dev = max(dev, abs(mu - np.sort(np.r_[0, 1, -(p - 3) / 6, np.roots([24, -2 * (13 * p - 45), 5 * p * p - 42 * p + 69, 5 * (p - 5) * (p + 3)]).real])).max())
say('family (II): the six masses in units of V are 8 mu/(9-p) with mu = 0, 1, -(p-3)/6 and the roots of the cubic in the paper', dev < 1e-6, '%.1e' % dev)
# ---- SO(4,4): c and (1-c)/(1+c) are the same theory (arXiv:1405.2437, (5.3)) ----
A, B = (0, 1, 2, 6), (3, 4, 5, 7); quads = [A] + [(A[0], A[i], B[0], B[i]) for i in (1, 2, 3)] + [(A[0], A[i]) + tuple(B[j] for j in (1, 2, 3) if j != i) for i in (1, 2, 3)]; Ks = []
for q in quads: m = Sig(tuple(sorted(q))); m = (m - m.T).astype(float); Ks.append(m * 2 / abs(np.linalg.eigvals(m)).max())
assert max(abs(br(a, b)).max() for a in Ks for b in Ks) == 0


def rotate(X, eps, angle):
    w, u = np.linalg.eigh(1j * sum(e * k for e, k in zip(eps, Ks))); U = ((u * np.exp(-1j * angle * w)) @ u.conj().T).real; Ui = U.T
    return np.einsum('nm,npq->mpq', Ui, np.einsum('pr,mrs,sq->mpq', U, X, Ui, optimize=True), optimize=True)


PA = np.diag([1., 1, 1, 0, 0, 0, 1, 0]); PB = np.eye(8) - PA; O = np.zeros((8, 8)); FR = np.array([Xten(PA, O), Xten(PB, O), Xten(O, PA), Xten(O, PB)]).reshape(4, -1)


def partners(c, angle):
    X = Xten(PA - PB, c * (PA - PB)); out = set()
    for eps in it.product((1, -1), repeat=7):
        Y = rotate(X, eps, angle).ravel(); z = np.linalg.solve(FR @ FR.T, FR @ Y)
        if np.linalg.norm(Y - z @ FR) < 1e-9 * np.linalg.norm(Y) and abs(z[0] + z[1]) < 1e-9 and abs(z[0]) > 1e-9: out.add(round(abs(z[2] / z[0]), 9))
    return out


r = [partners(c, np.pi / 8) for c in (.1, .3)]; good = all(any(abs(z - v) < 1e-8 for z in s) for s, c in zip(r, (.1, .3)) for v in ((1 - c) / (1 + c),))
say('an element of SU(8) maps the SO(4,4) theory with c to the one with (1-c)/(1+c)', good, str([sorted(float(z) for z in q) for q in r])); say('CONTROL: the angle pi/9 instead of pi/8 gives no theory of this type', not partners(.3, np.pi / 9))
print('time %.0f s' % (time.time() - t0)); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT SOME CHECK FAILED'); sys.exit(0 if ok else 1)
