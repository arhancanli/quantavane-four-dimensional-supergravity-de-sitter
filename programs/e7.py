"""E7(7) in the real SL(8) basis of its 56 (28 components x^{ab}, 28 components y_{ab}), with exact integers, and the 28
SO(3)xSO(3) invariant embedding tensors.  Indices 0,1,2 | 3,4,5 | 6 | 7 of the 8-vector: SO(3)xSO(3) rotates the first two triples.
An embedding tensor is an array X[m][p][n] = X_{mn}^p: the matrix X[m] acts on vectors of the 56."""
import itertools as it
import numpy as np

PAIRS = list(it.combinations(range(8), 2)); IX = {p: i for i, p in enumerate(PAIRS)}
br = lambda a, b: a @ b - b @ a


def E(i, j, n=8):
    m = np.zeros((n, n), np.int64); m[i, j] = 1; return m


def L(M):
    """the element M of gl(8) in the 56"""
    m = np.zeros((56, 56), np.int64)
    for (a, b), n in IX.items():
        for c in range(8):
            if c != b and M[c, a]: m[IX[tuple(sorted((c, b)))], n] += M[c, a] * (1 if c < b else -1)
            if c != a and M[c, b]: m[IX[tuple(sorted((a, c)))], n] += M[c, b] * (1 if a < c else -1)
    m[28:, 28:] = -m[:28, :28].T
    return m


def parity(p):
    return round(np.linalg.det(np.eye(8)[list(p)]))


def Sig(q):
    """the four-form generator with indices q: y_{ab} += S_{abcd} x^{cd}, x^{ab} += (*S)^{abcd} y_{cd}"""
    q = tuple(q); r = tuple(i for i in range(8) if i not in q); m = np.zeros((56, 56), np.int64)
    for A in (q, r):
        for n, (i, j) in enumerate(it.combinations(A, 2)):
            k, l = [z for z in A if z not in (i, j)]
            if A == q: m[28 + IX[i, j], IX[k, l]] += [1, -1, 1, 1, -1, 1][n]
            else: m[IX[i, j], 28 + IX[k, l]] += parity(q + (i, j, k, l))
    return m


OM = np.zeros((56, 56), np.int64); OM[:28, 28:] = np.eye(28); OM[28:, :28] = -np.eye(28)
FOUR = [Sig(q) for q in it.combinations(range(8), 4)]


def Xten(th, xi):
    """embedding tensor of SL(8) type with symmetric 8x8 matrices theta, xi"""
    X = np.zeros((56, 56, 56), np.result_type(th, xi, np.int64))
    for (a, b), n in IX.items():
        M = np.zeros((8, 8), X.dtype); M[a, :] += th[b]; M[b, :] -= th[a]; X[n] = Lf(M)
        M = np.zeros((8, 8), X.dtype); M[:, b] += xi[a]; M[:, a] -= xi[b]; X[28 + n] = Lf(M)
    return X


_LB = np.array([[L(E(i, j)) for j in range(8)] for i in range(8)])


def Lf(M): return np.tensordot(M, _LB, 2)


def delta(T, X):
    """action of the matrix T of the 56 on an embedding tensor"""
    return np.einsum('pq,mqn->mpn', T, X) - np.einsum('mpq,qn->mpn', X, T) - np.einsum('nm,npq->mpq', T, X)


# ---- the centraliser GL(3) = SL(3) x R_t of SO(3)xSO(3) ----
def h3(i, j): return E(i, j, 3)


G = {(0, 1): L(E(7, 6)), (1, 0): L(E(6, 7)), (0, 2): Sig((3, 4, 5, 6)), (2, 1): Sig((0, 1, 2, 6))}
G[1, 2] = br(G[1, 0], G[0, 2]); G[2, 0] = br(G[2, 1], G[1, 0])
if not (br(br(G[0, 2], G[2, 0]), G[0, 2]) == 2 * G[0, 2]).all(): G[2, 0] = -G[2, 0]; G[2, 1] = -G[2, 1]
G[0, 0] = br(G[0, 2], G[2, 0]); G[1, 1] = br(G[1, 2], G[2, 1])          # stand for E11 - E33 and E22 - E33
def mat3(k): return h3(*k) if k[0] != k[1] else h3(*k) - h3(2, 2)


T2 = L(np.diag([1, 1, 1, 1, 1, 1, -3, -3]))                               # twice the generator of R_t
ROT = [L(E(i, j) - E(j, i)) for i, j in ((0, 1), (1, 2), (3, 4), (4, 5))]  # generators of SO(3)xSO(3)

# ---- basis of the 28 invariant tensors, coordinates (X, a/r3, b/r3, c/r3, d/r3, Y), r3 = sqrt 3 ----
XB = [np.diag([1, -1, 0]), np.diag([0, 1, -1]), h3(0, 1), h3(1, 0), h3(0, 2), h3(2, 0), h3(1, 2), h3(2, 1)]
def coords(M): return [M[0, 0], -M[2, 2], M[0, 1], M[1, 0], M[0, 2], M[2, 0], M[1, 2], M[2, 1]]


def _basis():
    O = np.zeros((8, 8), np.int64); one = np.diag([1, 1, 1, 0, 0, 0, 0, 0]); two = np.diag([0, 0, 0, 1, 1, 1, 0, 0]); B = {}
    for n, v in (('a', -Xten(one, O)), ('c', Xten(O, two))): B[n] = [delta(G[0, 2], v), delta(G[1, 2], v), v]
    for n, v in (('b', Xten(two, O)), ('d', -Xten(O, one))): B[n] = [-delta(G[2, 0], v), -delta(G[2, 1], v), v]
    for n, v in (('X', Xten(O, E(7, 7))), ('Y', Xten(E(6, 6), O))):       # v is the image of the matrix E12
        e13 = -delta(G[1, 2], v); e32 = delta(G[2, 0], v); h12 = -delta(G[1, 0], v); e21 = delta(G[1, 0], h12); assert not (e21 % 2).any(); e21 //= 2
        B[n] = [h12, delta(G[1, 2], e32), v, e21, e13, delta(G[2, 1], e21), delta(G[1, 0], e13), e32]
    return B


BASIS = _basis(); T28 = np.array(BASIS['X'] + BASIS['a'] + BASIS['b'] + BASIS['c'] + BASIS['d'] + BASIS['Y'])
R3 = np.sqrt(3)


def Theta(X, a, b, c, d, Y):
    """the invariant embedding tensor with the components of the paper (floating point)"""
    return np.tensordot(np.concatenate([coords(X), a / R3, b / R3, c / R3, d / R3, coords(Y)]).astype(float), T28, 1)
