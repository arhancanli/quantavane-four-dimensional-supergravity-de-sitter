"""The identities of Sections 3 to 5 of the paper in exact rational arithmetic.
Numbers with a factor sqrt 3 are kept as pairs (rational part, coefficient of sqrt 3).  Each identity is tested at many random
rational points, with numerators up to 10^4, that is at more points than its degree needs; a wrong identity would pass with a very small probability."""
import random, sys, time
from fractions import Fraction as F
t0 = time.time(); random.seed(20261224); ok = True


def say(name, good, text=''):
    global ok; ok &= bool(good); print(('ok      ' if good else 'FAILED  ') + name, text)


R = lambda: F(random.randint(-10**4, 10**4), random.randint(1, 99)); Rp = lambda: F(random.randint(1, 10**4), random.randint(1, 99))
def circ(): t = R() / 100; return (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
mul = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
mv = lambda A, v: [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]; tp = lambda A: [list(r) for r in zip(*A)]
dot = lambda a, b: sum(p * q for p, q in zip(a, b)); sc = lambda s, a: [s * p for p in a]; ms = lambda s, A: [[s * p for p in r] for r in A]
add = lambda A, B: [[p + q for p, q in zip(r, s)] for r, s in zip(A, B)]; va = lambda a, b: [p + q for p, q in zip(a, b)]
Z3 = [F(0)] * 3; O3 = [Z3, Z3, Z3]


def V(T, B=None):
    """(rational part, coefficient of sqrt 3) of the potential (V), or of its polar form"""
    X, a, b, c, d, Y = T; X2, a2, b2, c2, d2, Y2 = B or T; S = lambda A, C: sum((A[i][j] + A[j][i]) * (C[i][j] + C[j][i]) for i in range(3) for j in range(3)) / 4
    w = lambda A: [A[1][2] - A[2][1], A[2][0] - A[0][2], A[0][1] - A[1][0]]; m = lambda a, b: [p - q for p, q in zip(a, b)]
    return (S(X, X2) / 4 + S(Y, Y2) / 4 - (dot(a, a2) + dot(b, b2) + dot(c, c2) + dot(d, d2)) / 8 + F(3, 8) * (dot(a, b2) + dot(a2, b) + dot(c, d2) + dot(c2, d)),
            (dot(w(X), m(d2, c2)) + dot(w(X2), m(d, c)) + dot(w(Y), m(a2, b2)) + dot(w(Y2), m(a, b))) / 8)


def inv3(g):
    a, b, c = g; cr = lambda u, v: [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; D = dot(a, cr(b, c)); return tp([sc(1 / D, cr(b, c)), sc(1 / D, cr(c, a)), sc(1 / D, cr(a, b))])


def act(g, T, m=F(1)):
    """group element (g, t) with m = e^t"""
    X, a, b, c, d, Y = T; gi = inv3(g); q = tp(gi)
    return ms(m**-3, mul(mul(g, X), gi)), sc(1 / m, mv(g, a)), sc(1 / m, mv(q, b)), sc(m, mv(g, c)), sc(m, mv(q, d)), ms(m**3, mul(mul(g, Y), gi))


def lie(h, t, T):
    X, a, b, c, d, Y = T; ht = ms(-1, tp(h)); cm = lambda M: add(mul(h, M), ms(-1, mul(M, h)))
    return add(cm(X), ms(-3 * t, X)), va(mv(h, a), sc(-t, a)), va(mv(ht, b), sc(-t, b)), va(mv(h, c), sc(t, c)), va(mv(ht, d), sc(t, d)), add(cm(Y), ms(3 * t, Y))


def dV(h, t, T): r = V(T, lie(h, t, T)); return 2 * r[0], 2 * r[1]
diag = lambda *v: [[F(v[i]) if i == j else F(0) for j in range(3)] for i in range(3)]


def Q(T):
    """largest violation of the quadratic constraint in the form of the paper"""
    X, a, b, c, d, Y = T; o = []
    for M in (X, Y): o += mv(M, a) + mv(M, c) + mv(tp(M), b) + mv(tp(M), d)
    o += [a[i] * c[j] - a[j] * c[i] for i in range(3) for j in range(i)] + [b[i] * d[j] - b[j] * d[i] for i in range(3) for j in range(i)] + [a[i] * d[j] - c[i] * b[j] for i in range(3) for j in range(3)]
    for M in (mul(X, Y), mul(Y, X)): o += [M[i][j] - (a[i] * d[j] - (dot(a, d) if i == j else 0)) / 3 for i in range(3) for j in range(3)]
    x = sum(X, []); y = sum(Y, []); return max([abs(z) for z in o] + [abs(x[i] * y[j] - x[j] * y[i]) for i in range(9) for j in range(i)])


def tens(xi, eta, Z, ca, sa, e, f): return ms(xi, Z), sc(ca, e), sc(ca, f), sc(sa, e), sc(sa, f), ms(eta, Z)
def Zmat(s, z, w, r): return [[s, z, -(s * w[0] + z * w[1]) / r], [-z, -s, (z * w[0] + s * w[1]) / r], Z3[:]]


# ---- symmetries and Lemma 4 ----
S1 = lambda T: (tp(T[0]), T[2], T[1], T[4], T[3], tp(T[5])); S2 = lambda T: (ms(-1, T[5]), T[3], T[4], T[1], T[2], ms(-1, T[0])); S3 = lambda T: (ms(-1, T[0]), T[1], T[2], sc(-1, T[3]), sc(-1, T[4]), T[5])
def case(p=None, w0=False):
    """a solution of the constraints with p != 0; r = sqrt q"""
    s, z, r, (ca, sa) = R(), R(), Rp(), circ(); p = p or R() or F(1); w = Z3[:2] if w0 else [R(), R()]; xi = R() or F(1); eta = ca * sa * p / (3 * (z * z - s * s) * xi)
    return tens(xi, eta, Zmat(s, z, w, r), ca, sa, w + [r], Z3[:2] + [p / r]), (xi, eta, s, z, w, r, p, ca, sa)


n = 0
for _ in range(40):
    T, _p = case(); U = ([[R() for _ in range(3)] for _ in range(3)], [R(), R(), R()], [R(), R(), R()], [R(), R(), R()], [R(), R(), R()], [[R() for _ in range(3)] for _ in range(3)]); n += Q(T) == 0 and all(Q(S(T)) == 0 and V(S(U)) == V(U) for S in (S1, S2, S3))
say('the parametrisation solves the constraints; (S1), (S2) and the parity keep V and the constraints', n == 40)
T, _p = case(); T = (T[0], [T[1][0] + 1] + T[1][1:]) + T[2:]; say('CONTROL: a changed tensor violates the constraints', Q(T) != 0)
up = lambda: [[F(0), R(), R()], [F(0), F(0), R()], Z3[:]]; n = 0
for _ in range(40):
    X, Y = up(), up(); T = (X, [R(), F(0), F(0)], [F(0), F(0), R()], [R(), F(0), F(0)], [F(0), F(0), R()], Y); V2 = (X[0][2]**2 + Y[0][2]**2) / 8; v = V(T); z = Rp(); u = V(act(diag(z, 1, 1 / z), T)); n += u == (z * z * (v[0] - V2) + z**4 * V2, z * z * v[1])
say('Lemma 4: V = z^2 V1 + z^4 V2 with V2 = (X13^2 + Y13^2)/8', n == 40)
# ---- step 1 ----
n = 0
for _ in range(40):          # e = f = 0 along t; then exactly one of the vectors
    X, Y = [[R() for _ in range(3)] for _ in range(3)], [[R() for _ in range(3)] for _ in range(3)]; T = (X, Z3, Z3, Z3, Z3, Y); m = Rp(); n += V(act(diag(1, 1, 1), T, m))[0] == m**-6 * V((X, Z3, Z3, Z3, Z3, O3))[0] + m**6 * V((O3, Z3, Z3, Z3, Z3, Y))[0]
    X = [[F(0), R(), R()], [F(0), R(), R()], [F(0), R(), R()]]; X[2][2] = -X[1][1]; a0, c0 = R(), R(); T = (X, [a0, F(0), F(0)], Z3, [c0, F(0), F(0)], Z3, O3); m = (X[0][1]**2 + X[0][2]**2) / 8; k = -(X[1][2] - X[2][1]) * c0 / 4; nX = 4 * V((X, Z3, Z3, Z3, Z3, O3))[0]
    A = dV(diag(2, -1, -1), F(0), T); B = dV(O3, F(1), T); n += A == (6 * m - (a0**2 + c0**2) / 2, 2 * k) and B == (-F(3, 2) * nX + (a0**2 - c0**2) / 4, -2 * k) and nX >= 4 * m
say('step 1: the derivatives along diag(rho^2,1/rho,1/rho) and t; their sum is at most -|a|^2/4 - 3|c|^2/4', n == 80, '%d/80' % n)
# ---- step 2: the reduced potential and the moves; step 3: dependence on l and q ----
def red(xi, eta, s, z, w, r, p, ca, sa):
    q = r * r; u = dot(w, w); zw = (s * w[0] + z * w[1])**2 + (z * w[0] + s * w[1])**2; C = xi * sa - eta * ca
    return (xi**2 + eta**2) / 4 * (2 * s * s + zw / (2 * q)) - (q + u + p * p / q - 6 * p) / 8, C / (4 * r) * (2 * z * (p - q) - 2 * s * w[0] * w[1] - z * u)


n = 0
for _ in range(40):
    T, (xi, eta, s, z, w, r, p, ca, sa) = case(); n += V(T) == red(xi, eta, s, z, w, r, p, ca, sa) and xi * eta * (z * z - s * s) == p / 3 * ca * sa
    l, m = Rp(), Rp(); g = [[F(1), F(0), (l - 1) * w[0] / r], [F(0), F(1), (l - 1) * w[1] / r], [F(0), F(0), F(1)]]; n += V(act(g, T)) == red(xi, eta, s, z, sc(l, w), r, p, ca, sa)
    n += V(act(diag(1 / m, 1 / m, m * m), T)) == red(xi, eta, s, z, sc(1 / m, w), m * m * r, p, ca, sa)
    u = dot(w, w); Q1 = (xi**2 + eta**2) * ((s * w[0] + z * w[1])**2 + (z * w[0] + s * w[1])**2) / (8 * u); Q2 = (xi * sa - eta * ca) * (2 * s * w[0] * w[1] + z * u) / (4 * u); y = Rp()
    A = red(xi, eta, s, z, sc(l, w), y, p, ca, sa); B = red(xi, eta, s, z, Z3[:2], y, p, ca, sa); n += (A[0] - B[0], A[1] - B[1]) == (l * l * u * (Q1 / y**2 - F(1, 8)), -l * l * u * Q2 / y)
say('step 2 and 3: reduced potential, the moves of w and q, V = V0(q) + l^2 |w0|^2 L(q)', n == 160, '%d/160' % n)
say('CONTROL: q -> n^6 q instead of n^4 q is rejected', V(act(diag(F(1, 2), F(1, 2), 4), T)) != red(xi, eta, s, z, sc(F(1, 2), w), 8 * r, p, ca, sa))
# ---- steps 4 and 5: sinh and cosh; h = sqrt|p|, m = e^tau ----
n = 0
for _ in range(40):
    h, m = Rp(), Rp(); sh, ch = (m - 1 / m) / 2, (m + 1 / m) / 2; q = (h * m)**2; p = h * h; n += -(q + p * p / q - 6 * p) / 8 == p / 2 - p * sh**2 / 2 and (p - q) / (h * m) == -2 * h * sh
    p = -h * h; n += -(q + p * p / q - 6 * p) / 8 == -h * h * (1 + ch**2) / 2 and (p - q) / (h * m) == -2 * h * ch
say('steps 4 and 5: V in terms of sinh tau and cosh tau', n == 80)
n = 0
for _ in range(60):          # step 5 at p = -3, q = 3: e = sqrt3 e3, f = -sqrt3 e3, one factor sqrt3 is moved into the reduced formula
    s, z, (ca, sa), (cg, sg) = R(), R(), circ(), circ(); cd, cs = ca * cg + sa * sg, ca * cg - sa * sg; c2a, s2a, c2g, s2g = ca * ca - sa * sa, 2 * sa * ca, cg * cg - sg * sg, 2 * sg * cg
    T = tens(sg, -cg, Zmat(s, z, Z3[:2], F(1)), ca, sa, [F(0), F(0), F(1)], [F(0), F(0), F(-1)])          # p = -1, q = 1; V(-3, 3) follows by scaling e, f with sqrt3
    P = lambda r, vv: r[0] + 3 * vv[0] + 3 * r[1]                                                         # X-part + 3 (vector part) + sqrt3 * sqrt3 * mixed part
    def split(fun): X = (T[0], Z3, Z3, Z3, Z3, T[5]); W = (O3, T[1], T[2], T[3], T[4], O3); a = fun(X); b = fun(W); c = fun(T); return P(a[:1] + (c[1],), b)
    s1 = [[F(0), F(1), F(0)], [F(1), F(0), F(0)], Z3]; n += split(V) == s * s / 2 - 3 * z * cd - 3 and split(lambda U: dV(s1, F(0), U)) == -2 * s * (z - 3 * cd) and split(lambda U: dV(O3, F(1), U)) == 3 * (s * s * c2g - 2 * z * cs + 2 * c2a)
    x = (3 * cd)**2; n += 2 * 3 * cd * cs == 3 * (c2a + c2g) and (z * ca * cg) * (z * sa * sg) == z * z * s2a * s2g / 4 and s * s / 2 - 3 * cd * 3 * cd - 3 == s * s / 2 - x - 3
say('step 5: potential and the derivatives along sigma_1 and t at p = -3, q = 3', n == 120, '%d/120' % n)
# ---- Section 5: the six equations at q = 1, with S, T and k = sqrt3 cos(al - ga) ----
def eqs(S, T, w, p, c2a, c2g, k, kcs):
    """V, (Ew) twice, (Eq), (E1), (E3), (Et); kcs = sqrt3 cos(al+ga)"""
    N = dot(w, w); Pi = 2 * w[0] * w[1]; a0 = (S * S + T * T - 1 - 2 * k * T) / 4; b0 = S * (T - k) / 2
    return [S * S / 2 - (1 + p * p - 6 * p) / 8 + k * T * (p - 1) / 2 + (a0 * N + b0 * Pi) / 2, a0 * w[0] + b0 * w[1], a0 * w[1] + b0 * w[0],
            -(1 - p * p + (S * S + T * T) * N + 2 * S * T * Pi + 2 * k * T * (p + 1) - k * (S * Pi + T * N)) / 8,
            -(2 * S * T + S * T * N / 2 + (S * S + T * T + 1) * Pi / 4 + k * S * (p - 1)), (w[0]**2 - w[1]**2) * (S * S - T * T - 1) / 4,
            c2g * (3 * S * S + F(3, 4) * ((S * S + T * T) * N + 2 * S * T * Pi)) + c2a * (1 + N + p * p - 6 * p) / 4 + kcs / 2 * (2 * T * (p - 1) - S * Pi - T * N)]


n = 0; J = lambda i, j: [[F(int((a, b) == (i, j))) for b in range(3)] for a in range(3)]
for _ in range(40):
    S, T_, p, w, (ca, sa), (cg, sg) = R(), R(), R(), [R(), R()], circ(), circ(); T = tens(sg, -cg, Zmat(S, T_, w, F(1)), ca, sa, w + [F(1)], Z3[:2] + [p]); c2a, c2g, cd, cs = ca * ca - sa * sa, cg * cg - sg * sg, ca * cg + sa * sg, ca * cg - sa * sg
    # value and derivatives: along w1, w2, q (at fixed w), sigma_1, sigma_3, t
    vq = lambda: [x + F(1, 4) * y for x, y in zip(dV(ms(F(1, 4), diag(-1, -1, 2)), F(0), T), dV(add(ms(w[0], J(0, 2)), ms(w[1], J(1, 2))), F(0), T))]
    D = [V(T), dV(J(0, 2), F(0), T), dV(J(1, 2), F(0), T), vq(), dV(add(J(0, 1), J(1, 0)), F(0), T), dV(add(J(0, 0), ms(-1, J(1, 1))), F(0), T), dV(O3, F(1), T)]
    e0 = eqs(S, T_, w, p, c2a, c2g, F(0), F(0)); e1 = [x - y for x, y in zip(eqs(S, T_, w, p, c2a, c2g, cd, cs), e0)]
    n += [x[0] for x in D] == e0 and [x[1] for x in D] == e1
    k = R(); N = dot(w, w); Pi = 2 * w[0] * w[1]; r = eqs(S, T_, w, p, c2a, c2g, k, F(0)); d2 = w[0]**2 - w[1]**2          # the form printed in Section 5, which uses the equation for w
    n += -8 * r[3] - 4 * (w[0] * r[1] + w[1] * r[2]) == 1 + N - p * p + 2 * k * T_ * (p + 1) + k * (S * Pi + T_ * N)
    n += -r[4] + w[1] * r[1] + w[0] * r[2] == 2 * S * T_ + S * T_ * N + (S * S + T_ * T_) * Pi / 2 + k * S * (p - 1) - k * (T_ * Pi + S * N) / 2 and 2 * r[5] - 2 * (w[0] * r[1] - w[1] * r[2]) == d2 * T_ * (k - T_)
say('Section 5: the potential and its six derivatives at q = 1, and the form in which they are printed', n == 120, '%d/120' % n)
# ---- branches with w != 0 ----
n = 0
for _ in range(80):
    E, p = Rp(), R(); z = E * E; k = (z - 1) / (2 * E); T_ = R(); S = E - T_; n += (p + 1) * (p - 1 - 2 * k * T_) + 4 * S * T_ + 2 * k * S * (p - 1) == -4 * (T_ - (1 - p) * E / 2) * (T_ - (z + p) / (2 * E))
    if z == 1 or p == 0: continue
    for T_, N, v in (((z + p) / (2 * E), (p + 1) * (p - z) / z, p * (z + 1)**2 / (8 * z)), ((1 - p) * E / 2, p * p - 1, p * (z + 1) / 2)):
        S = E - T_; x = 2 * k * T_; Pi = N; a0 = (S * S + T_ * T_ - 1 - 2 * k * T_) / 4; b0 = S * (T_ - k) / 2; f = F(3, 4) / k * (2 * T_ * (p - 1) - S * Pi - T_ * N); cg = 3 * S * S + F(3, 4) * ((S * S + T_ * T_) * N + 2 * S * T_ * Pi) + f; ca = (1 + N + p * p - 6 * p) / 4 + f
        n += a0 + b0 == 0 and 1 + N - p * p + 2 * k * T_ * (p + 1) + k * (S * Pi + T_ * N) == 0 and 2 * S * T_ + S * T_ * N + (S * S + T_ * T_) * Pi / 2 + k * S * (p - 1) - k * (T_ * Pi + S * N) / 2 == 0 and S * S / 2 - (1 + p * p - 6 * p) / 8 + k * T_ * (p - 1) / 2 == v
        if T_ == (z + p) / (2 * E): n += 4 * z / p * cg == 3 * (p * (1 + z) + 3 * z - z * z) and 4 * z / p * ca == p * (1 + z) + 1 + 5 * z and S * S - T_ * T_ == -p
        else: n += 2 * (z - 1) / p * cg == 3 * z * ((p + 1) * (z - 1) - 2 * (p - 1)) and 2 * (z - 1) / p * ca == (p - 3) * (z - 1) - 6 * z * (p - 1) and S * S - T_ * T_ == p * z
    P = R(); num, den = P + 1 + 5 * z, P + 3 * z - z * z          # elimination in the first branch, P = p(1+z)
    if den != 0 and num + den != 0: n += ((num - 3 * den) * 4 * z - (z - 1)**2 * (num + den)) == -2 * (z + 1)**2 * (P - (z * z - 1) / 2)
    num, den = -((p - 3) * (z - 1) - 6 * z * (p - 1)), (p + 1) * (z - 1) - 2 * (p - 1); n += 2 * (9 * z * z - 1) * den - (z * z - 8 * z - 1) * (num + den) == 4 * (1 - z * z) * (p * (1 - 3 * z) - (1 + 5 * z))
say('Section 5: w parallel to (1,1): both roots for T, N, V, (Et) and the eliminations', n == 7 * 80, '%d/560' % n)
n = 0
for _ in range(60):
    p, T_, S, r = R(), R(), Rp(), R(); N = p * p - 1; k = T_; SP = -T_ * (p + 1)**2; SS = 1 + T_ * T_          # S Pi = SP, S^2 = SS
    n += SP == -2 * T_ * (p + 1) - T_ * N and 1 + N - p * p + 2 * k * T_ * (p + 1) + k * (SP + T_ * N) == 0 and SS / 2 - (1 + p * p - 6 * p) / 8 + T_ * T_ * (p - 1) / 2 == (3 + 6 * p - p * p + 4 * p * T_ * T_) / 8
    f = F(3, 2) * (2 * p) ; n += 3 * SS + F(3, 4) * ((SS + T_ * T_) * N + 2 * T_ * SP) + f == F(3, 4) * (p + 1) * (p + 3) - 3 * p * T_ * T_ and (1 + N + p * p - 6 * p) / 4 + f == p * (p + 3) / 2
    if p != 0 and r not in (1, -1): TT = (p + 3) * (p * r - 3) / (2 * p * (r - 1)); n += (r - 1) * (r * ((p + 1) * (p + 3) - 4 * p * TT) - 2 * (p + 3)) == (p + 3) * (r + 1) * ((1 - p) * r + 2)
    else: n += 1
say('Section 5: a0 = b0 = 0: N, Pi, V, (Et) and the elimination', n == 180, '%d/180' % n)
# ---- closed forms: the angles, the constant c, the values of V ----
n = 0
for _ in range(60):
    p = 1 + 2 * F(random.randint(1, 9999), 10000); D = 4 * p - p * p - 1; tt = D / 6; A1 = 1 + (1 + p * p - 6 * p) / (12 * tt); B1 = p / (3 * tt); x = 2 * (p - 1) / (p + 1); y = -A1 * x; ta, tg = (1 - x) / (1 + x), (1 - y) / (1 + y)
    n += y * y + B1 * B1 * (1 - x * x) == 1 and F(3, 2) * (1 + x * y - B1 * (1 - x * x)) == (p - 1)**2 / (4 * tt) and ta == (3 - p) / (3 * p - 1) and tg == p * p * ta and ta**3 * tg == (p * (3 - p)**2 / (3 * p - 1)**2)**2
    x = 1 + 1 / Rp(); u = x * x + 6 * x + 1; z = (x - 1)**2 / u; m = 6 * x - x * x - 1
    if m == 0: continue
    p = (1 + 5 * z) / (1 - 3 * z); ca = (x**4 + 6 * x**3 - 6 * x * x + 6 * x + 1) / (u * (x * x - 1)); cg = -(17 * z * z + 8 * z - 1) / (3 * z * (1 + 8 * z - z * z)) * ca; cc = (3 * x * x - 6 * x - 1) / (x * (x * x + 6 * x - 3))
    n += p == (3 * x * x - 2 * x + 3) / m and ca**2 == (1 + 8 * z - z * z)**2 / (32 * z * (z + 1)) and (1 - ca) / (1 + ca) == cc / x and (1 - cg) / (1 + cg) == cc * x**3 and cg**2 + (1 - ca * ca) / (9 * z * z) == 1
    g = 1 + F(random.randint(600, 1540), 10000); p = (3 - g * g) / (g * g - 1); ca = (1 - 1 / p) * g; cg = -2 * g / 3; tt = g * g / (3 - g * g); n += tt == (p + 3) / (2 * p) and cg == -2 * p / (3 * (p - 1)) * ca and cg**2 + p * p / 9 * (1 - ca * ca) == 1
    n += (1 - ca) / (1 + ca) == ((g - 1) / (g + 1))**2 * (3 + 2 * g) / (3 - 2 * g) and (3 + 6 * p - p * p + 4 * p * tt) / 8 == (9 - p) * (1 + p) / 8 == (5 * g * g - 6) / (2 * (g * g - 1)**2)
say('Section 4: closed forms of the three families', n == 240, '%d/240' % n)
# ---- conversely: the list satisfies all equations (products such as S^2, ST, kT are rational, so this is exact) ----
def left(p, SS, TT, ST, kS, kT, kk, N, Pi, x, y, uv):
    """(Ew), (10), (11), (13) times k, (14), the relation for k^2, with x = cos 2al, y = cos 2ga, uv = sin 2al sin 2ga; (14) is tested as sin 2ga / sin 2al"""
    br3 = 2 * kT * (p - 1) - kS * Pi - kT * N; a0 = (SS + TT - 1 - 2 * kT) / 4; b0 = (ST - kS) / 2
    return [a0 * N + b0 * Pi, a0 * Pi + b0 * N, 1 + N - p * p + 2 * kT * (p + 1) + kS * Pi + kT * N, 2 * ST + ST * N + (SS + TT) * Pi / 2 + kS * (p - 1) - (kT * Pi + kS * N) / 2,
            kk * (y * (3 * SS + F(3, 4) * ((SS + TT) * N + 2 * ST * Pi)) + x * (1 + N + p * p - 6 * p) / 4) + F(3, 4) * (x + y) * br3, uv * (SS - TT) - p / 3 * (1 - x * x), kk - F(3, 2) * (1 + x * y + uv)]


n = m = 0
for _ in range(60):
    p = 1 + 2 * F(random.randint(1, 9999), 10000); x = 2 * (p - 1) / (p + 1); D = 4 * p - p * p - 1; TT = D / 6; y = (p - 1)**3 / (D * (p + 1)); uv = -2 * p / D * (1 - x * x); kT = (p - 1) / 2; l = left(p, F(0), TT, F(0), F(0), kT, kT * kT / TT, F(0), F(0), x, y, uv); n += not any(l)
    x1 = 2 + F(random.randint(155, 3800), 1000); z = (x1 - 1)**2 / (x1**2 + 6 * x1 + 1); p = (1 + 5 * z) / (1 - 3 * z); x = (x1**4 + 6 * x1**3 - 6 * x1**2 + 6 * x1 + 1) / ((x1**2 + 6 * x1 + 1) * (x1**2 - 1)); y = -(17 * z * z + 8 * z - 1) / (3 * z * (1 + 8 * z - z * z)) * x; N = p * p - 1
    arg = (p, z * (p + 1)**2 / 4, z * (p - 1)**2 / 4, z * N / 4, (1 - z) * (p + 1) / 4, (1 - z) * (p - 1) / 4, (1 - z)**2 / (4 * z), N, -N, x, y, (1 - x * x) / (3 * z)); n += not any(left(*arg)); m += any(left(*(arg[:8] + (N,) + arg[9:])))
    # (II): S Pi = -T(p+1)^2 and k = T; (11) is multiplied by S/T
    p = 5 + 4 * F(random.randint(0, 9999), 10000); TT = (p + 3) / (2 * p); SS = 1 + TT; N = p * p - 1; h = -(p + 1)**2; gg = (p + 3) / (p + 1); xx = (1 - 1 / p)**2 * gg; r = -2 * p / (3 * (p - 1))
    n += SS + TT - 1 - 2 * TT == 0 and 1 + N - p * p + 2 * TT * (p + 1) + TT * (h + N) == 0 and 2 * SS + SS * N + (SS + TT) * h / 2 + SS * (p - 1) - (TT * h + SS * N) / 2 == 0 and r * (3 * SS + F(3, 4) * ((SS + TT) * N + 2 * TT * h)) + (1 + N + p * p - 6 * p) / 4 + F(3, 4) * (1 + r) * (2 * (p - 1) - h - N) == 0 and TT == F(3, 2) * (1 + r * xx + p / 3 * (1 - xx)) and h * h * TT <= N * N * SS and 0 <= xx <= 1
one = F(1, 3); cs, sn = F(3, 5), F(4, 5); n += not any(left(F(1), one, F(0), F(0), F(1), F(0), F(3), F(0), F(0), cs, cs, sn * sn)); say('Section 5: the families (O), (F), (I), (II) satisfy all equations', n == 181, '%d/181' % n); say('CONTROL: with the wrong sign of w1 w2 the family (I) does not', m == 60)
print('time %.1f s' % (time.time() - t0)); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT SOME CHECK FAILED'); sys.exit(0 if ok else 1)
