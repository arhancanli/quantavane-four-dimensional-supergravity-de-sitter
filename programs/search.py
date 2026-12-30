"""Numerical test that the list of Theorem 2 is complete.  Newton iteration from random starts for the seven equations of Section 5 in the unknowns
(S, T, w1, w2, p, alpha, gamma) at q = 1; every solution with V > 0 has to lie in one of the families (O), (F), (I), (II).
The proof that the list is complete is in the paper; this program is only a test.  Argument: seed (default 1)."""
import sys, time
import numpy as np
t0 = time.time(); rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1); ok = True; R3 = np.sqrt(3)


def say(name, good, text=''):
    global ok; ok &= bool(good); print(('ok      ' if good else 'FAILED  ') + name, text, flush=True)


def eqs(v):
    S, T, a, b, p, al, ga = v; N = a * a + b * b; P = 2 * a * b; k = R3 * np.cos(al - ga); a0 = (S * S + T * T - 1 - 2 * k * T) / 4; b0 = S * (T - k) / 2; c2a, c2g = np.cos(2 * al), np.cos(2 * ga)
    return np.array([a0 * a + b0 * b, a0 * b + b0 * a, 1 - p * p + (S * S + T * T) * N + 2 * S * T * P + 2 * k * T * (p + 1) - k * (S * P + T * N), 2 * S * T + S * T * N / 2 + (S * S + T * T + 1) * P / 4 + k * S * (p - 1), (a * a - b * b) * (S * S - T * T - 1),
                     c2g * (3 * S * S + .75 * ((S * S + T * T) * N + 2 * S * T * P)) + c2a * (1 + N + p * p - 6 * p) / 4 + R3 / 2 * np.cos(al + ga) * (2 * T * (p - 1) - S * P - T * N), np.sin(2 * ga) * (S * S - T * T) - p / 3 * np.sin(2 * al)])


def pot(v): S, T, a, b, p, al, ga = v; N = a * a + b * b; P = 2 * a * b; k = R3 * np.cos(al - ga); return S * S / 2 - (1 + p * p - 6 * p) / 8 + k * T * (p - 1) / 2 + (S * S + T * T - 1 - 2 * k * T) * N / 8 + S * (T - k) * P / 4


n = 24000; v = np.concatenate([rng.normal(size=(4, n)) * rng.choice([.7, 2.5], n), rng.exponential(4, (1, n)) * rng.choice([1, 1, 1, -1], n), rng.uniform(0, np.pi, (2, n))])
for it in range(60):
    r = eqs(v); J = np.empty((n, 7, 7))
    for i in range(7): u = v.astype(complex); u[i] += 1e-30j; J[:, :, i] = (eqs(u).imag / 1e-30).T
    d = -np.einsum('nij,jn->in', np.linalg.pinv(J, rcond=1e-8), r); m = np.linalg.norm(d, axis=0); v = v + d * np.minimum(1, 1.5 / np.maximum(m, 1e-300)); v[:, ~np.isfinite(v).all(0) | (abs(v[:5]).max(0) > 300)] = 0
good = (np.linalg.norm(eqs(v), axis=0) < 1e-10 * (1 + (v * v).sum(0))); V = pot(v); ds = good & (V > 1e-6); S, T, a, b, p, al, ga = v[:, ds]; N = a * a + b * b; tol = 1e-5 * (1 + p * p)
O = (N < 1e-8) & (abs(p - 1) + abs(T) + abs(S * S - 1 / 3) < tol); Fm = (N < 1e-8) & (abs(S) < 1e-4) & (abs(T * T - (4 * p - p * p - 1) / 6) < tol) & (p > 1 / 3 - 1e-6) & (p < 3 + 1e-6); w = (N > 1e-8) & (abs(N - p * p + 1) < tol)
z = (p - 1) / (3 * p + 5); I = w & (abs(S * S - z * (p + 1)**2 / 4) + abs(T * T - z * (p - 1)**2 / 4) < tol) & (z > 7 - 4 * R3 - 1e-6) & (z < 1 / 3); II = w & (abs(T * T - (p + 3) / (2 * p)) + abs(S * S - 1 - T * T) < tol) & (p > 5 - 1e-4) & (p < 9)
c = abs(np.tan(al)**3 * np.tan(ga))**.25; al_ok = lambda sel, x: abs(np.cos(2 * al[sel])**2 - x[sel]).max() < 1e-4 if sel.any() else False
say('starts %d, solutions %d, with V > 0: %d' % (n, good.sum(), ds.sum()), ds.sum() > 1000, '(O) %d, (F) %d, (I) %d, (II) %d' % (O.sum(), Fm.sum(), I.sum(), II.sum())); say('every family is found', min(O.sum(), Fm.sum(), I.sum(), II.sum()) > 20)
other = ~(O | Fm | I | II); say('solutions with V > 0 that are not on the list: %d' % other.sum(), not other.any(), str(np.round(v[:, ds][:, other][:, :2].T, 4)) if other.any() else '')
with np.errstate(all='ignore'): say('the angle alpha is the one of the paper in (F), (I), (II)', al_ok(Fm, 4 * (p - 1)**2 / (p + 1)**2) and al_ok(I & ~II, (1 + 8 * z - z * z)**2 / (32 * z * (z + 1))) and al_ok(II & ~I, (p + 3) * (p - 1)**2 / (p * p * (p + 1))))
q = (abs(p - 3) < .5) & w; say('CONTROL: the solutions with V > 0 contain none of the excluded values 3 < p < 5 of (II)', not (w & (abs(T * T - (p + 3) / (2 * p)) + abs(S * S - 1 - T * T) < tol) & (p < 4.99)).any())
wrong = w & (abs(T * T - (p + 4) / (2 * p)) + abs(S * S - 1 - T * T) < tol); say('CONTROL: a wrong closed form (p + 4 instead of p + 3) matches no solution', wrong.sum() == 0)
print('time %.0f s' % (time.time() - t0)); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT SOME CHECK FAILED'); sys.exit(0 if ok else 1)
