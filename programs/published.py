"""The potential of the six invariant scalars of the SO(4,4) theory as printed by Kodama and Nozawa, arXiv:1502.01378v3, equations (3.41)
and (3.42), typed from the paper.  The program looks for its critical points with V > 0 from random starts and compares them with the closed
forms of the paper.  Variables z = (x2, mu2, mu3, theta1, theta2, theta3), mu1 = -mu2 - mu3."""
import sys, time
import numpy as np
t0 = time.time(); ok = True


def say(name, good, text=''):
    global ok; ok &= bool(good); print(('ok      ' if good else 'FAILED  ') + name, text, flush=True)


def V(z, c, wrong=0.):
    x, m2, m3, t1, t2, t3 = z; m1 = -m2 - m3; p = np.cos(t1); q = np.sin(t1); C, S, ch, e, h = np.cos, np.sin, np.cosh, np.exp, np.pi / 2
    B = (1 - p)**2 * C(2 * t2 - 2 * t3) - (1 + p)**2 * C(2 * t2 + 2 * t3); C300 = (3 + p**4 - q**4 * C(4 * t2)) / 64 - B**2 / 512; C31 = B**2 / 1024
    C321 = lambda t: q**2 * (p * S(2 * t2) * C(t) + C(2 * t2) * S(t))**2 / 64
    C110 = lambda t: 3 / 128 * (2 * q**2 * C(2 * t2) - (1 - p)**2 * C(2 * t2 - 2 * t) - (1 + p)**2 * C(2 * t2 + 2 * t))
    return ((e(6 * x) + c * c * e(-6 * x)) * (2 * C321(t3) * ch(2 * m1 - 2 * m2) + 2 * C321(t3 + h) * ch(2 * m3 - 2 * m1) + 2 * C31 * ch(2 * m2 - 2 * m3) + C300)
            + (e(-2 * x) + c * c * e(2 * x)) * (9 / 32 - 3 / 32 * (p**2 * ch(2 * m1) + q**2 * C(t3)**2 * ch(2 * m2) + q**2 * S(t3)**2 * ch(2 * m3)) * (1 + wrong))
            + 2 * (e(2 * x) + c * c * e(-2 * x)) * (-3 / 32 * q**2 * C(2 * t2) * ch(2 * m1) + C110(t3) * ch(2 * m2) + C110(t3 + h) * ch(2 * m3)))


I = np.eye(6); G = lambda z, c, w=0.: np.array([V(z + 1e-30j * I[i], c, w).imag / 1e-30 for i in range(6)]); H = lambda z, c, w=0., h=1e-5: np.array([(G(z + h * I[i], c, w) - G(z - h * I[i], c, w)) / (2 * h) for i in range(6)])


def newton(z, c, w=0., n=60):
    for _ in range(n):
        d = -np.linalg.pinv(H(z, c, w), rcond=1e-7) @ G(z, c, w); m = np.linalg.norm(d); z = z + d * min(1, .4 / m if m > 0 else 1)
        if m < 1e-11 or abs(z[:3]).max() > 4: break
    return z


def closed(c):
    """V/V_origin of the families (I) and (II) at the value c"""
    r = lambda p, S, T, al, ga: 2 * abs((np.cos(al)**2 * p / 3)**3 * np.cos(ga)**2 * (T * T - S * S))**.25 * (1 + c * c)
    x = min(z.real for z in np.roots([c * c, 3 * (2 * c * c - 1), -3 * (c * c - 2), 1]) if abs(z.imag) < 1e-9 and z.real > 1); z = (x - 1)**2 / (x * x + 6 * x + 1); p = (3 * x * x - 2 * x + 3) / (6 * x - x * x - 1); a = p * (z + 1) / 2 / r(p, np.sqrt(z) * (p + 1) / 2, np.sqrt(z) * (p - 1) / 2, np.arctan(c / x**.5), np.arctan(c * x**1.5))
    lo, hi = np.sqrt(6 / 5), 2 / np.sqrt(3); f = lambda g: ((g - 1) / (g + 1))**.75 * np.sqrt((3 + 2 * g) / (3 - 2 * g))
    for _ in range(100): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) < c else (lo, m)
    g = lo; d = g * g - 1; b = (5 * g * g - 6) / (2 * d * d) / r((3 - g * g) / d, np.sqrt(3 / (3 - g * g)), g / np.sqrt(3 - g * g), np.arctan((g - 1) / (g + 1) * np.sqrt((3 + 2 * g) / (3 - 2 * g))), np.arctan(np.sqrt((3 + 2 * g) / (3 - 2 * g)))); return a, b


rng = np.random.default_rng(5); say('V = (1 + c^2)/4 at the origin of the scalar fields, for all angles', max(abs(V(np.r_[0, 0, 0, rng.normal(size=3)], .3) - 1.09 / 4) for _ in range(5)) < 1e-14)
z3 = np.array([-.3420, 1.3573, -.1545, 2.3566, 1.4031, 2.6104]); c = np.tan(.3341); z3 = newton(z3, c); a, b = closed(c); e = np.linalg.eigvalsh(H(z3, c))
say('a third critical point with V > 0 at c = tan 0.3341', abs(G(z3, c)).max() < 1e-12 and abs(V(z3, c) / ((1 + c * c) / 4) - b) < 1e-10, 'V/V_origin = %.6f, gradient %.0e, x2 = %.5f, mu = (%.5f, %.5f, %.5f), theta = (%.5f, %.5f, %.5f)' % (V(z3, c) / ((1 + c * c) / 4), abs(G(z3, c)).max(), z3[0], -z3[1] - z3[2], *z3[1:]))
say('CONTROL: with one coefficient changed by one per cent this is not a critical point', abs(G(z3, c, .01)).max() > 1e-4)
for om in (.262, .3341, .35):
    c = np.tan(om); a, b = closed(c); hit = {}; T1 = time.time(); n = 0
    while n < 400 and time.time() - T1 < 25 and len([k for k in hit if min(abs(k - a), abs(k - b)) < 1e-6]) < 2:
        n += 1; z = newton(np.r_[rng.normal(size=3) * [.4, .9, .9], rng.uniform(0, np.pi, 3)], c)
        if abs(z[:3]).max() < 4 and abs(G(z, c)).max() < 1e-9: v = V(z, c) / ((1 + c * c) / 4); hit[round(v, 7)] = hit.get(round(v, 7), 0) + 1
    say('omega = %.4f: the point of arXiv:1211.3414 (%.6f) and the third point (%.6f) are found' % (om, a, b), min(abs(np.array(list(hit)) - a)) < 1e-6 and min(abs(np.array(list(hit)) - b)) < 1e-6, '%d starts, values with V > 0: %s' % (n, [float(k) for k in sorted(hit) if k > 0]))
print('time %.0f s' % (time.time() - t0)); print('RESULT ALL CHECKS PASSED' if ok else 'RESULT SOME CHECK FAILED'); sys.exit(0 if ok else 1)
