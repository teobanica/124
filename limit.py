"""Minimum of the limiting profile via Laplace inversion (mpmath)."""
from pathlib import Path
import csv
from mpmath import mp

ROOT = Path(__file__).resolve().parent


def B(s):
    """Binet remainder for z=s/(2*pi)."""
    z = s/(2*mp.pi)
    return mp.loggamma(z) - (z-mp.mpf('0.5'))*mp.log(z) + z - mp.log(2*mp.pi)/2


def side(h, sign):
    # sign +1 is the exterior. f(u) = H(sign*u), u > 0.
    # Return f'(h), f(h), T(h)=int_0^h f, I(h)=int_0^h T.
    def transform(s, j):
        b = -sign*B(s)
        return mp.expm1(b) if j == 0 else mp.exp(b)/s**j
    return tuple(mp.invertlaplace(lambda s: transform(s, j), h, method='dehoog')
                 for j in range(4))


def minimum(dps):
    with mp.workdps(dps):
        # Solve T_+(h_+) = T_-(h_-) and t^2 J = (7/3) (I_+ + I_-).
        a, b = mp.mpf('1.85'), mp.mpf('0.97')
        for _ in range(10):
            da, fa, ta, ia = side(a, 1)
            db, fb, tb, ib = side(b, -1)
            F = ta - tb
            G = ta**2/fa + tb**2/fb - 7*(ia+ib)/3
            if max(abs(F), abs(G)) < mp.power(10, 4-dps):
                break
            ga = -ta/3 - da*(ta/fa)**2
            gb = -tb/3 - db*(tb/fb)**2
            det = fa*gb + fb*ga
            a, b = a - (gb*F+fb*G)/det, b - (fa*G-ga*F)/det
        else:
            raise ArithmeticError('Newton iteration did not converge')
        t = (ta+tb)/2
        scale = (mp.pi*t**2)**(-mp.mpf(2)/3)
        height = 3*scale*(ia+ib)/(4*t)
        # Exact derivatives of the limiting formulas with respect to t.
        # db differentiates b -> H(-b), so the argument sign is included.
        def third(h, sign):
            return mp.invertlaplace(lambda s: mp.exp(-sign*B(s))/s**4,
                                    h, method='dehoog')
        D, D3 = ia+ib, third(a,1)-third(b,-1)
        J = 1/fa + 1/fb
        Jp = -da/fa**3 - db/fb**3
        X = t*(ia/fa-ib/fb)
        Xp = X/t + t*t*(1/fa**2-1/fb**2) + t*(-ia*da/fa**3+ib*db/fb**3)
        R = (5*D-3*t*t*J)/(32*mp.pi) + (15*D3-9*X)/64
        Rp = (-t*J-3*t*t*Jp)/(32*mp.pi) + (15*X/t-9*Xp)/64
        Bp = t*t*Jp-t*J/3
        # The correction in scaled W is R/(pi*t^3).
        # Transform its derivative and the second derivative of Phi
        # to z=gamma/x^(4/3), with dt/dz=-3t/(4z).
        dt = -3*t/(4*scale)
        curvature = 3*Bp*dt**2/(4*mp.pi**(mp.mpf(2)/3)*t**(mp.mpf(10)/3))
        slope = (t*Rp-3*R)*dt/(mp.pi*t**4)
        Bgamma = slope/curvature
        Bw = -R/(mp.pi*t**3)
        assert curvature > 0
        values = (a, b, t, D, scale, height, Bgamma, Bw, mp.pi*t/3)
        print(dps, *[mp.nstr(v, dps-3) for v in values], flush=True)
        return values


if __name__ == '__main__':
    rows = []
    for digits in (17, 26):
        v = minimum(digits)
        rows.append([digits] + [mp.nstr(x, digits-3) for x in v])
        if digits == 17:
            first = v
    diff = max(abs(x-y) for x,y in zip(first,v))
    print('Maximum absolute change', mp.nstr(diff, 5))
    if diff > 1e-11:
        raise ArithmeticError('Laplace inversion did not stabilize')
    with (ROOT/'limit.csv').open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['decimal_precision','h_plus','abs_h_minus','t_star','I','gamma_coefficient','W_coefficient','B_gamma','B_W','s_star'])
        out.writerows(rows)
