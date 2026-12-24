"""Finite-coupling data for the Lieb branch separation (NumPy, SciPy)."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from numpy import pi
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.special import roots_legendre

ROOT = Path(__file__).resolve().parent
X = (pi, 2., 1., .5, .25, .1, .05, .02, .01)


@lru_cache(maxsize=64)
def grid(N):
    s, w = roots_legendre(N)
    return (s+1)/2, np.sqrt(w/2)


class Gas:
    """Divide all rapidities by Q, so the interval is [-1,1] and a=1/Q."""
    def __init__(self, a, level=1):
        self.a = a
        # Resolve the Cauchy kernel on each half. Split even and odd systems.
        self.N = N = 16*int(np.ceil(level*max(48., 8.5/a)/16))
        s, t = grid(N)
        A = self.kernel(s[:,None]-s)*t[:,None]*t
        B = self.kernel(s[:,None]+s)*t[:,None]*t
        right, left = self.kernel(s-1), self.kernel(s+1)

        def dressed(sign, source):
            M = -A-sign*B
            M.flat[::N+1] += 1
            F = np.column_stack((source, (right+sign*left)/2))
            return (t[:,None]*solve(M, t[:,None]*F, assume_a='pos', overwrite_a=True)).T
        z, e = dressed(1, np.ones_like(s))
        y, o = dressed(-1, s)
        # Lowercase vectors include quadrature weights.
        self.s = np.r_[-s[::-1], s]
        self.z = np.r_[z[::-1], z]
        self.y = np.r_[-y[::-1], y]
        self.r = np.r_[(e-o)[::-1], e+o]
        self.n = n = z.sum()/pi
        self.gamma = a/n
        k = self.kernel(1-self.s)
        self.d = d = 1+k@self.z
        self.c = c = (1+k@self.y)/d
        self.R = self.kernel(2.) + k@self.r[::-1]
        self.defect = abs(c*d*d/(pi*n)-1)
        dk = -2*(1-self.s)*k/((1-self.s)**2+a*a)
        self.W0 = (1+dk@(self.y-c*self.z))/d**2

    def kernel(self, u):
        return self.a/(pi*(u*u+self.a**2))

    def integral(self, u):
        # Integral of K(v-s) for v from 1 to u. atan2 keeps the correct branch.
        return np.arctan2(self.a*(u-1), self.a**2 + (u-self.s)*(1-self.s))/pi

    def values(self, x):
        """Return W, S/p^2 = -gamma W_gamma and the transformed curvature test."""
        p, c = x*self.n, self.c
        W = S = D = 0.
        for sign, lo, hi in [(1, 1., 1+p), (-1, -1., 1.)]:
            u = brentq(lambda v: v-1+self.integral(v)@self.z-sign*p, lo, hi,
                       xtol=2e-15, rtol=1e-15)
            shifted = (u-1)*((u+1)/2-c) + self.integral(u)@(self.y-c*self.z)
            W += shifted
            k = self.kernel(u-self.s)
            Z = 1+k@self.z
            U = (u+k@self.y)/Z
            # The two signed linear energies cancel in the sum.
            S += Z*(U-c)*(U+c)-2*shifted
            rp = self.kernel(u-1) + k@self.r
            rm = self.kernel(u+1) + k@self.r[::-1]
            D += 8*Z*c**3*self.R + self.d*((U-c)**3*rp-(U+c)**3*rm)
        y = self.gamma/(self.gamma+x**(4/3)/2)
        return W/p**2, S/p**2, (D-(1+2*y)*S)/p**2


def at(g):
    a = brentq(lambda a: Gas(a).gamma-g, .44*np.sqrt(g), g/pi+.9*np.sqrt(g),
               xtol=2e-15, rtol=2e-14)
    return Gas(a)


def stationary(x, level):
    a0 = (.14 if x >= 1.5 else .20)*x**(2/3)
    a1 = .44*x**(2/3)
    a = brentq(lambda a: Gas(a, level).values(x)[1], a0, a1, xtol=2e-14)
    m = Gas(a, level)
    W, S, C = m.values(x)
    if C <= 0 or abs(S) > 1e-7:
        raise ArithmeticError('Minimum check failed')
    return m, W


def save(name, header, rows):
    with (ROOT/name).open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(header.split())
        for row in rows:
            out.writerow([format(v,'.13g') if isinstance(v,float) else v for v in row])


def minima():
    rows = []
    for x in X:
        m, W = stationary(x, 1)
        r, V = stationary(x, 1.5)
        row = (x,r.gamma,V,r.gamma/x**(4/3),V/x**(1/3),m.N,r.N,
               abs(m.gamma/r.gamma-1),abs(W/V-1),r.defect)
        print('minimum', *[format(v,'.10g') for v in row], flush=True)
        rows.append(row)
    save('minima.csv', 'x gamma W scaled_gamma scaled_W N1 N2 rel_gamma rel_W endpoint_defect', rows)



def spectrum():
    """Positive energies divided by hbar^2 n^2/m and the common tangent."""
    m = at(1.)
    rows = []
    for x in np.linspace(0., pi, 65):
        p = x*m.n
        if x == 0.:
            rows.append([0., 0., 0., 0.])
            continue
        row = [x, x*m.c/m.n]
        for sign, lo, hi in [(1, 1., 1+p), (-1, -1., 1.)]:
            u = brentq(lambda v: v-1+m.integral(v)@m.z-sign*p, lo, hi,
                       xtol=2e-15, rtol=1e-15)
            row.append(sign*((u-1)*(u+1)/2 + m.integral(u)@m.y)/m.n**2)
        assert abs(row[2]-row[3]-x**2*m.values(x)[0])<1e-10
        rows.append(row)
    save('spectrum.csv', 'x tangent particle hole', rows)

def curves():
    rows = []
    for l in np.linspace(-3.,2.,61):
        g = 10.**l
        m = at(g)
        rows.append((l,g,m.W0,*[m.values(x)[0] for x in (.1,.25,.5,1.,2.,pi)],m.defect))
    save('curves.csv', 'log10_gamma gamma W0 W01 W025 W05 W1 W2 Wpi endpoint_defect', rows)
    print('Maximum endpoint defect on curves',max(r[-1] for r in rows),flush=True)


def signs():
    xs = np.unique(np.r_[X,np.geomspace(.01,pi,50),np.linspace(.1,pi,20)])
    # One solve per coupling, shared by all reduced momenta.
    data, gs = [], []
    for a in np.geomspace(.009,48.,105):
        m = Gas(a)
        gs.append(m.gamma)
        data.append([m.values(x)[1:] for x in xs])
    gs = np.array(gs)
    data = np.array(data)
    rows = []
    for i,x in enumerate(xs):
        S, C = data[:,i,:].T
        jumps = np.flatnonzero(np.sign(S[1:]) != np.sign(S[:-1]))
        lo = gs[jumps[0]] if jumps.size else ''
        hi = gs[jumps[0]+1] if jumps.size else ''
        scaled = C*(1+gs)**2.5/np.sqrt(gs)
        rows.append((x,len(jumps),lo,hi,S[0],S[-1],C.min(),gs[C.argmin()],scaled.min(),gs[scaled.argmin()]))
    print('Sign grid',len(gs),len(xs),'gamma range',gs[0],gs[-1])
    print('Sign changes per x', np.unique([r[1] for r in rows], return_counts=True))
    print('Smallest transformed test',min(r[6] for r in rows))
    print("Smallest normalized test (full row)", min(rows, key=lambda r:r[-2]))
    save('signs.csv', 'x changes gamma_lo gamma_hi S_first S_last C_min gamma_at_C_min normalized_min gamma_at_normalized_min', rows)


def weak_curvature():
    """Compare the curvature at fixed x with its weak coupling limit."""
    rows = []
    orders = (20, 50, 100)
    gases = [(Gas(1/Q), Gas(1/Q, 1.5)) for Q in orders]
    for x in (pi/4, pi/2, 3*pi/4, pi):
        # u=cos(angle), b=sin(angle) in Proposition 3.4.
        angle = brentq(lambda a: 2*a-np.sin(2*a)-x, 0., pi/2, xtol=2e-15)
        limit = np.sin(angle)**3/(3*x*x)
        if x == pi:
            assert abs(limit - 1/(3*pi*pi)) < 1e-14
        def normalized(m):
            return m.values(x)[2]*(1+m.gamma)**2.5/np.sqrt(m.gamma)
        results = []
        for Q, (gas, fine) in zip(orders, gases):
            v, vf = normalized(gas), normalized(fine)
            results.append(vf)
            rows.append((x, Q, fine.gamma, gas.N, fine.N, v, vf, abs(v-vf), limit))
        print('Weak curvature', x/pi, *[f'{z:.7f}' for z in results+[limit]])
    print('Max curvature change on refinement', max(row[-2] for row in rows))
    save('curvature.csv', 'x Q gamma N1 N2 standard refined abs_change limit', rows)


def check_derivatives():
    # Compare the endpoint formulas with five-point stencils in log gamma.
    xs = (.01, .1, 1., pi)
    h = .001
    maximum = np.zeros(2)
    for a in (.035, .2, 1., 10.):
        m = Gas(a)
        samples = [at(m.gamma*np.exp(k*h)) for k in (-2,-1,0,1,2)]
        for x in xs:
            _, S, C = m.values(x)
            w = np.array([r.values(x)[0] for r in samples])
            first = (w @ np.array([1.,-8.,0.,8.,-1.]))/(12*h)
            second = (w @ np.array([-1.,16.,-30.,16.,-1.]))/(12*h*h)
            y = m.gamma/(m.gamma+x**(4/3)/2)
            maximum = np.maximum(maximum,[abs(S+first), abs(C-second-(2*y-1)*first)])
    print('Maximum absolute stencil differences (S, C)', *maximum)
    if maximum[0] > 1e-7 or maximum[1] > 1e-5:
        raise ArithmeticError('Derivative check failed')


def rubidium():
    # q and n in inverse micrometers. g_1D varies at fixed q and n.
    m_rb, hbar = 1.44316e-25, 1.054571817e-34
    rows = []
    for q, x in [(.25, .25), (.5, .5), (1., 1.), (2., 2.), (7.3, .6*pi)]:
        gas, W = stationary(x, 1.5)
        Hz = hbar*(1e6*q)**2*W/(2*pi*m_rb)
        rows.append((q, q/x, x, gas.gamma, W, Hz))
    save('rubidium.csv', 'q n x gamma W delta_nu_Hz', rows)


if __name__ == '__main__':
    rubidium()
    spectrum()
    minima()
    curves()
    signs()
    weak_curvature()
    check_derivatives()
