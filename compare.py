"""Reproduce the percentage errors and the normalized curvature check in Section 12."""
import csv
from math import log2, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def percent(estimate, reference):
    return 100*abs(estimate/reference - 1)


def main():
    c = read('limit.csv')[-1]
    gc, wc, bg, bw = [float(c[k]) for k in ('gamma_coefficient', 'W_coefficient', 'B_gamma', 'B_W')]
    print('Coefficient of x^(2/3) relative to the tangent:', wc/sqrt(gc))
    last = []
    with (ROOT / 'errors.csv').open('w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['x', 'gamma_one_pct', 'gamma_two_pct', 'W_one_pct', 'W_two_pct'])
        for row in read('minima.csv'):
            x, g, w = [float(row[k]) for k in ('x', 'gamma', 'W')]
            if x > 0.25:
                continue
            g1, w1 = gc*x**(4/3), wc*x**(1/3)
            g2, w2 = g1 - bg*x*x, w1 - bw*x
            errors = [percent(g1, g), percent(g2, g), percent(w1, w), percent(w2, w)]
            if x in (0.02, 0.01):
                last.append((x, errors[1], errors[3]))
            out.writerow([x] + [format(y, '.10g') for y in errors])
            print(f'{x:.2f} {errors[0]:.3f} {errors[1]:.3f} {errors[2]:.3f} {errors[3]:.4f}')
    large, small = sorted(last, reverse=True)
    print('Exponents on halving x from 0.02 to 0.01:',
          *[log2(large[i]/small[i]) for i in (1, 2)])
    sample = read('signs.csv')
    if not all(int(r['changes']) == 1 and float(r['C_min']) > 0 for r in sample):
        raise ArithmeticError('Unexpected sign pattern on the grid')
    low = min(sample, key=lambda row: float(row['normalized_min']))
    print('Minimum normalized curvature on the grid:', low['normalized_min'],
          'at x =', low['x'], 'and gamma =', low['gamma_at_normalized_min'])


if __name__ == '__main__':
    main()
