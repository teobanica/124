# Separation of the Lieb branches in a rubidium gas

This folder reproduces the finite-coupling data and computes the four asymptotic coefficients and the limiting crossover momentum independently. The scripts write the CSV files next to their sources. The first two scripts need no external inputs. The third reads their outputs. All three run offline. All numerical results are approximate. In particular a finite sign grid cannot certify a global inequality or the uniqueness of a minimum.

## Running the checks

Use Python 3 with NumPy, SciPy and mpmath. The included CSV files were generated with NumPy 2.3.5, SciPy 1.17.0 and mpmath 1.3.0. From this folder, run

```sh
python3 -B branches.py
python3 -B limit.py
python3 -B compare.py
```

The first two runs are independent. The finite-coupling solver sets the BLAS thread count to one. Small differences in the last digits and residuals are expected across libraries and machines.

## Finite coupling

The rapidity interval is rescaled to [-1,1]. With interaction scale one before rescaling, a = 1/Q and the integral kernel after rescaling is a/[π(a²+u²)]. The program's density is n/Q in physical notation, so γ = a/(rescaled density). Both reduced momentum x and normalized separation W are invariant under the change of scale.

The solver uses a Gauss-Legendre rule on [0,1] and its reflection, splitting the even and odd systems. It integrates the Cauchy kernel analytically in the momentum and energy primitives. The common linear part of the two energies is subtracted before forming their difference. At x = 0 the code evaluates the limiting effective-mass ratio by differentiating the velocity at the edge.

- `spectrum.csv` contains the two branch energies and their tangent at γ = 1 in units of ℏ²n²/m.
- `rubidium.csv` gives the illustrative homogeneous-tube calculations in Section 12. The probe wave number and line density are both in inverse micrometers. These rows are model predictions, not experimental data.
- `curves.csv` contains 61 couplings from 0.001 to 100. The W columns refer in order to x = 0, 0.1, 0.25, 0.5, 1, 2 and π. The endpoint defect is |c Z(Q)²/(π n) − 1|.
- `minima.csv` lists stationary points obtained by bracketing the first derivative for nine x values. The reported γ and W are from the refined solve. The scaled columns divide them by x^(4/3) and x^(1/3), respectively. N1 and N2 are node counts on **each** half of the interval. The two relative changes are |standard/refined − 1|. The last column uses the refined endpoint defect.
- `curvature.csv` compares normalized curvature at Q = 20, 50 and 100 with its weak coupling limit for x = π/4, π/2, 3π/4 and π. The limit in Proposition 12.2 is b³/(3x²), where b = sin(t) and 2t − sin(2t) = x for 0 < t ≤ π/2. Each row gives the two quadrature orders per half, the two estimates, their absolute difference and the analytic limit. The paper displays the refined estimates.
- `signs.csv` summarizes the derivative scan for 75 reduced momenta and 105 logarithmically spaced a values from 0.009 to 48. Each row gives the number of sign changes, the first bracket, the two endpoint values of S/p² = −γ W'(γ), and the smallest sampled value of C = γ² W''(γ) + 2y γ W'(γ), with y = γ/(γ + x^(4/3)/2). Equivalently C = y²(1−y)² d²W/dy², at fixed x. The final two columns give the minimum of C(1+γ)^(5/2)/√γ on the grid at this x and the coupling at which it is attained. The code uses the endpoint formulas with the resolvent and checks them against independent five-point stencils in log γ at 16 points.

## Limiting constants

`limit.py` applies de Hoog inversion to the Laplace transforms exp(∓B(s))/s for the exterior and interior profiles. Here B is the logarithmic Stirling remainder at s/(2π). Dividing these transforms by s, s² and s³ gives the first three primitives on each positive distance axis. The interior third primitive contributes with a minus sign when returning to the signed coordinate. Newton iteration solves the equal-momentum and stationarity equations for the two positive distances to the edge.

`limit.csv` reports these distances, t*, the sum I of the second primitives there, and the leading coefficients (π t*²)^(−2/3) and 3I (π t*²)^(−2/3)/(4t*). The last three columns are the correction coefficients B_gamma and B_W from Section 9, computed by analytic differentiation, and the crossover momentum s* = π t*/3. The two rows use 17 and 26 decimal digits of working precision. Stability across the two runs is a numerical diagnostic.


## Relative errors

`compare.py` combines the higher-precision row of `limit.csv` with `minima.csv`. It writes `errors.csv` and prints the table of percentage errors from Section 12. Each error is 100 |approximation / finite-coupling value − 1|. The second approximations subtract B_gamma x² and B_W x from the leading terms for γ* and W*, respectively. The script also checks the sampled sign pattern and reports the smallest normalized curvature in `signs.csv`.

It also prints the observed exponents of the two corrected relative errors on halving x from 0.02 to 0.01 and the coefficient C_W / √C_γ of the separation relative to the common tangent.
