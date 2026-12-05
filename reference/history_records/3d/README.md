# Pressure and contact impulses at a common endpoint in three-dimensional flow

Two archived forced Kolmogorov velocity fields on the ordinary periodic cube of side \(2\pi\) were continued with the finite contact ring from Chapter 42. Each comparison begins at archive time 50 from the same **physical velocity**, with zero carrier displacement. The three sectors are even gluing, odd gluing, and a disconnected carrier (ordinary fluid). The two active sectors use identical local parameters, reciprocal loading and body force. The only differing edge sign is at the ring seam. The integrations make no claim that a numerical cell is itself a microscopic locale.

## What the two histories record

The applied force per unit mass is \(f_0=(\cos 4y,0,0)\), with regional contribution \(F(t)b(x)\), \(b=\sqrt2\cos(3y)e_x\). Use the full carrier relaxation operator \(L_s=\gamma I+\lambda L_{\rm ring,s}\) and the archive's unit loading vector \(c\). Its equations are \(\dot a=c(\rho-g\langle b,u\rangle)-L_sa,\ F=g\langle c,a\rangle\). The parameters are \(g=0.5,\rho=0.22,\gamma=0.25,\lambda=3\) and 12 ring sites. Each velocity evolution includes the actual back reaction of this force. The shared scalar \(F(t)\) is deterministic given the velocity and carrier initial state. Distinct tracers ending at the same point can sample different spatial values of \(b\) along the way.

At a fixed terminal time \(T\), choose a uniform endpoint \(x\) and two independent molecular-diffusion histories reaching it. The four vector records are upstream velocity \(U\), accumulated pressure acceleration \(P\), ordinary body impulse \(B\), and regional contact impulse \(C\). The signs are those of the forward momentum equation. For each \(i\) the vector conditional mean \(m_i(x,t)\) solves

\[
 (\partial_t+u\cdot\nabla-\nu\Delta)m_i=g_i .
\]

The initial data are \((u_0,0,0,0)\); the sources in this order are \((0,-\nabla p,f_0,Fb)\). Thus \(\sum_i m_i=u\). If \(\delta Z_i\) is the difference of record \(i\) between the two histories, the signed contributions to kinetic-energy loss are

\[
 M_{ij}=\tfrac14\langle\mathbb E_x(\delta Z_i\cdot\delta Z_j)\rangle
       =\nu\int_0^T\!\langle\nabla m_i:\nabla m_j\rangle\,dt ,
 \qquad D=\sum_{ij}M_{ij}.
\]

To derive the equality, run each history backward in lag with drift \(-u\) at the corresponding physical time and diffusivity \(\nu\). The sum of \(m_i\) at the moving location and the accumulated \(g_i\) up to that lag is a martingale. Apply the cross-variation identity to two such martingales and spatially average their endpoints. Incompressibility preserves uniform volume. This is a polarization of the known Lagrangian fluctuation–dissipation relation. Normalization by \(1/4\) counts each cross entry twice when computing \(D\). [Drivas and Eyink](https://arxiv.org/abs/1606.00729)

The experiment computes the conditional means deterministically, so there is no finite-tracer sampling error. Only the \(x\)-component of each externally applied force is nonzero; all three components of upstream velocity and pressure impulse evolve. The pressure acceleration is the negative of the gradient part removed from \(-\nabla\cdot(u\otimes u)\) by the Leray projection in the momentum equation. Adding an arbitrary gradient to both \(f\) and \(\nabla p\) would leave their sum invariant and would change the named channels. Here they are fixed by the actual imposed body and regional forces.

There is a separate audit of every matrix entry. The spatially averaged terminal raw second moment in channels \(i,j\) equals the initial product plus the integrated \(\langle g_i\cdot m_j+g_j\cdot m_i\rangle\). Subtracting \(\langle m_i(T)\cdot m_j(T)\rangle\) and dividing by two recovers \(M_{ij}\). The independent total-loss check uses initial minus final kinetic energy plus separately integrated body and contact work.

## Finite-viscosity results

Here \(T=0.8\) after the restart. Rows use \(48^3\) velocity and conditional-mean grids and step 0.04, fourth-order integrating-factor Runge–Kutta, Fourier projection and strict two-thirds dealiasing. The ordinary force amplitude was common. Its realized work and the separate regional work were measured in each continuation. This test does not match total realized work between the active and disconnected sectors.

| Seed | Viscosity | Full loss \(D\), even | \(D\) with pressure omitted from the same records | Contact diagonal \(M_{CC}\), even | Two pressure/contact cross entries \(2M_{PC}\), even | \(M_{CC}\), odd |
|---:|---:|---:|---:|---:|---:|---:|
| 27 | .02500 | .217325 | .244136 | .000026741 | −.000003200 | .000014973 |
| 27 | .01250 | .134918 | .162743 | .000014394 | −.000006166 | .000008096 |
| 27 | .00625 | .078103 | .100397 | .000007574 | −.000005191 | .000004274 |
| 94 | .02500 | .171134 | .186735 | .000031248 | −.000023921 | .000017452 |
| 94 | .01250 | .104893 | .120708 | .000016772 | −.000026004 | .000009405 |
| 94 | .00625 | .060046 | .072635 | .000008796 | −.000020146 | .000004946 |

Changing the even seam to odd lowered the contact diagonal by **43.6–44.2%** in these six comparisons. Pressure/contact cross entries were negative in all 12 active runs. Pressure/upstream entries were larger, and excluding all pressure terms increased the inferred total by 9.1–28.5% across the six even cases. The net contact contribution to the existing four-channel record, \(M_{CC}+2\sum_{j\ne C}M_{Cj}\), was positive and below 0.1% of \(D\). Turning the carrier off and recomputing the fluid gives a different experiment: at \(\nu=.025\) the even-sector loss exceeded the ordinary-fluid loss by .0002172 and .0001318 in the two seeds. The respective differences at \(\nu=.00625\) were .0000616 and .0000400. Direct contact work was not identified with its impulse variance.

One independently checkable way to test cancellation is to project the contact difference in the Hilbert space of endpoint/trajectory pairs onto the global linear span of the other three vector differences. Its squared residual in the \(1/4\) normalization is

\[
 M_{CC}^{\perp}=M_{CC}-M_{Cj}(M_{jj})^\dagger M_{jC},\qquad j=(U,P,B).
\]

The residual is a lower bound on \(D\), since the actual total difference includes the entire contact vector with coefficient one. It cannot be canceled by any **constant linear combination** of the measured companion channels. It gives no such assertion for additional unmeasured fields or endpoint-specific nonlinear predictors. In these six even cases the residual retained 99.80–99.95% of \(M_{CC}\). A weakly correlated small channel can retain nearly all its own variance while a cross term with a much larger channel is comparable in magnitude. Both the residual and the original signal decreased strongly over the sampled viscosities. These data show no positive viscosity-independent contact floor.

## How the force gluing first enters the record

For both active rings reset to \(a=0\), write \(s=F'(0)=g(\rho-g\langle b,u_0\rangle)\) and let \(A=-u_0\cdot\nabla\). Both active sectors carry unit squared loading. Smoothness gives \(m_C=\frac12st^2b+O(t^3)\), hence

\[
 M_{CC}=\nu T^5\|\nabla b\|_2^2s^2/20+O(\nu T^6).
\]

At the first differing order, \(F_+''(0)-F_-''(0)=s\langle c,(L_- -L_+)c\rangle\): the fluid acceleration is the same initially because \(F(0)=0\). The \(L_\pm\) here include stiffness. The \(t^3\) contact mean contains \(F''(0)b/6\); the other order-three terms agree between the two sectors. Squaring the gradient and integrating gives

\[
 M_{CC}^{+}-M_{CC}^{-}
 =\nu T^6\|\nabla b\|_2^2s^2\langle c,(L_- -L_+)c\rangle/36+O(\nu T^7).
\]

Local gluing therefore enters the first nonzero contact variance through the loading, and its global sign enters one order later. The remainder statements refer to fixed smooth initial data and fixed \(\nu\), with the relevant finite derivative bounds. A uniform vanishing-viscosity estimate would require those bounds uniformly.

For \(g_0=-\nabla p(0)\), \(m_P=tg_0+O(t^2)\). The apparent \(T^4\) covariance with \(m_C\) vanishes: \(\langle\nabla g_0:\nabla b\rangle=0\) for a periodic gradient and a solenoidal \(b\). Terms containing a time derivative of the instantaneous pressure force or a Laplacian at the next order vanish for the same reason. Advection can break that orthogonality of the *accumulated* records. Direct expansion gives

\[
 \lim_{T\downarrow0}\frac{M_{PC}}{\nu T^5}
 =s\left[\langle\nabla g_0:\nabla Ab\rangle/30+
         \langle\nabla Ag_0:\nabla b\rangle/20\right].
\]

Seed 27 gives predicted coefficients .00393967 for the \(T^5\) contact term, −.00164337 for the \(T^5\) pressure/contact term, and .00798344 for the \(T^6\) seam difference. At \(T=.0025\) the direct integrations gave .00393738, −.00163265 and .00787563, respectively. These are specific, falsifiable statements about this chosen reciprocal force law. Topology alone supplies none of their dimensional coefficients.

## Resolution and limitations

The 18 main continuations use three viscosities, two starts and three active/contact conditions. Two lower-viscosity even cases were repeated at both \(48^3\) and \(64^3\) with step .02. Four additional short runs resolve the onset coefficients. At .00625, refining the space at fixed .02 step changed \(D\) by 0.15% and 0.07% and \(M_{CC}\) by about 0.10% in the two cases. The negative pressure/contact entries changed in magnitude by about 5.2% and 4.6%. The largest fraction of high-mode kinetic dissipation (\(\max |k_i|>N/4\)) across the refined short windows was 2.24% and 1.53%. These are finite resolution comparisons. Two seeds and one short interval supply no universal statement about turbulent onset or stationary high-Reynolds-number flux.

Across the 22 full-window integrations the largest entrywise discrepancy between the two independent covariance ledgers was \(3.18\times10^{-6}\); for \(M_{CC}\) alone it was below \(10^{-10}\). The full kinetic budget discrepancy was below \(3.0\times10^{-7}\). Positive semidefiniteness, the rotational/conservative form of advection, and the first velocity step of the original carrier solver were checked. Equivalence to a continuum Brownian-tracer covariance holds as a PDE identity for smooth velocity; these numerical conditional means and their sources are Galerkin approximations.

## Reproduction

Run the following from the repository root with Python 3 and NumPy. The solver uses this repository for both original \(48^3\) restart files and for the reciprocal contact parameters. All 26 JSON files contain the complete signed Gram matrices at both halfway and final time, raw-moment checks, work inputs and resolution diagnostics.

```sh
python numerical/history_records/impulse_covariance.py --full --output generated/history_records/3d
python numerical/history_records/summarize.py --input generated/history_records/3d --reference reference/history_records/3d/summary.json
```

[Continuation and covariance code](../../../numerical/history_records/impulse_covariance.py) · [Summary calculation](../../../numerical/history_records/summarize.py) · [Reference summary](summary.json)
