# An unused feature under two Shapley games

Fix $f(x_1,x_2)=x_1$ and let
$X=(X_1,X_2)$ be jointly Gaussian with zero means, unit variances and
covariance $\rho$. The [benchmark](../src/statxai/analytical.py) has no
training sample, fitted parameters or bootstrap.

## Coalition values and local allocations

The interventional game fixes the observed coordinates and draws the
remaining ones from their marginal distribution. The conditional game
averages over the distribution given the observed coordinates.

$$
v_{\mathrm{int}}(S,x)=\mathbb E[f(x_S,X_{-S})],\qquad
v_{\mathrm{cond}}(S,x)=\mathbb E[f(X)\mid X_S=x_S].
$$

The Gaussian residual $X_1-\rho X_2$ has zero covariance with $X_2$ and is
independent of it. Hence $\mathbb E[X_1\mid X_2=x_2]=\rho x_2$. The games
can differ only for the coalition containing feature 2 alone.

| Observed set | Interventional | Conditional |
|---|---:|---:|
| ∅ | 0 | 0 |
| {1} | $x_1$ | $x_1$ |
| {2} | 0 | $\rho x_2$ |
| {1, 2} | $x_1$ | $x_1$ |

Write $v_0,v_1,v_2,v_{12}$ for the four rows. Each feature enters first
in one ordering and second in the other. Averaging the two marginal gains gives

$$
\phi_1=\tfrac12(v_1-v_0)+\tfrac12(v_{12}-v_2),\qquad
\phi_2=\tfrac12(v_2-v_0)+\tfrac12(v_{12}-v_1).
$$

Substitution gives

$$
\phi^{\mathrm{int}}=(x_1,0),\qquad
\phi^{\mathrm{cond}}=(x_1-\rho x_2/2,\ \rho x_2/2).
$$

Both allocations sum to $x_1=f(x)-\mathbb E[f(X)]$. For $x=(1,2)$
and $\rho=0.9$ they give $(1,0)$ and $(0.1,0.9)$ respectively.

Changing the second input alone never changes the function. In the
interventional game, adding feature 2 to either possible preceding set
gives zero gain, so it is a dummy player. In the conditional game, observing
$X_2$ first changes the predicted mean by $\rho x_2$. Observing it after
$X_1$ adds nothing. The first gain can be nonzero, so functional nonuse
alone cannot establish the dummy property for this game. The choice of
game depends on whether the question concerns functional use under
replacement or information shared by observed features
([Chen et al., 2020](https://arxiv.org/abs/2006.16234)).

## Population mean absolute attribution

Define $I_j=\mathbb E|\phi_j(X)|$. A centered normal with SD $\sigma$ has
mean absolute value $\sigma\sqrt{2/\pi}$. Thus

$$
I_2^{\mathrm{int}}=0,\qquad
I_2^{\mathrm{cond}}=\tfrac{|\rho|}{2}\mathbb E|X_2|
=\frac{|\rho|}{\sqrt{2\pi}}.
$$

The conditional magnitude grows linearly from zero with $|\rho|$.
Changing the sign of $\rho$ reverses the local credit at a fixed $x_2$
and preserves the population magnitude. The signed mean is zero for every
$\rho$ because $X_2$ is centered.

For the first feature the conditional contribution is also centered Gaussian, with

$$
\operatorname{Var}(X_1-\rho X_2/2)
=1+\rho^2/4-\rho\operatorname{Cov}(X_1,X_2)=1-3\rho^2/4.
$$

Consequently $I_1^{\mathrm{int}}=\sqrt{2/\pi}$ and
$I_1^{\mathrm{cond}}=\sqrt{2/\pi}\sqrt{1-3\rho^2/4}$.
Efficiency concerns signed local contributions. Taking absolute values
before averaging can remove cancellation, so the two global magnitudes
need not sum to $\mathbb E|f(X)|$.

## Numerical verification

The [configuration](../configs/analytical.yaml) uses seed 22121 and
$N=200{,}000$ independent pairs per setting. Spawn one NumPy SeedSequence
child per correlation in the listed order. Each stream draws a standard
normal array of shape $(2,N)$ with rows $X_1$ and $Z$. Construct
$X_2=\rho X_1+\sqrt{1-\rho^2}Z$ without adjusting empirical moments.

For $A_i=|\rho X_{2i}/2|$, each independent pair contributes once.
The estimate is $\bar A$ and the archived MCSE is $s_A/\sqrt N$, with
sample variance denominator $N-1$. Since $\mathbb E|X_2|^2=1$,
$\operatorname{Var}(|X_2|)=1-2/\pi$. The population check and standardized
discrepancy are

$$
\mathrm{MCSE}_{\mathrm{theory}}=\frac{|\rho|}{2\sqrt N}\sqrt{1-2/\pi},
\qquad z_{\mathrm{MC}}=\frac{\bar A-I_2^{\mathrm{cond}}}{s_A/\sqrt N}.
$$

At zero correlation all $A_i$ vanish. The discrepancy is undefined and
stored as JSON null. The [seven archived rows](../results/analytical/run.json)
give feature 2 magnitudes. The separate diagnostics include the sample
correlation $r$, population MCSE and feature 1 checks.

| ρ | Sample r | Interventional | Conditional | Theory | Sample MCSE | Population MCSE | z |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.9 | -0.900683 | 0 | 0.359983759 | 0.359048052 | 0.000607546 | 0.000606566 | 1.540 |
| -0.6 | -0.599108 | 0 | 0.239124996 | 0.239365368 | 0.000404753 | 0.000404377 | -0.594 |
| -0.3 | -0.300139 | 0 | 0.119701181 | 0.119682684 | 0.000202461 | 0.000202189 | 0.091 |
| 0 | 0.001387 | 0 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | — |
| 0.3 | 0.300371 | 0 | 0.119974873 | 0.119682684 | 0.000203371 | 0.000202189 | 1.437 |
| 0.6 | 0.599783 | 0 | 0.239506356 | 0.239365368 | 0.000405029 | 0.000404377 | 0.348 |
| 0.9 | 0.900896 | 0 | 0.359945532 | 0.359048052 | 0.000608159 | 0.000606566 | 1.476 |

The largest absolute standardized discrepancy for feature 2 was 1.540.
All 35 primary fields matched the earlier development baseline exactly.
The [local strict replay](validation.md) also reproduced the current
archived values. The largest local reconstruction errors were zero for interventional
and $4.44\times10^{-16}$ for conditional attribution. The [tests](../tests/test_analytical.py)
also enumerate both orders and check the singular endpoints $\rho=\pm1$
on their support, $X_2=\rho X_1$. Those endpoints are outside the archived grid.

For feature 1 at $\rho=-0.9$, the conditional mean absolute contribution
was 0.502652 against a target of 0.499873. This was the largest standardized
feature 1 discrepancy across both games, at 3.29 population MCSEs.
The population MCSE for this check is the conditional contribution's
Gaussian SD times $\sqrt{(1-2/\pi)/N}$.

## What changes across studies

- **Estimation variability.** The [earlier experiments](simulation.md)
  change the training data. A fitted model can assign a nonzero coefficient
  to a proxy even when the generating logit omits it.
- **Attribution estimand.** Here the function and distribution stay fixed
  within a setting. Changing the coalition definition changes which
  information receives credit. This mechanism alone cannot explain changes
  in earlier interventional rankings.
- **Monte Carlo error.** Local allocations are known exactly. Finite draws
  introduce variation when averaging their magnitudes. Simulation checks
  the implementation. The identities follow from the derivation.

The two-feature result uses Gaussian dependence and this particular
prediction function. Neither game identifies a causal effect without
additional assumptions.
