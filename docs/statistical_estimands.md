# Statistical estimands

## What changes when the model is refitted?

Let $T$ be the observed training data in a condition, $E$ the fixed labeled evaluation observations and $B$ the fixed attribution background. Write $f(T)$ for the function returned by the entire training procedure, including any scaling. The output scale and replacement rule are part of the [attribution definition](attribution.md).

For a given case $x$, the interventional coalition value averages the model output at $(x_S,b_{-S})$ over background rows $b$. Each row supplies all missing coordinates together. The local Shapley value $\phi_j$ averages the increment from adding feature $j$ over all orders. Our empirical global score is

$$
I_j(T,E,B)=\frac{1}{|E|}\sum_{x\in E}|\phi_j(x;f(T),B)|.
$$

For the linear logit, $I_j=|\beta_j|\,|E|^{-1}\sum_{x\in E}|x_j-\mu_{B,j}|$. Thus within one condition the multiplier of the **absolute raw-unit slope** is fixed across refits. The model's own scaler still changes with the training sample. This factorization helps identify what can change the score in the [pilot](../configs/pilot.yaml).

Fit 0 uses the complete $T$. Draw $T^*$ by sampling $|T|$ rows from $T$ with replacement. Refit every training step and calculate $I_j(T^*,E,B)$. The [bootstrap procedure](../src/statxai/bootstrap.py) compares the resulting vector with $I(T,E,B)$, holding $T,E,B$, model specification and algorithmic seeds fixed while varying the resampled indices.

Permutation importance and marginal SAGE use signed loss scores. Permutation measures the increase in empirical log loss after shuffling one column. SAGE allocates the reduction in loss as features become observed, averaging probabilities over fixed donors before scoring. The same ranking summaries apply to each method against its own reference. Raw magnitudes have different units and targets.

## What constitutes agreement?

For score vectors $u$ and $w$, all comparisons align coordinates by the archived feature order. The [implementation](../src/statxai/metrics.py) uses these conventions.

- **Spearman correlation** is the Pearson correlation of rank vectors with midranks for ties.
- **Kendall tau-b** is $(C-D)/\sqrt{(C+D+U)(C+D+V)}$, where $C,D$ count concordant and discordant feature pairs and $U,V$ count pairs tied only in the first or only in the second vector. Pairs tied in both contribute to none of these counts. Constant vectors give undefined correlations, excluded from summaries with valid counts recorded.
- **Top-k set** $A_k(u)$ contains the $k$ largest scores, resolving ties by original column order. The cutoffs are 3, 5 and 10. Loss-based scores retain their signs.
- **Jaccard similarity** is $m/(2k-m)$ for $m=|A_k(u)\cap A_k(w)|$. **Exact agreement** is the indicator of $m=k$, irrespective of order inside the set.
- **Selection frequency** for feature $j$ is the number of refits containing $j$ in their top $k$, divided by the number of refits. It estimates inclusion under this conditional resampling procedure.
- **Refit summaries** exclude the reference and all fixed-fit controls. SD uses the sample denominator. Empirical 2.5th and 97.5th percentiles use linear interpolation. They describe refit dispersion with no established population confidence coverage.

AUROC ranks cases by their class-1 probabilities, with half credit for tied positive–negative pairs. It places no constraint on how many feature pairs or selected features must agree. See the [equal-AUROC example](../reports/technical_report.md#81-identical-auroc-different-shortlists).

## Which uncertainty is represented?

| Mechanism | Comparison and scope |
| --- | --- |
| Training-sample refitting | Change $T^*$ with common evaluation cases, background and learner settings. The resulting dispersion is conditional on the observed data. |
| Evaluation sampling | A new $E$ would change the case average even for a fixed fit. The primary refits do not vary $E$. |
| Background sampling | A new $B$ could change the linear baseline, tree integrals or SAGE risks. Donors and training means stay fixed within each condition. |
| Attribution Monte Carlo draws | [Fixed-fit controls](../reports/tables/fixed_fit.csv) vary shuffles or orders for five seeds against seed 901. The fit and donors stay fixed. |
| Attribution target | [Two coalition games](analytical.md) can disagree at a fixed function and distribution. This is a change of estimand. |
| Computational environment | [Strict replay](reproducibility.md#stage-9-comparison-and-forest-diagnostics) compares implementations of the same protocol across tested environments. Fitted splits and rankings can change. |

The [simulation](simulation.md) averages one summary per independent dataset, each with its own training and evaluation sample. For $R$ valid summaries, MCSE equals their sample SD divided by $\sqrt R$. The outer variation combines sources and does not separately estimate an evaluation or background variance component. The study does not add these mechanisms into one uncertainty estimate.
