# When discrimination persists and attribution changes

StatXAI technical report · [Data and figures](../docs/results.md) · [Validation](../docs/validation.md) · [Reproduction](../docs/reproducibility.md)

## 1. Abstract

A biomedical model may rank cases consistently while assigning different importance to correlated measurements. We examined this possibility using the Wisconsin Diagnostic Breast Cancer data. We resampled 426 training cases and held 143 evaluation cases and the attribution background fixed. Across 100 logistic bootstrap refits, mean AUROC was 0.996675, yet mean top-five Jaccard similarity to the reference ranking was 0.517778. Only 7 of 100 refits recovered the reference set. A paired study compared logistic regression, random forest and XGBoost using interventional Shapley, permutation importance and marginal SAGE. Agreement varied across both models and methods. In a Gaussian simulation with 24 settings, 2,400 independent datasets and 24,000 bootstrap refits, a proxy absent from the generating logit received more than twice as much mean attribution at correlation 0.9 as at zero for the smallest additive setting. Mean refit AUROC changed by less than 0.001. In a separate analytical example, a fixed function ignored one coordinate. Its interventional Shapley value was zero, while its conditional value reflected shared information. These findings distinguish refitting sensitivity from changes in the attribution target. They describe specific samples, models and distributions, with no claim of population interval coverage or clinical validity.

## 2. Introduction

Suppose a researcher can follow up five measurements. If two models place the same proportion of benign–malignant pairs in the correct order, will they nominate the same measurements? Radius, perimeter and area describe related aspects of a cell nucleus. A fitted score can give different weights to these measurements while preserving many pairwise comparisons between cases. A small change around the fifth rank can also change a researcher's shortlist.

The study therefore examines two orderings. Discrimination concerns **cases** ordered by a prediction. Attribution stability concerns **features** ordered by a specified score. We assess the full feature ordering and membership at three cutoffs, then use controlled examples to distinguish changes in a fitted function from changes in the question asked of it.

## 3. Related work

[Lundberg and Lee](#12-references) formalize additive explanations of individual predictions. To obtain one score per feature, this study averages absolute local contributions over a specified evaluation cohort. That aggregation discards direction and depends on the cohort.

[Covert, Lundberg and Lee](#12-references) allocate predictive power through a loss-based game. We use their [marginal sampling formulation, Appendix D.2](https://arxiv.org/pdf/2004.00668). It differs from averaging absolute local explanations and from replacing features conditionally. [Chen et al.](#12-references) relate the choice of coalition game to functional use and dependence in the data. The Gaussian benchmark makes that choice explicit.

[Williamson and Feng](#12-references) develop inference for a population measure of Shapley variable importance. Our empirical comparisons condition on specified training procedures and evaluation data. We do not implement their estimator, tests or confidence intervals.

## 4. Research questions

1. How much of a global feature ranking survives bootstrap retraining?
2. Can equally discriminating refits select substantially different feature sets?
3. How does agreement vary across model families and attribution definitions?
4. What happens to feature credit and ranks as training size and proxy correlation vary?
5. How do main-effects fits behave when the generating logit includes an interaction?
6. Can an unused input receive conditional Shapley credit for a fixed function?
7. Which sources of variability can each comparison distinguish?

## 5. Statistical definitions and estimands

Let $T$ denote the observed training sample, $E$ the fixed evaluation cases, $B$ the fixed background and $f(T)$ the fitted prediction function on the scale being explained. For a feature $j$, let $\phi_j$ be its local Shapley value, the average increment from adding it to preceding features over all feature orders. The empirical global magnitude is

$$
I_j(T,E,B)=\frac{1}{|E|}\sum_{x\in E}\left|\phi_j(x;f(T),B)\right|.
$$

Fit 0 uses all of $T$. Draw $T^*$ by sampling $|T|$ training rows uniformly with replacement. Refit the entire procedure and compute $I_j(T^*,E,B)$. Compare each refit vector with its own fit-0 vector. For the two loss methods, use their signed scores in place of $I_j$. The comparison conditions on $T,E,B$, the configuration and the specified learner and attribution seeds.

AUROC estimates the fraction of positive–negative case pairs ordered correctly, giving half credit to ties. Binary log loss averages $-y\log p-(1-y)\log(1-p)$ for class-1 probability $p$. AUROC measures discrimination. Log loss also responds to probability magnitude.

[Ranking metrics](../src/statxai/metrics.py) use Spearman correlation of average ranks and Kendall tau-b, which compares concordant and discordant feature pairs with a tie correction. Constant scores yield undefined correlations, omitted with valid counts retained. For $k$ in 3, 5 and 10, take the $k$ largest scores, breaking cutoff ties by input order. For reference and refit sets $A,C$, Jaccard similarity is $|A\cap C|/|A\cup C|$. Exact agreement requires $A=C$ regardless of order. A feature's selection frequency is the proportion of refits selecting it.

Summaries exclude fit 0 and the fixed-fit controls. Sample SD uses denominator $n-1$. Linearly interpolated 2.5th and 97.5th refit percentiles describe conditional dispersion. Population confidence coverage has not been established. See [estimands and uncertainty components](../docs/statistical_estimands.md).

## 6. Methods

### 6.1 Predictors

All [models](../src/statxai/models.py) use seed 42 and the [specified hyperparameters](../configs/biomedical.yaml).

| Predictor | Training procedure | Output for local Shapley values |
| --- | --- | --- |
| Logistic regression | Refit StandardScaler and L2 logistic regression on each training sample, $C=1$, L-BFGS, at most 2,000 iterations | Benign log-odds |
| Random forest | 64 trees, maximum depth 5, minimum 2 samples per leaf, square-root feature sampling | Benign probability |
| XGBoost | 64 trees, maximum depth 3, learning rate 0.08, histogram splits, full row and column sampling | Raw class-1 margin |

A probability increment, a change in log-odds and a change in loss have different interpretations. We compare ranks across methods and interpret raw magnitudes on their own scales.

### 6.2 Attribution

**Interventional Shapley.** Keep the observed coalition and replace missing coordinates jointly from $B$. For a linear logit, divide each standardized slope by that fit's scaling SD to obtain the original-unit coefficient $\beta_j$. Every order gives the increment

$$
\phi_j(x)=\beta_j(x_j-\mu_j),\qquad \mu_j=\operatorname{mean}_B X_j.
$$

Logistic attribution uses the complete pre-bootstrap training means for the condition. Tree SHAP uses 16 distinct training donors selected once per condition without replacement (seed 700). The [implementation](../src/statxai/attribution.py) checks the baseline against the background mean output and the baseline plus contributions against each evaluation output. The [forest precision correction](../docs/attribution.md) affects the explainer's threshold representation only.

**Permutation importance.** Shuffle a single evaluation column 12 times. Average the signed increases in held-out binary log loss over the original loss. Negative estimates indicate that the shuffles reduced observed loss on average.

**Marginal SAGE.** For each case retain features in $S$, filling the rest jointly from each of the 16 donors. Average predicted probabilities over donors **before** evaluating log loss. Let $R(S)$ be the mean case loss so obtained. The game is

$$
v(S)=R(\varnothing)-R(S).
$$

The estimator averages successive reductions in case loss along eight random feature orders per case. Signed scores sum to the reduction from the empty to the full coalition. Joint replacement preserves relationships within the replaced block but can disrupt its relationship with retained values. Conditional SAGE would require a different donor distribution given the observed coalition.

Each loss method restarts at seed 901 for every fit. Both use natural logs and clip probabilities to $[10^{-15},1-10^{-15}]$ in double precision. Separately reported predictive log loss uses scikit-learn's native probability precision. See the [fit and attribution loop](../src/statxai/bootstrap.py).

## 7. Experimental design

### 7.1 Biomedical data and refitting

The [WDBC dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) contains 569 cases with 30 measurements derived from images of cell nuclei. The [scikit-learn loader and stratified split](../src/statxai/datasets.py) use **benign as class 1**. At seed 42 the 75/25 split gave 426 training cases (267 benign) and 143 evaluation cases (90 benign). The latter yield 4,770 benign–malignant pairs.

The [pilot](../configs/pilot.yaml) uses 100 ordinary logistic refits of size 426, with bootstrap seed 2026. The [paired study](../configs/biomedical.yaml) uses the same seed for 20 draws within each condition. Models share row indices within a draw and each method evaluates the same fit. The original logistic study reuses the first 20 pilot draws, so pooling the studies would double count evidence.

| [Condition](../src/statxai/biomedical.py) | Training rows | Features | Construction |
| --- | ---: | ---: | --- |
| Original | 426 | 30 | Complete observed training partition |
| Subsample | 200 | 30 | One stratified subset, seed 808, with its own background |
| Injected | 426 | 31 | One additional noisy proxy of `worst radius` |

For injection, standardize `worst radius` to $z$ using the original training mean and population SD for both partitions. Add $0.9z+\sqrt{1-0.9^2}\,\epsilon$ with independent standard normal draws, training first, seed 303. [Observed correlations](../results/biomedical/run.json) with the source were 0.899442 in training and 0.902856 in evaluation. Evaluation case identities stay fixed throughout.

The nine condition–model combinations yield nine references and 180 refits. Three methods per fit give 567 vectors and 17,199 scores. On each original reference model, five further seeds (902–906) vary permutation draws or SAGE orders while fixing the fitted function, evaluation cases and donors. These 30 controls contribute 900 additional scores without fitting more models.

### 7.2 Gaussian simulation

The [factorial design](../configs/simulation_full.yaml) crosses training size $n\in\{200,500,1000\}$, correlation $\rho\in\{0,0.3,0.6,0.9\}$ and interaction coefficient $\gamma\in\{0,1.2\}$. Draw independent standard normal signals $X_1,X_2,X_3$, innovation $\epsilon$ and eight noise coordinates. A twelfth predictor is the proxy $P$. Draw Bernoulli outcomes with logit $\eta$.

$$
P=\rho X_1+\sqrt{1-\rho^2}\,\epsilon,\qquad
\eta=-0.2+1.4X_1-X_2+0.75X_3+\gamma X_1X_2.
$$

The generating logit assigns no direct coefficient to $P$. Fit standardized main-effects logistic regression to all 12 predictors. Regularization affects estimation even at $\gamma=0$. At $\gamma=1.2$ the fitted family omits the product term.

Each of 24 settings contains 100 independent datasets, each with 500 independent evaluation rows and ten bootstrap refits. The [generator](../src/statxai/generator.py) spawns separate data and resampling streams from master seed 40319, setting index and repeat index. Each dataset retains its own evaluation cases and original training means. The [manifest](../results/simulation/run.json) records 2,400 references, 24,000 refits and 26,400 fits in total.

The [simulation runner](../src/statxai/simulation.py) produces one summary $T_i$ per dataset. For each statistic with $R$ valid independent summaries, the estimated setting mean and Monte Carlo standard error (MCSE) are

$$
\bar T=\frac{1}{R}\sum_{i=1}^R T_i,\qquad
\operatorname{MCSE}(\bar T)=\frac{s(T_1,\ldots,T_R)}{\sqrt R}.
$$

The ten refits share a reference and evaluation cohort. They contribute to a single row. Their within-dataset dispersion, the across-dataset SD of those rows and the MCSE of the setting mean answer different questions.

### 7.3 Fixed Gaussian function

Let $X_1,X_2$ be jointly standard normal with correlation $\rho$ and fix $f(x)=x_1$. The interventional game averages $f(x_S,X_{-S})$ over marginal replacements. The conditional game uses $\mathbb E[f(X)\mid X_S=x_S]$. Since $\mathbb E[X_1\mid X_2=x_2]=\rho x_2$, only one coalition differs.

| Observed coordinates | Interventional | Conditional |
| --- | ---: | ---: |
| ∅ | 0 | 0 |
| {1} | $x_1$ | $x_1$ |
| {2} | 0 | $\rho x_2$ |
| {1, 2} | $x_1$ | $x_1$ |

Feature 2 contributes zero after feature 1. When it enters first, it contributes zero under intervention and $\rho x_2$ under conditioning. Averaging the two orders and using local efficiency (the signed sum equals $x_1$) gives

$$
\phi^{\mathrm{int}}=(x_1,0),\qquad
\phi^{\mathrm{cond}}=(x_1-\rho x_2/2,\ \rho x_2/2).
$$

Feature 2 is a dummy in the interventional game. It can convey information in the conditional game even though the function never reads it. The conditional contributions are centered Gaussian with variances $1+\rho^2/4-\rho^2$ and $\rho^2/4$. Multiplying each SD by $\sqrt{2/\pi}$ gives the population mean absolute contributions

$$
I_1^{\mathrm{cond}}=\sqrt{2/\pi}\sqrt{1-3\rho^2/4},\qquad
I_2^{\mathrm{cond}}=\frac{|\rho|}{\sqrt{2\pi}}.
$$

The [benchmark](../src/statxai/analytical.py) draws 200,000 pairs at each of [seven correlations](../configs/analytical.yaml) from −0.9 to 0.9 in increments of 0.3 (seed 22121), totaling 1,400,000 pairs. No fitting occurs. See the [derivation and MCSE definitions](../docs/analytical.md).

## 8. Results

### 8.1 Identical AUROC, different shortlists

The [pilot archive](../results/pilot/run.json) gives reference AUROC 0.997694 and log loss 0.067869. Across 100 refits, AUROC ranged from 0.993711 to 0.998742. The table summarizes records 1–100 only.

| Statistic | Mean | Sample SD | 2.5th percentile | 97.5th percentile |
| --- | ---: | ---: | ---: | ---: |
| AUROC | 0.996675 | 0.000916 | 0.994748 | 0.998323 |
| Log loss | 0.075023 | 0.007655 | 0.062593 | 0.089388 |
| Spearman | 0.792111 | 0.091048 | 0.594149 | 0.923515 |
| Kendall tau-b | 0.621885 | 0.092623 | 0.457471 | 0.786322 |
| Top-3 Jaccard | 0.420000 | 0.223833 | 0.200000 | 1.000000 |
| Top-5 Jaccard | 0.517778 | 0.209038 | 0.250000 | 1.000000 |
| Top-10 Jaccard | 0.609789 | 0.125713 | 0.428571 | 0.818182 |

Exact recovery occurred in 8, 7 and 1 of 100 refits for $k=3,5,10$, respectively. There were 69 distinct top-five sets. A larger Jaccard value at a larger cutoff need not imply more frequent exact recovery.

![AUROC against Spearman correlation for 100 refits, with two tied AUROCs highlighted](figures/discrimination.png)

**Figure 1.** Each point is one refit. The horizontal axis measures discrimination of cases, the vertical axis measures feature rank agreement with fit 0 and color encodes top-five Jaccard similarity. The highlighted pair illustrates the widest observed Jaccard spread at a tied AUROC, selected after inspecting the results.

Refits 9 and 19 both achieved **0.9962264150943396**. Sorting the archived `methods.shapley.values` in descending order and indexing `names` gives the following lists.

| Fit | First | Second | Third | Fourth | Fifth | Shared with fit 0 |
| --- | --- | --- | --- | --- | --- | ---: |
| 0 | worst texture | radius error | worst radius | worst area | worst concave points | 5 |
| 9 | worst texture | worst concave points | radius error | worst radius | worst area | 5 |
| 19 | compactness error | radius error | worst concavity | perimeter error | concave points error | 1 |

Refit 9 recovered the set in a different order. Refit 19 retained only `radius error`. Their Jaccard values were 1 and 1/9, respectively. Equal AUROC does not require identical predictions or even identical pairs of correctly ordered cases.

![Mean absolute log-odds contributions for the twelve leading reference features](figures/importance.png)

**Figure 2.** Rows follow the 12 largest reference scores. Diamonds mark the fitted reference, dots mark refit means and horizontal segments span empirical refit percentiles in log-odds units. The segments describe refitting variation. Their overlap provides no test of equal importance.

![Percentage of refits selecting each of the twelve most frequent top-five features](figures/frequency.png)

**Figure 3.** Bars order features by top-five inclusion frequency. Dark bars indicate reference membership. In reference order the [selection frequencies](tables/pilot.csv) were 79% for `worst texture`, 83% for `radius error`, 55% for `worst radius`, 54% for `worst area` and 58% for `worst concave points`. The [training correlation](../results/biomedical/original_pairs.json) of `worst radius` with `worst perimeter` was 0.9935, yet the latter appeared only 13 times. Correlation alone cannot identify why a particular refit changed its list.

### 8.2 Model and method comparisons

Each row summarizes 20 refits. The last three columns give **mean top-five Jaccard (number of exact recoveries out of 20)**. Each method compares with its own reference. AUROC and log loss are shared across methods for the same predictors. The [complete table](tables/biomedical.csv) includes the other cutoffs and full rank statistics.

| Condition | Model | AUROC | Log loss | Shapley | Permutation | Marginal SAGE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Logistic | 0.996782 | 0.075216 | 0.462103 (1) | 0.560119 (2) | 0.588095 (1) |
| Original | Forest | 0.992589 | 0.118423 | 0.816667 (9) | 0.916667 (15) | 0.866667 (12) |
| Original | XGBoost | 0.992427 | 0.114146 | 0.560119 (2) | 0.449405 (0) | 0.592857 (2) |
| Subsample | Logistic | 0.996101 | 0.085631 | 0.479960 (1) | 0.531548 (1) | 0.597619 (3) |
| Subsample | Forest | 0.991247 | 0.133301 | 0.850000 (11) | 0.883333 (13) | 0.883333 (13) |
| Subsample | XGBoost | 0.987935 | 0.142528 | 0.541071 (3) | 0.493651 (2) | 0.588690 (3) |
| Injected | Logistic | 0.996918 | 0.073938 | 0.453175 (1) | 0.539286 (2) | 0.520833 (0) |
| Injected | Forest | 0.992285 | 0.119054 | 0.866667 (12) | 0.900000 (14) | 0.866667 (12) |
| Injected | XGBoost | 0.992201 | 0.114932 | 0.455357 (0) | 0.473214 (0) | 0.572024 (2) |

Under the original design, logistic regression had the highest mean discrimination and the forest had the greatest top-five overlap for all three methods. For XGBoost, permutation importance never recovered its reference set in 20 refits. Shapley and marginal SAGE each recovered their own reference set twice on those same fits. The relative stability of these models depends on the chosen metric and configuration.

The smaller subset raised mean Shapley overlap for logistic regression and the forest but lowered it for XGBoost. In the injected condition XGBoost Shapley overlap fell to 0.455357. The [proxy rows](tables/features.csv) show nonzero reference Shapley scores in all three models but no top-five selection in their refits. Logistic SAGE selected the proxy once. Adding a competitor can change a ranking even when the competitor rarely enters the shortlist.

![Nine by nine matrix of Spearman correlations between reference feature rankings](figures/rank_matrix.png)

**Figure 4.** The [matrix](tables/rank_correlations.csv) correlates nine reference score vectors across the 30 features, all evaluated on the same 143 original cases. In the [method-pair table](tables/method_pairs.csv), Shapley versus permutation Spearman was 0.930 for logistic regression and 0.695 for XGBoost. Both comparisons had top-five Jaccard 0.667. The full ordering distinguishes agreements that a cutoff alone misses.

### 8.3 Attribution sampling with the fitted function held fixed

Each row averages five [fixed-fit controls](tables/fixed_fit.csv) relative to seed 901. Only the attribution seed varies.

| Model | Method | Mean Spearman | Mean top-five Jaccard | Exact sets |
| --- | --- | ---: | ---: | ---: |
| Logistic | Permutation | 0.967430 | 0.933333 | 4/5 |
| Logistic | Marginal SAGE | 0.995017 | 0.733333 | 1/5 |
| Forest | Permutation | 0.993059 | 1.000000 | 5/5 |
| Forest | Marginal SAGE | 0.993593 | 1.000000 | 5/5 |
| XGBoost | Permutation | 0.901492 | 0.733333 | 1/5 |
| XGBoost | Marginal SAGE | 0.991539 | 1.000000 | 5/5 |

For logistic SAGE, mean Spearman reached 0.995017 but only one seed recovered all five features. Small movements near the cutoff can matter to selection with little effect on a correlation across 30 ranks. Five seeds with a common donor set cannot measure donor uncertainty or the full distribution of numerical error.

### 8.4 Proxy credit, training size and an omitted interaction

At $n=200$ without interaction, mean reference proxy attribution moved from 0.128639 at $\rho=0$ to 0.109793 at 0.3, then to 0.164788 at 0.6 and 0.263106 at 0.9. It more than doubled between the endpoints but did not increase monotonically. Mean refit AUROC moved from 0.814469 to 0.814086. The [simulation table](tables/simulation.csv) gives endpoint proxy MCSEs of 0.009582 and 0.019390.

![Mean proxy importance against correlation, stratified by training size and interaction](figures/proxy.png)

**Figure 5.** Lines connect mean reference-fit proxy scores in log-odds units at the four correlations. Panels separate the two generating equations. Whiskers here and in Figure 6 show ±2 dataset-level MCSEs for the setting means. They quantify simulation precision.

The following [setting summaries](../results/simulation/settings.csv) use $\rho=0.9$. $X_1$, proxy and noise are mean reference magnitudes, with noise averaged over eight coordinates. AUROC, Spearman and exact set recovery average within dataset over refits first.

| Training n | γ | AUROC | X₁ | Proxy | Noise | Spearman | Exact 3 | Exact 5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 0 | 0.814086 | 1.028473 | 0.263106 | 0.118267 | 0.716776 | 67.3% | 17.9% |
| 500 | 0 | 0.835977 | 1.082282 | 0.145540 | 0.071087 | 0.725762 | 94.8% | 18.5% |
| 1000 | 0 | 0.840322 | 1.064400 | 0.122656 | 0.050928 | 0.731930 | 99.4% | 20.6% |
| 200 | 1.2 | 0.766258 | 0.805334 | 0.217742 | 0.105540 | 0.682126 | 56.6% | 15.0% |
| 500 | 1.2 | 0.792311 | 0.855850 | 0.141784 | 0.070600 | 0.728930 | 91.7% | 17.7% |
| 1000 | 1.2 | 0.797159 | 0.837190 | 0.108045 | 0.047415 | 0.728657 | 97.7% | 18.2% |

Without interaction, the proxy mean fell to 0.122656 at $n=1000$. Top-three recovery increased from 67.3% to 99.4%, while top-five recovery rose from 17.9% to 20.6%. There are only three direct signals. A list of five must also include other coordinates. As noise magnitudes shrink, the gaps separating them can remain small enough for refitting to reorder them.

Across all 12 comparisons at fixed size and correlation, the interaction arm had lower mean refit AUROC and lower reference $X_1$ magnitude. Spearman moved in both directions. At $\rho=0.9$, it fell at $n=200$ and rose at $n=500$. The change in the outcome equation changes the prediction problem itself. These contrasts cannot isolate the cost of excluding the interaction from a fitted model.

![Mean refit Spearman versus training size in the two interaction arms](figures/sample_size.png)

**Figure 6.** The vertical axis covers a narrow range of mean Spearman correlations. Each [independent dataset](../results/simulation/datasets.csv) contributes one mean, with equal weight. At $n=200$, $\rho=0.9$ and $\gamma=0$, the mean within-dataset AUROC SD was 0.01446, the SD of dataset mean AUROCs was 0.02282 and their mean had MCSE 0.00228.

### 8.5 Conditional credit without functional use

![Feature 2 attribution versus correlation for conditional and interventional games](figures/analytical.png)

**Figure 7.** For the fixed function $f(x)=x_1$, the conditional mean absolute credit for $X_2$ increases with $|\rho|$. At $\rho=0.9$ the [Monte Carlo estimate](../results/analytical/run.json) was 0.359946 (sample MCSE 0.000608) versus theory 0.359048. Interventional credit was exactly zero throughout.

At $\rho=-0.9$ the absolute feature-2 discrepancy reached its maximum of 1.540 sample MCSEs among nonzero correlations. At zero the statistic is undefined because its denominator vanishes. In the separate feature-1 check at −0.9, the conditional estimate was 0.502652 versus 0.499873, a difference of **3.290 population MCSEs**. We retain this draw and the original seed. The formulas follow from the coalition values independently of the simulation.

### 8.6 Computational cost

![Mean method time per original biomedical refit in milliseconds on a logarithmic scale](figures/runtime.png)

**Figure 8.** Points show mean attribution time per original-condition refit on a logarithmic millisecond axis. The table converts the [archived means](tables/biomedical.csv) from seconds to milliseconds and separates fitting plus evaluation prediction from attribution.

| Model | Fit and predict | Shapley | Permutation | Marginal SAGE |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 1.954 | 0.272 | 6.978 | 44.253 |
| Forest | 55.812 | 44.692 | 40.075 | 448.798 |
| XGBoost | 41.408 | 30.953 | 42.142 | 289.391 |

These measurements used macOS 15.0 arm64, Python 3.12.4, scikit-learn 1.7.2, SHAP 0.49.1 and XGBoost 3.0.5 with one numerical thread. The [biomedical runner](../results/biomedical/run.json) took 64.64 s across all conditions including controls. On the same platform, [simulation](../results/simulation/run.json) took 24.39 s wall time with four workers and 90.32 s summed over dataset tasks. The [Stage 9.1 local replay](https://github.com/allen6711/stat-xai/pull/7) took 87.01 s for all studies, reporting and comparison. These clocks cover different work and cannot establish cross-platform speedups.

## 9. Discussion

A researcher choosing five measurements faces a different decision from one using a model to order cases. The tied-AUROC refits illustrate the distinction on exactly the same evaluation cohort. Even when aggregate discrimination agrees, the selected variables may barely overlap. This is a counterexample to a guarantee of stability. It establishes no statistical independence between the metrics.

Three mechanisms help interpret the results. First, refitting can redistribute coefficients among correlated inputs. The simulation shows how a finite-sample fitted model can assign a nonzero weight to a proxy omitted by the generating equation. Second, at a fixed fit, Monte Carlo fluctuations in loss allocations can move a feature past a cutoff. Third, the attribution target can change. In the analytical example the conditional game rewards information that one coordinate provides about another. This explains why functional nonuse need not preclude conditional credit. It cannot by itself explain the earlier variation within a single interventional game.

Reporting feature magnitudes alongside frequencies makes these distinctions visible. A weak coordinate can repeatedly change rank among other weak coordinates, while high inclusion frequency alone provides little evidence of causal relevance. For a shortlist, inspect competitors near the boundary as well as whole-vector agreement. For future work, prespecified group scores could address exchangeable measurements. Outer-cohort and background resampling, population coverage studies and broader nonlinear designs would address different questions.

## 10. Limitations

The WDBC comparisons condition on one split, fixed evaluation cases, fixed backgrounds, fixed learner settings and common random seeds. The bootstrap changes training composition. The fixed-fit controls vary only selected attribution draws. Evaluation-cohort and donor-sampling uncertainty remain unmeasured. The paired study uses only 20 refits per model and condition, one smaller subset and one proxy realization. Size and subset composition change together.

The Gaussian study examines a narrow family with a single fitted model class. The fixed-function benchmark isolates a definition. The experiments supply no evidence of causal identification, validated confidence coverage, clinical utility or external performance. [Detailed limitations](../docs/limitations.md) include finite computation budgets, historical provenance and software dependence.

## 11. Reproducibility

Use a full Git checkout and a fresh output path. The [project](../pyproject.toml) supports Python ≥3.12 and <3.13. The tested environment used CPython 3.12.4, uv 0.11.32 and the [locked dependencies](../uv.lock). The [launcher](../src/statxai/runtime.py) probes XGBoost before starting a study. The tested Macs used scikit-learn's bundled OpenMP runtime. Ubuntu had GNU OpenMP.

```sh
make install
make check
make verify-integrity
make verify-replay OUT=scratch/full-reproduction
```

The release-preparation suite has **289 tests**. Run `make test-strict` to treat warnings as errors and `make build` for distributions. The tests exercise focused examples and failure cases. The full replay separately retrains the models, starts with zero cached simulation tasks and renders both archived and fresh inputs. [Integrity verification](../src/statxai/integrity.py) checks 18 archives, the seven tables and eight PNG/SVG pairs against the [manifest](manifest.json). It checks 41 historical source hashes against the [recorded revisions](../docs/validation.md#integrity-and-provenance). The pilot has eight source hashes but no recorded Git revision. Its complete historical source cannot be certified.

### 11.1 Cross-platform observation

The [first Stage 9 run](https://github.com/allen6711/stat-xai/actions/runs/49673546915) exposed differences under strict comparison on both hosts. The [next run](https://github.com/allen6711/stat-xai/actions/runs/49676407571) distinguished small biomedical logistic and correlation changes from changes to forest rankings. At Stage 9.1, [standard validation](https://github.com/allen6711/stat-xai/actions/runs/49681125702) passed both software jobs and hosted macOS portable replay. The separate [Ubuntu strict diagnostic](https://github.com/allen6711/stat-xai/actions/runs/49681125826) completed the experiments and **failed scientific comparison**.

| [Stage 9.1 evidence](https://github.com/allen6711/stat-xai/pull/7) | Exact fields | Within tolerance | Rejected | Changed rankings |
| --- | ---: | ---: | ---: | ---: |
| Local macOS 15.0 arm64, strict | 219,378 | 0 | 0 | 0 |
| Hosted macOS 15.8.3 arm64, portable | 213,655 | 5,723 | 0 | 0 |
| Ubuntu 24.04 x86_64, strict | 188,810 | 0 | 30,568 | 9 |

These counts mix identifiers, scientific measurements and derived summaries. Their exact-match fraction cannot quantify overall scientific validity. The [portable policy](../docs/reproducibility.md#strict-comparison-policy) permits small discrepancies only in specified finite continuous values. Changes in order, ties or top-k membership fail either mode. Timing and rendering bytes are assessed separately. With historical inputs, all scientific table values agreed across platforms, but the eight Ubuntu PNGs differed in bytes.

[Forest diagnostics](../docs/reproducibility.md#stage-9-comparison-and-forest-diagnostics) found identical input hashes and tree seeds. One tree in each of four fits chose between splits with mathematically equal weighted Gini criteria that partitioned different observations. The first differing tree/node pairs were 53/8 in original reference 0, 54/5 in original refit 6, 16/2 in injected refit 11 and 8/5 in injected refit 18 (zero-based). Nine of 698 complete rankings changed, while all 2,094 top-3, top-5 and top-10 memberships agreed. The largest absolute discrepancy was 0.017204 in permutation versus SAGE Kendall tau-b in injected refit 18.

The native cause of the different choices remains unresolved. This observation arose during validation of these particular configurations and environments, outside the primary study design. See the [reproduction guide](../docs/reproducibility.md) for the two workflows and artifact retrieval.

### 11.2 Provenance and assistance

This repository reproduces and extends an earlier StatXAI implementation (historical repository identifier `allen6711/statxai`, baseline commit `7d56526631f28fcd5c6a5e9e9ca1f57c3247bdf2`, December 14, 2026 UTC). The earlier protocols, implementation, report structure and known numerical results informed development. Agreement with those targets is a reproduction check, not independent confirmation or evidence of prospective study design. The current numerical results and timings come from the archives and validation runs included here. The reproduction commands operate on this repository without access to the earlier repository; verification against that earlier baseline requires retaining its source and archived outputs. OpenAI Codex assisted with implementation, execution, literature checks, numerical review and writing. Automated checks establish neither individual authorship nor independent scientific review.

## 12. References

1. Scott M. Lundberg and Su-In Lee (2017). [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). *Advances in Neural Information Processing Systems* 30.
2. Ian Covert, Scott M. Lundberg and Su-In Lee (2020). [Understanding Global Feature Contributions With Additive Importance Measures](https://proceedings.neurips.cc/paper/2020/hash/c7bf0b7c1a86d5eb3be2c722cf2cf746-Abstract.html). *Advances in Neural Information Processing Systems* 33.
3. Hugh Chen, Joseph D. Janizek, Scott Lundberg and Su-In Lee (2020). [True to the Model or True to the Data?](https://arxiv.org/abs/2006.16234). arXiv:2006.16234, preprint.
4. Brian Williamson and Jean Feng (2020). [Efficient nonparametric statistical inference on population feature importance using Shapley values](https://proceedings.mlr.press/v119/williamson20a.html). *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119, 10282–10291.
5. W. Wolberg, O. Mangasarian, N. Street and W. Street (1993). [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). UCI Machine Learning Repository, dataset. [DOI 10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).
