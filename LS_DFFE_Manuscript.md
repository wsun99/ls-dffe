# Latent-Space Dynamic Fuzzy Function Estimation: Interpretable, Reliability-Aware Case-Based Regression in High Dimensions

**Author:** Weiping Sun, Sunkee Systems (weiping.sun@sunkee-sys.com)

**Preprint:** Zenodo, 2026, DOI [10.5281/zenodo.24789298](https://doi.org/10.5281/zenodo.24789298)

---

## Abstract

In many scientific and safety-critical applications, a regression model must not only predict accurately but also show *why* it made a prediction and *when* it should not be trusted. Black-box regressors such as deep networks and gradient-boosted trees provide neither directly. The Dynamic Fuzzy-Reasoning-Based Function Estimator (DFFE) of Sun and Davidson (1996) offers both by design: it constructs local `IF–THEN` rules on the fly from the *closeness* and *parallelism* of neighboring observations, so every estimate is traceable to real cases. However, its geometric preconditions degrade in high-dimensional input spaces, and its exhaustive neighbor search scales as $\mathcal{O}(N)$. We present the **Latent-Space DFFE (LS-DFFE)**, which keeps DFFE's transparent case-based reasoning and makes it practical on modern high-dimensional data. LS-DFFE (1) evaluates the rules in a low-dimensional latent space learned by a **secant-consistent encoder** with a supervised linear readout, where vector parallelism remains meaningful; (2) retrieves neighbors with **Hierarchical Navigable Small World (HNSW)** indexing in $\mathcal{O}(\log N)$ time; and (3) derives a bounded **Geometric Reliability Index** $\rho(\mathbf{x}^*) \in [0, 1]$ from rule firing strength and inter-rule consensus, without any auxiliary uncertainty model. Because each prediction *is* the weighted combination of its rules, the resulting explanation is exact rather than a post-hoc approximation, and each rule refers to identifiable source records. We position LS-DFFE not as a universally more accurate regressor but as an interpretable, reliability-aware alternative whose accuracy is competitive with established black-box models. On three benchmarks of $50$ to $384$ dimensions, evaluated over five seeds against $k$NN, gradient-boosted trees, MC-Dropout networks and Gaussian Processes, LS-DFFE attains the lowest error on 384-dimensional CT slice localization, is within $6\%$ of the best model on superconductor critical-temperature prediction, and is second only to the MC-Dropout network on Friedman-50D. Its reliability index gives the best risk-coverage calibration on CT slice localization and matches the MC-Dropout network on superconductor prediction, detects held-out feature clusters with AUROC between $0.69$ and $0.96$, and is predictive of error: the least reliable fifth of superconductivity predictions has $3$–$4\times$ the error of the most reliable fifth. A case study on superconductors shows that explanations resolve to a handful of real materials, for example a cobalt-doped iron arsenide predicted by interpolation along its own doping series. Inference takes under $0.05$ ms per query. Target-boundary extrapolation remains a limitation: there, smooth global models are more accurate.

**Keywords:** Dynamic Fuzzy Reasoning; Case-Based Reasoning; Interpretable Regression; Explainable AI; Epistemic Uncertainty; Latent Representation Learning; Vector Search; Neuro-Symbolic Systems.

---

## 1. Introduction

Continuous function estimation from scattered, noisy, or non-uniformly sampled observations remains a foundational problem across scientific modeling, industrial control, and medical diagnostics. Over the past decade, parametric deep neural networks and gradient-boosted decision trees have achieved remarkable predictive accuracy on large datasets. However, their widespread adoption in safety-critical domains is increasingly constrained by two persistent limitations: **opacity** and **uncalibrated overconfidence**. Parametric models compress historical observations into millions of abstract weights or axis-aligned splits, discarding direct traceability to empirical evidence. Consequently, when queried in sparse regions or outside the training distribution, modern neural regressors frequently produce crisp, confident-looking point estimates without warning the user of epistemic uncertainty or blind extrapolation [12].

Long before the current resurgence of retrieval-augmented and case-based artificial intelligence [13, 16], Sun and Davidson [1] introduced the **Dynamic Fuzzy-Reasoning-Based Function Estimator (DFFE)** to address the rigidity of static fuzzy rule bases and parametric curve fitting. Rather than pre-compiling a global rule table or assuming an underlying functional form, DFFE treats historical observations as a live *case base*. For each unseen query point, a *Dynamic Knowledge Base Creator* retrieves nearby observations and constructs local `IF–THEN` reasoning rules on the fly based on two intuitive geometric preconditions: **closeness** (spatial proximity among query and neighbor points) and **parallelism** (directional alignment between the query displacement vector and secant vectors connecting pairs of neighbors). By evaluating partial geometric satisfaction via fuzzy membership functions, DFFE seamlessly unifies local interpolation and directional extrapolation while providing an explicit *Explanation Mechanism* grounded in real data points.

Despite the soundness of its core reasoning loop, the 1996 formulation of DFFE was constrained by the computational tools of its era:

1. **Curse of Dimensionality:** Measuring raw Euclidean closeness and vector angles directly in high-dimensional input spaces ($D \gg 10$) breaks down as pairwise distances concentrate and irrelevant features distort directional alignment.
2. **Query-Time Search Complexity:** Locating relevant neighbor sets via exhaustive linear scans incurs $\mathcal{O}(N)$ complexity per query, creating bottlenecks on modern large-scale repositories.
3. **Informal Reliability Quantification:** While DFFE's fuzzy truth values naturally reflect local geometric support, its original explanation mechanism lacked a formalized, bounded epistemic confidence metric comparable to modern uncertainty quantification benchmarks.

Interestingly, the modern AI community has converged back toward DFFE's foundational philosophy—retrieving real neighboring instances at inference time to ground predictions and calibrate uncertainty—under paradigms such as retrieval-augmented models and deep $k$-nearest neighbor reasoning [14, 15]. This convergence creates an opportune moment to modernize DFFE by pairing its transparent geometric fuzzy engine with contemporary representation learning and graph-based vector indexing.

In this paper, we present the **Latent-Space Dynamic Fuzzy-Reasoning-Based Function Estimator (LS-DFFE)**. Our goal is not a regressor that is more accurate than every black-box model on every dataset, but an interpretable, reliability-aware alternative that keeps DFFE's transparent case-based reasoning while remaining competitive in accuracy on high-dimensional data. Our contributions are:

* **Case-based reasoning in a learned latent space:** We evaluate DFFE's closeness and parallelism preconditions in a low-dimensional latent space produced by an encoder with a supervised linear readout and a local *secant-consistency loss*, designed so that straight displacement vectors correspond locally to linear changes in the target. This restores the geometric meaning of DFFE's rules on inputs with up to $384$ dimensions.
* **Scalable dynamic rule generation:** By indexing encoded cases in a Hierarchical Navigable Small World (HNSW) graph [17], weighting rules by query-to-anchor closeness and directional parallelism, and pruning ill-conditioned short-baseline neighbor pairs, LS-DFFE retrieves neighbors in $\mathcal{O}(\log N)$ time and answers a query in under $0.05$ ms.
* **A geometric reliability index:** We turn DFFE's fuzzy firing strengths into a bounded confidence score $\rho(\mathbf{x}^*) \in [0, 1]$ that combines *geometric support* and *inter-rule consensus*. It requires no auxiliary uncertainty model, flags out-of-distribution queries, and is predictive of the actual error.
* **Faithful, case-grounded explanations:** Each prediction is exactly the weighted combination of its active rules, and each rule refers to identifiable source records. We quantify how explanations concentrate on a few real cases and illustrate them on superconductor critical-temperature prediction, where they resolve to named materials and their measured temperatures.
* **A careful empirical comparison:** Against $k$NN, gradient-boosted trees, MC-Dropout networks and Gaussian Processes on three benchmarks of $50$ to $384$ dimensions, LS-DFFE is the most accurate on the highest-dimensional benchmark, competitive on the others, and the best or jointly best calibrated on both real-world datasets. The protocol scores OOD detection on held-out points, reports interpolation and extrapolation errors on one scale, and removes duplicate inputs that would otherwise leak between training and test splits.

---

## 2. Related Work

### 2.1 Dynamic and Case-Based Fuzzy Function Estimation

Classical Takagi–Sugeno–Kang (TSK) [2] and Mamdani fuzzy inference systems rely on static rule bases partitioned prior to inference, suffering from exponential rule explosion as input dimensionality grows. To overcome static partitioning, Sun and Davidson [1] proposed DFFE, shifting rule generation from offline training to online query-time synthesis over local neighborhoods. Subsequent studies demonstrated DFFE's effectiveness in scattered spatial interpolation and environmental modeling, employing genetic algorithms to optimize exponential decay parameters for closeness and parallelism [3, 4]. However, these extensions remained restricted to low-dimensional coordinate spaces ($D \le 3$) and brute-force neighbor searches. LS-DFFE preserves the exact multi-neighbor directional inference mechanism of Sun and Davidson [1] while generalizing it to high-dimensional manifolds via learned latent representations and graph-based vector indexing.

### 2.2 Non-Parametric Regression and Deep Kernel Learning

Classical non-parametric estimators—including $k$-Nearest Neighbors ($k$NN), Local Linear Regression [5], and Gaussian Processes (GPs) [6]—share DFFE's reliance on local similarity. While GPs offer principled Bayesian uncertainty estimates, exact GP inference scales at $\mathcal{O}(N^3)$ in training and $\mathcal{O}(N^2)$ in memory, restricting direct application on large datasets without sparse approximations. Deep Kernel Learning (DKL) [7] addresses high dimensionality by feeding neural network features into a GP kernel, yet sacrifices direct rule-level interpretability and remains sensitive to kernel misspecification during boundary extrapolation. In contrast, LS-DFFE replaces global matrix inversion with local pairwise secant projections in latent space, yielding $\mathcal{O}(\log N)$ retrieval and explicit instance-level explanations.

### 2.3 Uncertainty Quantification and Retrieval-Grounded AI

Quantifying epistemic uncertainty—distinguishing what a model knows from regions lacking empirical evidence—is critical for trustworthy deployment. Popular deep learning approximations include Monte Carlo Dropout [8], Deep Ensembles [9], and Deep Evidential Regression [10], alongside distribution-free Conformal Prediction [11]. Despite strong in-distribution calibration, purely parametric neural models can exhibit silent overconfidence when exposed to covariate shifts [12]. Recently, retrieval-augmented architectures [13] and deep $k$NN models [14, 15] have demonstrated that querying training neighbors at test time dramatically improves OOD detection and interpretability. LS-DFFE bridges this modern retrieval paradigm with classical fuzzy logic, deriving epistemic reliability directly from geometric closeness and directional rule consensus.

---

## 3. Methodology: Latent-Space DFFE

Figure 1 summarizes the method. Step 1 trains the secant-consistent encoder once and stores the encoded case base in an HNSW index (Sections 3.2–3.3). Step 2 runs per query: it retrieves the $K$ nearest cases, synthesizes and prunes the rules (Section 3.4), and returns the prediction together with the reliability index $\rho$ (Section 3.5) and the rule trace.

![LS-DFFE pipeline and the geometry of one rule](figures/fig1_schematic.svg)

**Figure 1:** (a) The two steps of LS-DFFE. (b) One rule $R_{ij}$ in the latent space. The query deviation $\mathbf{v}_i^*$ is projected onto the secant $\mathbf{v}_{ij}$ from the anchor $\mathbf{z}_{(i)}$ to the direction case $\mathbf{z}_{(j)}$; the position $t$ of the projection gives the consequent $\tilde{y}^*_{ij}$, which interpolates for $0 \le t \le 1$ and extrapolates along the dashed line otherwise. The rule fires strongly when the query is close to the anchor and $\mathbf{v}_i^*$ is nearly parallel to $\mathbf{v}_{ij}$ (small $\theta$).

### 3.1 Problem Formulation

Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ denote a historical case base of $N$ observations, where $\mathbf{x}_i \in \mathbb{R}^D$ represents a high-dimensional input feature vector ($D \gg 1$) and $y_i \in \mathbb{R}$ represents the corresponding continuous target output. Prior to encoding, inputs and targets are z-score standardized using training-split statistics. Given an unseen query vector $\mathbf{x}^* \in \mathbb{R}^D$, the objective is threefold:

1. Estimate the unknown target value $\hat{y}^* \in \mathbb{R}$ via local interpolation or extrapolation.
2. Compute a bounded, interpretable **reliability score** $\rho(\mathbf{x}^*) \in [0, 1]$ quantifying epistemic confidence.
3. Return an auditable set of local reasoning rules grounded in historical cases.

### 3.2 Secant-Consistent Latent Representation Learning

In high-dimensional spaces ($D \gg 1$), Euclidean distances lose contrast and directional angles become degenerate. We introduce a parametric encoder $f_\theta: \mathbb{R}^D \to \mathbb{R}^d$ ($d \ll D$) augmented with a linear residual skip connection that maps raw inputs onto a compact latent manifold $\mathbf{z}_i = f_\theta(\mathbf{x}_i)$.

For DFFE's geometric preconditions—*closeness* and *parallelism*—to remain valid in $\mathbb{R}^d$, straight secant vectors between nearby points in latent space must correspond locally to linear gradients in the target variable $y$. We train $f_\theta$ jointly with an auxiliary decoder $g_\phi: \mathbb{R}^d \to \mathbb{R}^D$ and a supervised linear readout head $h_\psi(\mathbf{z}) = \mathbf{w}^\top \mathbf{z} + b_0$ by minimizing a composite objective:

$$\mathcal{L}(\theta, \phi, \psi) = \lambda_{\text{rec}}\mathcal{L}_{\text{rec}} + \lambda_{\text{sup}}\mathcal{L}_{\text{sup}} + \lambda_{\text{sec}}\mathcal{L}_{\text{sec}}$$

where:

* **Reconstruction Loss ($\mathcal{L}_{\text{rec}}$):** Preserves input manifold topology across the bottleneck:

$$\mathcal{L}_{\text{rec}} = \frac{1}{B} \sum_{i=1}^{B} \left\| \mathbf{x}_i - g_\phi(f_\theta(\mathbf{x}_i)) \right\|_2^2$$

* **Supervised Linear Alignment Loss ($\mathcal{L}_{\text{sup}}$):** Aligns latent coordinates with global linear target gradients so that encoder capacity is focused on target-predictive directions:

$$\mathcal{L}_{\text{sup}} = \frac{1}{B} \sum_{i=1}^{B} \left( y_i - h_\psi(f_\theta(\mathbf{x}_i)) \right)^2$$

* **Secant-Consistency Regularizer ($\mathcal{L}_{\text{sec}}$):** Enforces local directional linearity across sampled triplets $(\mathbf{x}_i, \mathbf{x}_j, \mathbf{x}_k)$ within a local neighborhood $\mathcal{N}_\epsilon$:

$$\mathcal{L}_{\text{sec}} = \sum_{(i,j,k) \in \mathcal{N}_\epsilon} \left\| \frac{y_k - y_i}{\|\mathbf{z}_k - \mathbf{z}_i\|_2 + \delta} - \frac{y_j - y_i}{\|\mathbf{z}_j - \mathbf{z}_i\|_2 + \delta} \cos(\theta_{ijk}) \right\|_2^2$$

where $\theta_{ijk}$ is the angle between latent displacement vectors $(\mathbf{z}_k - \mathbf{z}_i)$ and $(\mathbf{z}_j - \mathbf{z}_i)$, and $\delta > 0$ is a small numerical stability constant. Once trained, all historical cases are projected into the standardized latent case base $\mathcal{Z} = \{(\mathbf{z}_i, y_i)\}_{i=1}^N$.

### 3.3 Sub-Linear Vector Indexing and Neighborhood Retrieval

To eliminate the $\mathcal{O}(N)$ linear scan bottleneck of the 1996 formulation, $\mathcal{Z}$ is indexed into a **Hierarchical Navigable Small World (HNSW)** graph $\mathcal{G}_{\text{HNSW}}$ [17]. At inference time, an unseen query $\mathbf{x}^*$ is encoded into $\mathbf{z}^* = f_\theta(\mathbf{x}^*)$. Querying $\mathcal{G}_{\text{HNSW}}$ retrieves the $K$ nearest latent neighbors $\mathcal{N}_K(\mathbf{z}^*) = \{(\mathbf{z}_{(1)}, y_{(1)}), \dots, (\mathbf{z}_{(K)}, y_{(K)})\}$ ordered by increasing Euclidean distance in $\mathcal{O}(\log N)$ time. Alongside each latent vector and target, the case base stores the identifier of the source record (for example a database key), so every retrieved neighbor, and hence every rule, can be traced back to an original observation in its native units. If $\|\mathbf{z}^* - \mathbf{z}_{(1)}\|_2 = 0$, the query coincides with one or more stored cases $\mathcal{E} = \{(i) : \|\mathbf{z}^* - \mathbf{z}_{(i)}\|_2 = 0\}$, and the system returns their mean target $\hat{y}^* = \bar{y}_{\mathcal{E}}$ without rule synthesis. Support is then maximal, and reliability reduces to the consensus term of Section 3.5, $\rho(\mathbf{x}^*) = \exp(-\gamma\, s_{\mathcal{E}} / \sigma_y)$, where $s_{\mathcal{E}}$ is the standard deviation of the matching targets: a unique match gives $\rho = 1$, while conflicting records of the same input lower it.

### 3.4 Dynamic Fuzzy Rule Generation in Latent Space

Following Sun and Davidson [1], the **Dynamic Knowledge Base Creator** constructs local reasoning rules on the fly from ordered pairs of retrieved neighbors $(\mathbf{z}_{(i)}, \mathbf{z}_{(j)}) \in \mathcal{N}_K(\mathbf{z}^*) \times \mathcal{N}_K(\mathbf{z}^*)$ with $i \neq j$.

#### 3.4.1 Latent Deviation Vectors and Secant Projection

For each neighbor pair $(i, j)$, we define the **base neighbor vector** $\mathbf{v}_{ij}$ and the **query deviation vector** $\mathbf{v}_{i}^*$ originating from anchor neighbor $\mathbf{z}_{(i)}$:

$$\mathbf{v}_{ij} = \mathbf{z}_{(j)} - \mathbf{z}_{(i)}, \qquad \mathbf{v}_{i}^* = \mathbf{z}^* - \mathbf{z}_{(i)}$$

The empirical directional secant slope along $\mathbf{v}_{ij}$ is $s_{ij} = (y_{(j)} - y_{(i)}) / (\|\mathbf{v}_{ij}\|_2 + \delta)$. Neighbor pair $(i, j)$ projects a candidate target estimate $\tilde{y}_{ij}^*$ for query $\mathbf{z}^*$ via signed scalar projection along $\mathbf{v}_{ij}$:

$$\tilde{y}_{ij}^* = y_{(i)} + s_{ij} \left( \frac{\mathbf{v}_{i}^* \cdot \mathbf{v}_{ij}}{\|\mathbf{v}_{ij}\|_2 + \delta} \right)$$

When the projection ratio $r_{ij} = (\mathbf{v}_{i}^* \cdot \mathbf{v}_{ij}) / \|\mathbf{v}_{ij}\|_2^2$ satisfies $0 \le r_{ij} \le 1$, $\tilde{y}_{ij}^*$ performs **local interpolation** between $y_{(i)}$ and $y_{(j)}$; when $r_{ij} > 1$ or $r_{ij} < 0$, it performs **directional extrapolation** along the local gradient (clamped to $[-1.5, 2.5]$ to prevent extreme boundary overshoot).

#### 3.4.2 Fuzzy Geometric Preconditions

Each dynamic rule $R_{ij}$ takes the linguistic form:

> **IF** $\mathbf{z}^*$ is *close* to $\mathbf{z}_{(i)}$ **AND** $\mathbf{v}_{i}^*$ is *parallel* to $\mathbf{v}_{ij}$, **THEN** $\hat{y}^* \approx \tilde{y}_{ij}^*$.

Let $\bar{d}_K = \frac{1}{K}\sum_{m=1}^K \|\mathbf{z}_{(m)} - \mathbf{z}_{(1)}\|_2$ denote the local neighborhood scale. The two geometric membership functions are evaluated as:

$$\begin{aligned}
\mu_{\text{close}}^*(i) &= \exp\left( -b \cdot \frac{\|\mathbf{v}_{i}^*\|_2}{\bar{d}_K} \right) \\
\mu_{\text{par}}(i, j) &= \exp\left( -a \cdot \left(1 - \frac{|\mathbf{v}_{i}^* \cdot \mathbf{v}_{ij}|}{\|\mathbf{v}_{i}^*\|_2 \|\mathbf{v}_{ij}\|_2 + \delta}\right) \right)
\end{aligned}$$

where $a, b > 0$ control angular and distance decay rates. Using the absolute cosine similarity permits both forward ($\theta \approx 0^\circ$) and backward ($\theta \approx 180^\circ$) collinear extrapolation along the tangent line.

We deliberately omit a third, neighbor-to-anchor closeness precondition ("$\mathbf{z}_{(j)}$ is close to $\mathbf{z}_{(i)}$"). Such a term is independent of the query and favors short baselines $\|\mathbf{v}_{ij}\|_2$, whose secant slopes $s_{ij}$ are the most sensitive to target noise; in our ablation (Section 4.4) adding it degraded accuracy and calibration.

#### 3.4.3 Rule Pruning and Defuzzification

The rule firing strength $w_{ij}$ is computed via the algebraic product $t$-norm:

$$w_{ij} = \mu_{\text{close}}^*(i) \cdot \mu_{\text{par}}(i, j)$$

Self-pairs ($i = j$) are excluded, and ill-conditioned short-baseline pairs with $\|\mathbf{v}_{ij}\|_2 < 0.25\,\bar{d}_K$ are assigned $w_{ij} = 0$, since dividing target noise by a small baseline yields unstable secant slopes. To suppress $\mathcal{O}(K^2)$ combinatorial noise from nearly orthogonal pairs, we retain the top-$M$ active rules $\mathcal{R}_M$ ($M \ll K^2$) with highest firing strengths and compute the crisp point estimate via normalized weighted defuzzification:

$$\hat{y}^* = \frac{\sum_{(i,j) \in \mathcal{R}_M} w_{ij} \, \tilde{y}_{ij}^*}{\sum_{(i,j) \in \mathcal{R}_M} w_{ij} + \delta}$$

### 3.5 Formal Geometric Reliability Index

LS-DFFE derives an explicit epistemic confidence score $\rho(\mathbf{x}^*) \in [0, 1]$ directly from its dynamic rule base by combining **geometric support** $S(\mathbf{x}^*)$ and **inter-rule consensus** $C(\mathbf{x}^*)$:

$$\rho(\mathbf{x}^*) = \underbrace{\left( \frac{1}{M} \sum_{(i,j) \in \mathcal{R}_M} w_{ij} \right)}_{S(\mathbf{x}^*) \in [0, 1]} \cdot \underbrace{\exp\left( -\gamma \cdot \frac{\sigma_{\mathcal{R}}(\tilde{y}^*)}{\sigma_y + \delta} \right)}_{C(\mathbf{x}^*) \in (0, 1]}$$

where $\sigma_{\mathcal{R}}(\tilde{y}^*)$ is the $w_{ij}$-weighted standard deviation of candidate predictions $\{\tilde{y}_{ij}^*\}_{(i,j)\in\mathcal{R}_M}$, $\sigma_y$ is the global target standard deviation, and $\gamma > 0$ is a consensus sensitivity parameter. When $\mathbf{x}^*$ enters an out-of-distribution region, $\mu_{\text{close}}^* \to 0$ drives $S(\mathbf{x}^*) \to 0$; when local neighbor gradients conflict, elevated $\sigma_{\mathcal{R}}(\tilde{y}^*)$ drives $C(\mathbf{x}^*) \to 0$.

---

## 4. Experimental Evaluation

### 4.1 Datasets and Evaluation Regimes

We evaluate LS-DFFE across three high-dimensional regression benchmarks:

1. **Friedman-50D ($D = 50, N = 4{,}000$):** A 10-variable non-linear Friedman manifold [18] linearly projected into $50$ noisy dimensions.
2. **Superconductivity ($D = 81, N = 8{,}000$ subsampled from $15{,}164$ curated cases; $21{,}263$ raw records):** A physical-chemical UCI benchmark [19] predicting superconductor critical temperatures from $81$ atomic and thermal descriptors.
3. **CT Slice Localization ($D = 384, N = 8{,}000$ subsampled from $53{,}436$ curated cases; $53{,}500$ raw records):** A medical imaging UCI benchmark [20] predicting relative axial anatomical position from $384$ radial/angular histogram features.

**Data curation.** Before any split, rows with identical feature vectors are merged into a single case whose target is the mean of the merged records. This matters for Superconductivity, whose $81$ features are computed from the elemental composition: repeated measurements of one material yield identical inputs with different critical temperatures (for example, YBa$_2$Cu$_3$O$_7$ occurs $110$ times with $T_c$ between $30$ and $130$ K), and $351$ groups even contain different formulas that map to the same features. Left in place, such duplicates make the target ill-defined for every model and leak between training and test splits: without curation, $25\%$ of the Superconductivity test queries had an identical input in the training split. Curation reduces Superconductivity from $21{,}263$ to $15{,}164$ cases and CT Slice from $53{,}500$ to $53{,}436$ ($64$ duplicate pairs with equal targets); Friedman-50D has no duplicates. All methods use the same curated data. Chemical formulas for Superconductivity are taken from the row-aligned composition file of the original UCI release and are used only to describe cases in Section 4.5.

Each dataset is evaluated under three regimes: **(A) In-Distribution Interpolation** ($80/20$ split); **(B) Target-Boundary Extrapolation** (top $15\%$ of target values $y > P_{85}$ held out for testing); and **(C) Cluster-Holdout OOD Detection** ($k$-means with $k=6$ fitted single-threaded on the training split, so that the split is identical on every machine; one full cluster is removed from the case base). In regime (C) a single model is fitted on the retained clusters and scores two query sets: *in-distribution* queries are held-out test points assigned to the retained clusters (never part of the case base), and *out-of-distribution* queries are all train and test points assigned to the held-out cluster. Scoring held-out rather than training points is essential: case-based estimators trivially assign maximal reliability to points stored in their own case base, which would inflate OOD AUROC.

All inputs and targets are z-score standardized with training-split statistics before fitting. For reporting, predictions are mapped back to original target units and errors are normalized by a single reference scale $\sigma_{\text{ref}}$ per dataset and seed, the standard deviation of the regime-(A) training targets: $\text{RMSE}/\sigma_{\text{ref}}$ for both ID and extrapolation errors, and $\text{AURC}/\sigma_{\text{ref}}^2$ (AURC averages squared errors). Using one scale for both regimes makes ID and extrapolation errors directly comparable and makes errors comparable across datasets; the regime-(B) models are still trained on targets standardized with their own (truncated) training statistics. Results in original target units are given in Appendix A. Real-world datasets are subsampled once (fixed seed) to $N = 8{,}000$; each configuration is then repeated over five seeds (0–4) that control the train/test split, $k$-means initialization, and model initialization, and we report mean $\pm$ standard deviation.

### 4.2 Baselines and Metrics

We compare LS-DFFE against **$k$NN Regressor** ($K=12$), **HistGradientBoosting**, **MC-Dropout MLP** ($p=0.15$, $30$ stochastic forward passes) [8], and exact **Gaussian Process (GP)** regression [6] (RBF + white-noise kernel with marginal-likelihood hyperparameter fitting and target normalization, subsampled to $1{,}500$ training points due to $\mathcal{O}(N^3)$ scaling). Neural models (MC-Dropout and the LS-DFFE encoder) are trained with batch size $128$; the number of epochs is chosen per dataset and model by the same rule, the lowest validation RMSE over $\{20, 45, 80, 150, 250\}$ epochs on $20\%$ of the regime-A training data (Appendix B; the test split is never used). This gives $250$ epochs for MC-Dropout on all three datasets, and $250$ (Friedman-50D) or $45$ (Superconductivity, CT Slice) for the LS-DFFE encoder. LS-DFFE uses $d = \min(32, \max(20, \lfloor D/8 \rfloor))$, $K = 12$, $M = 15$, $a = 5.0$, $b = 1.5$, $\gamma = 2.0$, loss weights $\lambda_{\text{rec}} = 0.25$, $\lambda_{\text{sup}} = 1.0$, $\lambda_{\text{sec}} = 0.5$, AdamW ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$) with cosine annealing, and an HNSW index with $32$ links per node and $ef_{\text{construction}} = ef_{\text{search}} = 64$. Baselines without an intrinsic uncertainty signal ($k$NN, HistGradientBoosting) receive a constant reliability score and therefore an OOD AUROC of $0.5$ by construction. We report **ID RMSE ($\downarrow$)**, **ID $R^2$ ($\uparrow$)**, **Area Under the Risk-Coverage Curve (AURC $\downarrow$)** for uncertainty calibration, **Extrap RMSE ($\downarrow$)**, **OOD AUROC ($\uparrow$)**, and post-training **Inference Latency (ms/query)**.

### 4.3 Quantitative Results

**Table 1:** Quantitative comparison across three high-dimensional benchmarks (mean ± standard deviation over five seeds). ID and Extrap RMSE are normalized by the reference scale $\sigma_{\text{ref}}$ and AURC by $\sigma_{\text{ref}}^2$ (Section 4.1), so ID and extrapolation errors share one scale per dataset. Best mean per dataset is highlighted in **bold**. The regime (B) split is defined by a target percentile and does not depend on the seed; the small Extrap RMSE variance of the deterministic baselines comes only from $\sigma_{\text{ref}}$ varying slightly across seeds. Latency is post-training inference time per query, measured in batch.

| Dataset (Dims) | Model | ID RMSE $\downarrow$ | ID $R^2$ $\uparrow$ | AURC $\downarrow$ | Extrap RMSE $\downarrow$ | OOD AUROC $\uparrow$ | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Friedman-50D** ($D = 50$) | $k$NN Regressor | 0.4763 ± 0.0078 | 0.7770 ± 0.0109 | 0.2247 ± 0.0178 | 1.1499 ± 0.0063 | 0.5000 ± 0.0000 | 0.0100 ± 0.0001 |
|  | HistGradientBoosting | 0.3201 ± 0.0072 | 0.8993 ± 0.0057 | 0.1036 ± 0.0065 | 0.8207 ± 0.0045 | 0.5000 ± 0.0000 | 0.0015 ± 0.0000 |
|  | MC-Dropout MLP | **0.0763 ± 0.0027** | **0.9943 ± 0.0007** | **0.0036 ± 0.0001** | **0.3369 ± 0.0240** | 0.5745 ± 0.0246 | 0.2221 ± 0.0276 |
|  | Gaussian Process | 0.1544 ± 0.0065 | 0.9765 ± 0.0021 | 0.0118 ± 0.0013 | 0.3653 ± 0.0020 | **0.7728 ± 0.0244** | 0.0534 ± 0.0112 |
|  | **LS-DFFE (Ours)** | 0.1156 ± 0.0130 | 0.9867 ± 0.0032 | 0.0079 ± 0.0016 | 0.7340 ± 0.0116 | 0.6874 ± 0.0276 | 0.0458 ± 0.0031 |
| **Superconductivity** ($D = 81$) | $k$NN Regressor | 0.3572 ± 0.0084 | 0.8682 ± 0.0098 | 0.1198 ± 0.0127 | 1.2057 ± 0.0046 | 0.5000 ± 0.0000 | 0.0238 ± 0.0002 |
|  | HistGradientBoosting | **0.3232 ± 0.0060** | **0.8922 ± 0.0071** | 0.1021 ± 0.0118 | **1.1224 ± 0.0043** | 0.5000 ± 0.0000 | 0.0009 ± 0.0000 |
|  | MC-Dropout MLP | 0.3702 ± 0.0111 | 0.8584 ± 0.0119 | **0.0532 ± 0.0047** | 1.1497 ± 0.0361 | **0.9947 ± 0.0117** | 0.1550 ± 0.0091 |
|  | Gaussian Process | 0.4555 ± 0.0047 | 0.7860 ± 0.0101 | 0.3329 ± 0.0132 | 1.2113 ± 0.0046 | 0.9650 ± 0.0106 | 0.0550 ± 0.0092 |
|  | **LS-DFFE (Ours)** | 0.3422 ± 0.0059 | 0.8792 ± 0.0057 | 0.0535 ± 0.0033 | 1.1693 ± 0.0203 | 0.9087 ± 0.0057 | 0.0408 ± 0.0014 |
| **CT Slice** ($D = 384$) | $k$NN Regressor | 0.1863 ± 0.0304 | 0.9649 ± 0.0111 | 0.0321 ± 0.0137 | 1.6315 ± 0.0035 | 0.5000 ± 0.0000 | 0.0844 ± 0.0010 |
|  | HistGradientBoosting | 0.1578 ± 0.0126 | 0.9752 ± 0.0045 | 0.0248 ± 0.0035 | 1.9642 ± 0.0042 | 0.5000 ± 0.0000 | 0.0014 ± 0.0006 |
|  | MC-Dropout MLP | 0.0854 ± 0.0093 | 0.9927 ± 0.0016 | 0.0026 ± 0.0001 | 1.7841 ± 0.0232 | 0.9310 ± 0.0791 | 0.1474 ± 0.0133 |
|  | Gaussian Process | 0.2362 ± 0.0134 | 0.9446 ± 0.0070 | 0.0301 ± 0.0038 | **1.5869 ± 0.0034** | 0.8810 ± 0.1008 | 0.1229 ± 0.0039 |
|  | **LS-DFFE (Ours)** | **0.0497 ± 0.0234** | **0.9971 ± 0.0025** | **0.0007 ± 0.0012** | 1.8595 ± 0.0122 | **0.9593 ± 0.0164** | 0.0437 ± 0.0009 |

Table 1 shows that on the $384$-dimensional **CT Slice** manifold LS-DFFE achieves the lowest error ($\text{ID RMSE} = 0.0497$, $R^2 = 0.9971$), the best uncertainty calibration ($\text{AURC} = 0.0007$), and the highest OOD AUROC ($0.9593$), reducing ID RMSE relative to raw $k$NN by $3.7\times$, Gaussian Processes by $4.8\times$, and MC-Dropout MLP by $42\%$. On **Superconductivity**, HistGradientBoosting attains the lowest point error ($0.3232$), followed by LS-DFFE ($0.3422$), which improves on raw $k$NN ($0.3572$), MC-Dropout ($0.3702$) and the GP ($0.4555$); LS-DFFE and MC-Dropout are equally well calibrated ($\text{AURC} = 0.0535 \pm 0.0033$ and $0.0532 \pm 0.0047$, vs. $0.1021$ for HistGradientBoosting), and LS-DFFE's OOD AUROC of $0.9087$ is behind MC-Dropout ($0.9947$) and the GP ($0.9650$). On **Friedman-50D**, LS-DFFE ranks second in accuracy ($0.1156$), ahead of the GP ($0.1544$) but behind MC-Dropout ($0.0763$), and its calibration ranks the same way ($\text{AURC} = 0.0079$ vs. $0.0118$ for the GP and $0.0036$ for MC-Dropout); the GP yields the strongest OOD separation ($0.7728$ vs. $0.6874$ for LS-DFFE), while MC-Dropout drops to $0.5745$. Because both regimes share one scale, the cost of extrapolation can be read directly: for every model, Extrap RMSE is $2.4$–$37\times$ its ID RMSE, and it exceeds one reference standard deviation for all models on Superconductivity and CT Slice. Target-boundary extrapolation is LS-DFFE's main weakness: its first-order secant projection is outperformed by the smooth global models on Friedman-50D ($0.7340$ vs. $0.3369$ for MC-Dropout and $0.3653$ for the GP) and on CT Slice ($1.8595$ vs. $1.5869$ for the GP and $1.6315$ for $k$NN), while on Superconductivity it ranks third, close behind HistGradientBoosting and MC-Dropout ($1.1693$ vs. $1.1224$ and $1.1497$). Under the held-out protocol of Section 4.1 no method attains a perfect OOD AUROC on all three benchmarks.

Figure 2 shows where the calibration differences come from. A risk-coverage curve plots the error of the predictions a model is most confident about, as the share of predictions it answers grows; AURC is the area under it. Models without a reliability signal (kNN, HistGradientBoosting) answer in arbitrary order, so their curves are flat at their overall error. On **CT Slice**, LS-DFFE has the lowest risk at every coverage from $10\%$ upward. Its risk rises again at the lowest coverages because of a single confidently wrong query in one seed (squared error $1.07\,\sigma_{\text{ref}}^2$, in the top $2\%$ of $\rho$), and it jumps at full coverage because the least reliable queries carry a large share of the error: in two of the five seeds, the least reliable $1\%$ of queries account for more than three quarters of the squared error. On **Superconductivity**, MC-Dropout has the lower risk among its most confident $55\%$ of predictions and LS-DFFE from about $60\%$ coverage onward, so their AURC values are nearly equal. The GP's curve falls with coverage: its most confident predictions are its least accurate on this dataset (risk $0.50$ at $5\%$ coverage vs. $0.21$ overall). On **Friedman-50D**, MC-Dropout has the lowest risk throughout, and LS-DFFE is below the GP at every coverage.

![Risk-coverage curves](figures/fig2_risk_coverage.svg)

**Figure 2:** Risk-coverage curves on the regime-A test split: mean squared error of the most reliable fraction of predictions (normalized by $\sigma_{\text{ref}}^2$, log scale) against that fraction, averaged over five seeds. AURC in Table 1 is the area under each curve. kNN and HistGradientBoosting have a constant reliability score, so their order is arbitrary.

Figure 3 examines $\rho$ directly. In panel (a), the mean absolute error falls monotonically from the least to the most reliable fifth of the in-distribution test queries on all three datasets; the least reliable fifth has $2.0\times$ (Friedman-50D), $3.7\times$ (Superconductivity) and $9.1\times$ (CT Slice) the error of the most reliable fifth (averages over seeds; ranges $1.9$–$2.2$, $3.4$–$4.3$ and $5.9$–$11.5$). Panel (b) shows the score distributions behind the OOD AUROC of Table 1: on CT Slice and Superconductivity the held-out cluster receives clearly lower $\rho$, whereas on Friedman-50D the two distributions overlap substantially, the limitation discussed in Section 5.

![Reliability and error](figures/fig3_reliability.svg)

**Figure 3:** (a) Mean absolute error of LS-DFFE per quintile of $\rho$ on the regime-A test split, relative to the dataset's mean absolute error (mean ± standard deviation over five seeds). (b) Distribution of $\rho$ in regime C for held-out in-distribution queries and for the held-out feature cluster, pooled over five seeds; the lowest $0.5\%$ of scores are pooled into the first bin. AUROC values are the means of Table 1.

### 4.4 Ablation Study

**Table 2:** Component ablation on Superconductivity (mean ± standard deviation over five seeds; metrics normalized as in Table 1; all other hyperparameters as in Section 4.2).

| Dataset | Model | ID RMSE $\downarrow$ | ID $R^2$ $\uparrow$ | AURC $\downarrow$ | Extrap RMSE $\downarrow$ | OOD AUROC $\uparrow$ | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Superconductivity | Unsupervised AE ($\lambda_{\text{sup}}=0$, $d=5$) | 0.3672 ± 0.0081 | 0.8610 ± 0.0069 | 0.0579 ± 0.0053 | 1.2494 ± 0.0225 | 0.7388 ± 0.0518 | 0.0387 ± 0.0007 |
|  | **LS-DFFE** ($\lambda_{\text{sup}}=1$, $d=20$) | 0.3422 ± 0.0059 | 0.8792 ± 0.0057 | **0.0535 ± 0.0033** | 1.1693 ± 0.0203 | 0.9087 ± 0.0057 | 0.0401 ± 0.0008 |
|  | w/o secant loss ($\lambda_{\text{sec}}=0$) | **0.3341 ± 0.0086** | **0.8850 ± 0.0036** | 0.0588 ± 0.0050 | **1.1029 ± 0.0171** | **0.9270 ± 0.0073** | 0.0402 ± 0.0011 |
|  | + neighbor-to-anchor closeness ($b_2=1.5$) | 0.3719 ± 0.0057 | 0.8574 ± 0.0062 | 0.0611 ± 0.0051 | 1.1863 ± 0.0347 | 0.9144 ± 0.0028 | 0.0411 ± 0.0009 |

Replacing an unsupervised secant autoencoder ($\lambda_{\text{sup}}=0, d=5$) with the supervised linear-probed encoder ($\lambda_{\text{sup}}=1.0, d=20$) reduces ID RMSE from $0.3672$ to $0.3422$ ($6.8\%$), lowers AURC from $0.0579$ to $0.0535$, improves Extrap RMSE from $1.2494$ to $1.1693$, and raises OOD AUROC from $0.7388$ to $0.9087$. Adding the neighbor-to-anchor closeness precondition ($b_2 = 1.5$) to the rule antecedent degrades ID RMSE by $8.7\%$ ($0.3719$) and worsens AURC ($0.0611$), which motivates the two-term firing strength of Section 3.4.3; the same trend was observed on Friedman-50D. With the current weight $\lambda_{\text{sec}} = 0.5$, the secant-consistency regularizer has a mixed effect: removing it slightly lowers ID RMSE ($0.3341 \pm 0.0086$ vs. $0.3422 \pm 0.0059$) and improves extrapolation ($1.1029$) and OOD detection ($0.9270$), but worsens calibration ($\text{AURC} = 0.0588$ vs. $0.0535$). A systematic study of $\lambda_{\text{sec}}$ and the neighborhood size used to form secant triplets is left for future work.

### 4.5 Explanation Case Study: Superconductivity

Every LS-DFFE prediction comes with a rule trace that names the anchor and direction cases, their firing strengths, and the interpolation or extrapolation mode of each rule. Because the prediction is by construction the weighted average of the active rule consequents (Section 3.4.3), this trace is the model's actual computation rather than a post-hoc approximation of it: summing the traced rule outputs reproduces every one of the $8{,}000$ test predictions below (five seeds) to within $2 \times 10^{-5}$ K, i.e. single-precision rounding. Each stored case carries the identifier of its source record (Section 3.3), so a rule can be resolved to real materials: their chemical formulas, measured critical temperatures, and feature values. We use the regime-A model of seed $0$ ($6{,}400$ stored cases, $1{,}600$ held-out queries, test RMSE $11.86$ K); all values are in kelvin. The statistics below were consistent across all five seeds, and ranges are given where relevant. After curation (Section 4.1) no test query coincides with a stored case, so every prediction is formed by rules.

**Rule concentration.** Table 3 shows that the defuzzified weight is not dominated by a single rule: the strongest rule carries $11.1\%$ and $11$ of the $15$ rules are needed to reach $80\%$. Rules that share an anchor case, however, receive nearly equal weight, because their parallelism memberships are close to one and the firing strength is then governed by the anchor's closeness. Grouped by anchor, a prediction rests on $7.9$ real cases on average, of which the three strongest carry $63.9\%$ of the weight ($61.4$–$64.6\%$ across seeds). The anchor case is therefore the natural unit of explanation.

**Table 3:** Rule concentration over the $1{,}600$ test queries of Superconductivity (seed $0$; $K = 12$, $M = 15$).

| Statistic | Value |
| :--- | :---: |
| Weight share of the strongest rule | $11.1\%$ |
| Weight share of the top 3 / top 5 rules | $29.3\%$ / $44.4\%$ |
| Rules needed for $80\%$ of the weight (median) | $11$ of $15$ |
| Distinct anchor cases per prediction | $7.9$ |
| Weight share of the strongest anchor case | $31.4\%$ |
| Weight share of the top 3 anchor cases | $63.9\%$ |
| Rules in interpolation mode ($0 \le t \le 1$) | $72.2\%$ |

**Reliability and error.** $\rho$ is negatively rank-correlated with the absolute error (Spearman $-0.33$; $-0.32$ to $-0.38$ across seeds), and the $20\%$ least reliable queries have a mean absolute error of $11.92$ K, $3.3\times$ that of the $20\%$ most reliable ($3.56$ K; $3.3$–$4.3\times$ across seeds).

**Worked examples.** Table 4 explains two representative queries: within the top and the bottom decile of $\rho$, we take the query with the median absolute error.

**Table 4:** Explanations of two Superconductivity test queries, grouped by anchor case. Each row aggregates the active rules anchored at that case; *Output* is their weight-averaged consequent $\tilde{y}_{ij}$, and the prediction equals the share-weighted sum of the outputs. The case number is the row of the curated dataset.

| Query | Anchor case (formula) | $T_c$ | $\mu_{\text{close}}^*$ | Rules | Share | Output |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **#12767** Ba$_1$Fe$_{1.906}$Co$_{0.094}$As$_2$: true $17.46$ K, predicted $15.92$ K, $\rho = 0.830$ ($S = 0.874$, $C = 0.949$) | #13083 Ba$_1$Fe$_{1.904}$Co$_{0.096}$As$_2$ | $17.1$ K | $0.910$ | $9$ | $62.2\%$ | $16.6$ K |
|  | #13783 Ba$_1$Fe$_{1.902}$Co$_{0.098}$As$_2$ | $15.8$ K | $0.829$ | $6$ | $37.8\%$ | $14.9$ K |
| **#6070** Eu$_{1.5}$Ce$_{0.5}$Sr$_2$CuTiO$_{10}$: true $22.00$ K, predicted $30.19$ K, $\rho = 0.016$ ($S = 0.030$, $C = 0.535$) | #7366 LaBaCaCu$_{2.5}$P$_{0.5}$O$_9$ | $20.0$ K | $0.140$ | $4$ | $31.9\%$ | $26.7$ K |
|  | #6788 Pb$_{0.5}$Cd$_{0.5}$Sr$_{1.8}$Eu$_{1.6}$Ce$_{0.6}$Cu$_2$O$_9$ | $27.2$ K | $0.200$ | $2$ | $14.8\%$ | $21.3$ K |
|  | #6786 Tl$_{0.5}$Pb$_{0.5}$Sr$_2$Eu$_{1.8}$Ce$_{0.2}$Cu$_2$O$_9$ | $40.0$ K | $0.166$ | $2$ | $12.4\%$ | $27.0$ K |
|  | #13606 Tl$_{0.5}$Pb$_{0.5}$Sr$_{1.8}$Yb$_{0.2}$Ca$_{0.4}$Mg$_{0.6}$Cu$_2$O$_7$ | $102.7$ K | $0.138$ | $2$ | $12.1\%$ | $48.0$ K |
|  | 5 further cuprates | $5.5$–$105.2$ K | $0.130$–$0.188$ | $5$ | $28.7\%$ | $32.5$ K |

The first query, a cobalt-doped BaFe$_2$As$_2$ superconductor, is explained by two compositions from the same doping series that differ from it only in the third decimal of the Co content (latent distances $0.009$ and $0.019$; no feature differs by more than $0.012$ training standard deviations). Their critical temperatures ($17.1$ and $15.8$ K) bracket the prediction, all $15$ rule outputs lie between $14.3$ and $16.9$ K, consensus is high ($C = 0.949$), and the prediction is off by $1.5$ K. A chemist can verify such an explanation directly: the model predicts by interpolating along the Co doping series.

The second query, an unusual titanium-containing cuprate, has no close case ($\mu_{\text{close}}^* \le 0.20$, hence low support $S = 0.030$). Its weight is spread over nine cuprates from several structural families whose critical temperatures range from $5.5$ to $105.2$ K, and the rule outputs range from $10.7$ to $53.9$ K, which lowers consensus to $C = 0.535$. Its strongest rule reads

> IF $\mathbf{z}^*$ is close to case #7366 (LaBaCaCu$_{2.5}$P$_{0.5}$O$_9$, $T_c = 20.0$ K) AND $(\mathbf{z}^* - \mathbf{z}_{7366})$ is parallel to $(\mathbf{z}_{6788} - \mathbf{z}_{7366})$ (Pb$_{0.5}$Cd$_{0.5}$Sr$_{1.8}$Eu$_{1.6}$Ce$_{0.6}$Cu$_2$O$_9$, $27.2$ K) THEN $T_c \approx 24.3$ K
> ($\mu_{\text{close}}^* = 0.140$, $\mu_{\text{par}} = 0.369$, $t = 0.59$, interpolation, weight share $11.4\%$),

and the source records show why closeness is weak: the query differs from #7366 by up to $1.5$ training standard deviations, mostly in thermal-conductivity and density statistics. The prediction misses by $8.2$ K; both factors of $\rho$ signal in advance that it should not be trusted, and the trace shows that the reason is the absence of chemically similar materials in the case base.

---

## 5. Discussion and Limitations

Comparing results across **CT Slice** ($384$D) and **Superconductivity** ($81$D) reveals a clear geometric distinction. On continuous manifolds where tangent planes vary smoothly, secant-based fuzzy projection outperforms both deep networks and tree ensembles. On heterogeneous tabular data with discrete chemical thresholds, axis-aligned trees retain an edge in raw point error ($0.3232$ vs. $0.3422$), while LS-DFFE and MC-Dropout provide the best calibration ($\text{AURC} = 0.0535$ and $0.0532$ vs. $0.1021$ for the trees) and a usable OOD signal ($0.9087$ vs. $0.5000$ for the trees by construction), although MC-Dropout and the GP separate held-out clusters better on this dataset. Several limitations stand out. First, boundary extrapolation is a first-order local linear approximation rather than a global nonlinear curve; it is weaker than the smooth global models on Friedman-50D and CT Slice, though comparable to them on Superconductivity. Second, $\mu_{\text{close}}^*$ is normalized by the local neighborhood scale $\bar{d}_K$; because the retrieved neighbors of a distant query are themselves spread out, the support score decays more slowly than the absolute distance would suggest, which limits OOD separation on Friedman-50D ($0.6874$). Normalizing by a global case-base distance scale is a natural remedy. Third, a case base can contain identical inputs with conflicting targets, as raw Superconductivity does; LS-DFFE then averages the matching cases and lowers $\rho$ by their disagreement (Section 3.3), but such duplicates are better resolved by curation before indexing (Section 4.1). Fourth, the present formulation handles a single continuous target $y \in \mathbb{R}$; problems with several outputs, such as multi-property prediction or pose estimation, currently require one model per output. Finally, explanations are expressed in terms of cases rather than features: closeness and parallelism are measured in the learned latent space, so feature-level attributions must be read off the identified source records, as in Section 4.5. Regarding practical trade-offs, HNSW indexing enables sub-millisecond query execution ($0.03$–$0.05$ ms per query in batch), though storing encoded latent vectors $\mathcal{Z} \in \mathbb{R}^{N \times d}$ incurs higher memory overhead than parametric weights on billion-scale datasets.

---

## 6. Conclusion

Three decades after Sun and Davidson [1] introduced DFFE, its core reasoning loop—retrieving real neighboring cases at inference time and synthesizing transparent `IF–THEN` rules from them—matches what trustworthy applications increasingly require: predictions that can be traced to evidence, and a warning when evidence is lacking. **LS-DFFE** makes this reasoning practical on high-dimensional data by evaluating the rules in a supervised, secant-consistent latent space, retrieving cases with HNSW search, and summarizing each rule set in a geometric reliability index $\rho(\mathbf{x}^*)$. The experiments support positioning LS-DFFE as an interpretable alternative rather than a universally more accurate regressor. Its accuracy is competitive with established black-box models, and best on the $384$-dimensional benchmark; its reliability index is the best or jointly best calibrated on both real-world datasets and predictive of error; and its explanations are exact and resolve to a small number of real records, such as neighboring compositions in a superconductor doping series. Its main weakness is extrapolation beyond the observed target range, where smooth global models are more accurate. Future work will address this with higher-order or globally informed extrapolation rules, study the secant-consistency weight and globally calibrated closeness scales for stronger OOD separation, isolate the effect of input dimensionality with controlled benchmarks, evaluate the usefulness of the explanations with domain experts, extend LS-DFFE to vector-valued targets $\mathbf{y} \in \mathbb{R}^m$ with a multi-output readout, vector secant slopes and a consensus measure across output dimensions, and combine $\rho(\mathbf{x}^*)$ with conformal prediction intervals.

---

## Data and Code Availability

All datasets used in this study are publicly available. Friedman-50D is generated synthetically with `make_friedman1` from scikit-learn ($4{,}000$ samples, $10$ informative variables, noise $0.1$), followed by a fixed random linear projection to $50$ dimensions with additive Gaussian noise (generation seed $42$). The Superconductivity dataset [19] and the CT Slice Localization dataset [20] are obtained from the UCI Machine Learning Repository through OpenML [21] (data IDs $43174$ and $46300$); the chemical formulas used in Section 4.5 come from the `unique_m.csv` file of the UCI distribution (dataset $464$), which is row-aligned with the OpenML version. The duplicate curation of Section 4.1 is performed by the released code, so no modified copies of the data need to be distributed.

The reference implementation of LS-DFFE, the baseline configurations, and the scripts that reproduce every table, figure and the case study of this paper (`main.py`, `ablation.py`, `train_encoder.py`, `explain.py`, `epoch_sweep.py`, `figures.py`) are openly available under the MIT licence at <https://github.com/wsun99/ls-dffe>, together with the per-seed raw results.

## Declarations

**Funding.** This research received no external funding.

**Competing interests.** The author is the founder and owner of Sunkee Systems. The author declares no other competing interests.

**Use of AI tools.** An AI assistant (Claude, Anthropic) was used to help implement and debug the experimental code and to edit the manuscript text. The author designed the method, directed all experiments, verified the results and the text, and takes full responsibility for the content of this paper.

---

## References

1. W. Sun and V. J. Davidson, "Dynamic fuzzy-reasoning-based function estimator," *Fuzzy Sets and Systems*, vol. 79, no. 3, pp. 357–366, 1996.
2. T. Takagi and M. Sugeno, "Fuzzy identification of systems and its applications to modeling and control," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-15, no. 1, pp. 116–132, 1985.
3. Y. Huang, P. M. Wong, and T. D. Gedeon, "Spatial interpolation using fuzzy reasoning and genetic algorithms," *J. Geogr. Inf. Decis. Anal.*, vol. 2, no. 2, pp. 204–214, 1998.
4. T. D. Gedeon, P. M. Wong, and Y. Huang, "Spatial interpolation using fuzzy reasoning," *Fuzzy Sets and Systems*, vol. 136, no. 3, pp. 377–388, 2003.
5. J. Fan and I. Gijbels, *Local Polynomial Modelling and Its Applications*. CRC Press, 1996.
6. C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*. MIT Press, 2006.
7. A. G. Wilson, Z. Hu, R. Salakhutdinov, and E. P. Xing, "Deep kernel learning," in *Proc. AISTATS*, 2016, pp. 370–378.
8. Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning," in *Proc. ICML*, 2016, pp. 1050–1059.
9. B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," in *Proc. NeurIPS*, 2017, pp. 6402–6413.
10. A. Amini, W. Schwarting, A. Soleimany, and D. Rus, "Deep evidential regression," in *Proc. NeurIPS*, 2020, pp. 14927–14937.
11. A. N. Angelopoulos and S. Bates, "A gentle introduction to conformal prediction and distribution-free uncertainty quantification," *Found. Trends Mach. Learn.*, vol. 16, no. 4, pp. 494–591, 2023.
12. A. Nguyen, J. Yosinski, and J. Clune, "Deep neural networks are easily fooled: High confidence predictions for unrecognizable images," in *Proc. CVPR*, 2015, pp. 427–436.
13. P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. NeurIPS*, 2020, pp. 9459–9474.
14. N. Papernot and P. McDaniel, "Deep $k$-nearest neighbors: Towards confident, interpretable and robust deep learning," *arXiv:1803.04765*, 2018.
15. H. Jiang, B. Kim, M. Guan, and M. Gupta, "To trust or not to trust a classifier," in *Proc. NeurIPS*, 2018, pp. 5541–5552.
16. O. Li, H. Liu, C. Chen, and C. Rudin, "Deep learning for case-based reasoning through prototypes: A neural network that explains its predictions," in *Proc. AAAI*, 2018, pp. 3530–3537.
17. Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 42, no. 4, pp. 824–836, 2018.
18. J. H. Friedman, "Multivariate adaptive regression splines," *Ann. Statist.*, vol. 19, no. 1, pp. 1–67, 1991.
19. K. Hamidieh, "A data-driven statistical model for predicting the critical temperature of a superconductor," *Comput. Mater. Sci.*, vol. 154, pp. 346–354, 2018.
20. F. Graf, H.-P. Kriegel, M. Schubert, S. Pölsterl, and A. Cavallaro, "2D image registration in CT images using radial image descriptors," in *Proc. MICCAI*, 2011, pp. 607–614.
21. J. Vanschoren, J. N. van Rijn, B. Bischl, and L. Torgo, "OpenML: Networked science in machine learning," *SIGKDD Explor.*, vol. 15, no. 2, pp. 49–60, 2014.

---

## Appendix A. Results in Original Target Units

**Table A1:** The errors of Table 1 in original target units (mean ± standard deviation over five seeds): Friedman-50D is dimensionless, Superconductivity is critical temperature in kelvin (AURC in K²), and CT Slice is relative axial slice position in the dataset's native units. Rankings within each dataset are identical to Table 1, since normalization divides all models by the same $\sigma_{\text{ref}}$. Average reference scales are $\sigma_{\text{ref}} = 4.87$ (Friedman-50D), $33.72$ K (Superconductivity), and $22.24$ (CT Slice). $R^2$, OOD AUROC, and latency do not depend on the target scale and are as in Table 1.

| Dataset (Dims) | Model | ID RMSE $\downarrow$ | AURC $\downarrow$ | Extrap RMSE $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: |
| **Friedman-50D** ($D = 50$) | $k$NN Regressor | 2.319 ± 0.035 | 5.326 ± 0.458 | 5.597 ± 0.000 |
|  | HistGradientBoosting | 1.558 ± 0.033 | 2.456 ± 0.157 | 3.995 ± 0.000 |
|  | MC-Dropout MLP | **0.371 ± 0.015** | **0.086 ± 0.002** | **1.639 ± 0.111** |
|  | Gaussian Process | 0.752 ± 0.031 | 0.278 ± 0.029 | 1.778 ± 0.000 |
|  | **LS-DFFE (Ours)** | 0.563 ± 0.064 | 0.186 ± 0.038 | 3.573 ± 0.072 |
| **Superconductivity** ($D = 81$) | $k$NN Regressor | 12.048 ± 0.305 | 136.190 ± 14.130 | 40.659 ± 0.000 |
|  | HistGradientBoosting | **10.901 ± 0.225** | 116.141 ± 13.110 | **37.849 ± 0.000** |
|  | MC-Dropout MLP | 12.486 ± 0.397 | **60.576 ± 5.657** | 38.773 ± 1.282 |
|  | Gaussian Process | 15.361 ± 0.179 | 378.529 ± 14.038 | 40.848 ± 0.000 |
|  | **LS-DFFE (Ours)** | 11.541 ± 0.197 | 60.910 ± 4.131 | 39.436 ± 0.803 |
| **CT Slice** ($D = 384$) | $k$NN Regressor | 4.145 ± 0.680 | 15.884 ± 6.831 | 36.289 ± 0.000 |
|  | HistGradientBoosting | 3.511 ± 0.286 | 12.294 ± 1.762 | 43.689 ± 0.000 |
|  | MC-Dropout MLP | 1.900 ± 0.211 | 1.286 ± 0.060 | 39.683 ± 0.436 |
|  | Gaussian Process | 5.255 ± 0.304 | 14.872 ± 1.884 | **35.298 ± 0.000** |
|  | **LS-DFFE (Ours)** | **1.106 ± 0.522** | **0.369 ± 0.589** | 41.361 ± 0.294 |

## Appendix B. Training-Epoch Selection

The number of training epochs of the two neural models is selected by one rule for both (Section 4.2). For each dataset and seed, $20\%$ of the regime-A training data is held out; each model is trained on the remaining $80\%$ for $20$, $45$, $80$, $150$ and $250$ epochs, with all other settings as in Section 4.2, and the budget with the lowest mean validation RMSE over the five seeds is used for Table 1. The test split plays no part in this choice. Figure B1 shows the resulting curves.

![Validation RMSE against training epochs](figures/figB1_epochs.svg)

**Figure B1:** Validation RMSE (standardized targets) of LS-DFFE and the MC-Dropout MLP against the number of training epochs (mean ± standard deviation over five seeds; log-scaled axis). Ringed points are the budgets used in Table 1.

The two models respond differently. MC-Dropout improves with longer training on all three datasets, most on Superconductivity ($0.422$ at $45$ epochs vs. $0.371$ at $250$). LS-DFFE improves steadily only on Friedman-50D ($0.160$ vs. $0.120$); on Superconductivity and CT Slice its validation error is lowest at $45$ epochs and rises with longer training, although the encoder's own training losses keep decreasing. Since LS-DFFE predicts from latent neighborhoods rather than through the encoder's output head, a lower encoder loss does not necessarily give a better neighborhood geometry. For MC-Dropout on all datasets and for LS-DFFE on Friedman-50D, the selected budget is the largest in the grid, so both models might gain slightly from even longer training; we capped the grid at $250$ epochs to bound the cost of the five-seed protocol.
