# Latent-Space Dynamic Fuzzy Function Estimation: Interpretable, Reliability-Aware Case-Based Regression in High Dimensions

**Author:** Weiping Sun, Sunkee Systems (weiping.sun@sunkee-sys.com)

**Preprint:** Zenodo, 2026, DOI [10.5281/zenodo.24789298](https://doi.org/10.5281/zenodo.24789298)

---

## Abstract

In many scientific and engineering applications, a regression model must not only predict accurately but also show *why* it made a prediction and *when* it should not be trusted. Black-box regressors such as deep networks and gradient-boosted trees provide neither directly. The Dynamic Fuzzy-Reasoning-Based Function Estimator (DFFE) of Sun and Davidson (1996) offers both by design: it constructs local `IF–THEN` rules on the fly from the *closeness* and *parallelism* of neighboring observations, so every estimate is traceable to real cases. However, its geometric preconditions degrade in high-dimensional input spaces, and its exhaustive neighbor search scales as $\mathcal{O}(N)$. We present the **Latent-Space DFFE (LS-DFFE)**, which keeps DFFE's transparent case-based reasoning and makes it practical on modern high-dimensional data whose information is spread over many correlated features. LS-DFFE (1) evaluates the rules in a low-dimensional latent space learned by a **secant-consistent encoder** with a supervised linear readout, where vector parallelism remains meaningful; (2) retrieves neighbors by approximate **Hierarchical Navigable Small World (HNSW)** graph search; and (3) derives a bounded **geometric reliability score** $\rho(\mathbf{x}^*) \in [0, 1]$ from rule firing strength and inter-rule consensus, without any auxiliary uncertainty model. We give the fuzzy memberships an explicit meaning and prove properties of the rule system: every estimate is a convex combination of rule consequents and stays within a fixed margin of the neighbors' targets; when the target is locally linear in the latent space, each rule's error is bounded by a function of its two membership degrees; the reliability score decays exponentially with the distance to the nearest case; and the inference is invariant to similarity transformations of the latent space. Because each prediction *is* the weighted combination of its rules, the resulting explanation is exact rather than a post-hoc approximation, and each rule refers to identifiable source records. We position LS-DFFE not as a universally more accurate regressor but as an interpretable, reliability-aware alternative whose accuracy is competitive with established black-box models. On three benchmarks of $50$ to $384$ dimensions, evaluated over five seeds against $k$NN, gradient-boosted trees, MC-Dropout networks and Gaussian Processes, LS-DFFE attains the lowest error on 384-dimensional CT slice localization, is within $6\%$ of the best model on superconductor critical-temperature prediction, and is second only to the MC-Dropout network on Friedman-50D. Its reliability score gives the best risk-coverage performance (AURC) on CT slice localization and matches the MC-Dropout network on superconductor prediction, detects held-out feature clusters with AUROC between $0.69$ and $0.96$, and is predictive of error: the least reliable fifth of superconductivity predictions has $3$–$4\times$ the error of the most reliable fifth. A case study on superconductors shows that explanations resolve to a handful of real materials, for example a cobalt-doped iron arsenide predicted by interpolation along its own doping series. Batched inference takes $0.04$–$0.05$ ms per query at the case-base sizes tested. A controlled study that varies only the input dimension of one fixed problem shows that LS-DFFE's accuracy stays nearly constant from $50$ to $200$ dimensions, and rises only moderately at $500$, when the information is spread over many correlated features, but degrades, like that of the neural and kernel baselines, when a few relevant features are hidden among many irrelevant ones, where gradient-boosted trees are more accurate. Target-boundary extrapolation remains a limitation: there, smooth global models are more accurate.

**Keywords:** Dynamic Fuzzy Reasoning; Case-Based Reasoning; Interpretable Regression; Explainable AI; Epistemic Uncertainty; Latent Representation Learning; Vector Search; Neuro-Symbolic Systems.

---

## 1. Introduction

Continuous function estimation from scattered, noisy, or non-uniformly sampled observations remains a foundational problem across scientific modeling, industrial control, and medical diagnostics. Over the past decade, parametric deep neural networks and gradient-boosted decision trees have achieved remarkable predictive accuracy on large datasets. However, where a prediction must be justified or checked, their use is constrained by two persistent limitations: **opacity** and **unflagged overconfidence**. Parametric models compress historical observations into millions of abstract weights or axis-aligned splits, discarding direct traceability to empirical evidence. Consequently, when queried in sparse regions or outside the training distribution, modern neural regressors frequently produce crisp, confident-looking point estimates without warning the user of epistemic uncertainty or blind extrapolation [12].

Long before the current resurgence of retrieval-augmented and case-based artificial intelligence [13, 16], Sun and Davidson [1] introduced the **Dynamic Fuzzy-Reasoning-Based Function Estimator (DFFE)** to address the rigidity of static fuzzy rule bases and parametric curve fitting. Rather than pre-compiling a global rule table or assuming an underlying functional form, DFFE treats historical observations as a live *case base*. For each unseen query point, a *Dynamic Knowledge Base Creator* retrieves nearby observations and constructs local `IF–THEN` reasoning rules on the fly based on two intuitive geometric preconditions: **closeness** (spatial proximity among query and neighbor points) and **parallelism** (directional alignment between the query displacement vector and secant vectors connecting pairs of neighbors). By evaluating partial geometric satisfaction via fuzzy membership functions, DFFE seamlessly unifies local interpolation and directional extrapolation while providing an explicit *Explanation Mechanism* grounded in real data points.

Despite the soundness of its core reasoning loop, the 1996 formulation of DFFE was constrained by the computational tools of its era:

1. **Curse of Dimensionality:** Measuring raw Euclidean closeness and vector angles directly in high-dimensional input spaces ($D \gg 10$) breaks down as pairwise distances concentrate and irrelevant features distort directional alignment.
2. **Query-Time Search Complexity:** Locating relevant neighbor sets via exhaustive linear scans incurs $\mathcal{O}(N)$ complexity per query, creating bottlenecks on modern large-scale repositories.
3. **Informal Reliability Quantification:** While DFFE's fuzzy truth values naturally reflect local geometric support, its original explanation mechanism lacked a formalized, bounded reliability score that could be evaluated with modern selective-prediction and out-of-distribution metrics.

Interestingly, the modern AI community has converged back toward DFFE's foundational philosophy—retrieving real neighboring instances at inference time to ground predictions and estimate uncertainty—under paradigms such as retrieval-augmented models and deep $k$-nearest neighbor reasoning [14, 15]. This convergence creates an opportune moment to modernize DFFE by pairing its transparent geometric fuzzy engine with contemporary representation learning and graph-based vector indexing.

In this paper, we present the **Latent-Space Dynamic Fuzzy-Reasoning-Based Function Estimator (LS-DFFE)**. Our goal is not a regressor that is more accurate than every black-box model on every dataset, but an interpretable, reliability-aware alternative that keeps DFFE's transparent case-based reasoning while remaining competitive in accuracy on high-dimensional data. Our contributions are:

* **Case-based reasoning in a learned latent space:** We evaluate DFFE's closeness and parallelism preconditions in a low-dimensional latent space produced by an encoder with a supervised linear readout and a local *secant-consistency loss*, designed so that straight displacement vectors correspond locally to linear changes in the target. This restores the geometric meaning of DFFE's rules on inputs with up to $384$ dimensions. A controlled study that varies only the input dimension (Section 4.6) shows where this works, when the information is spread over many correlated features, and where it does not, when a few relevant features are hidden among many irrelevant ones.
* **Scalable dynamic rule generation:** By indexing encoded cases in a Hierarchical Navigable Small World (HNSW) graph [17], weighting rules by query-to-anchor closeness and directional parallelism, and pruning ill-conditioned short-baseline neighbor pairs, LS-DFFE retrieves neighbors by approximate graph search (agreeing with an exact search for at least $99.96\%$ of retrieved neighbors in our experiments) and answers a query in $0.04$–$0.05$ ms in batch.
* **Fuzzy semantics and properties of the rule system:** We state what the closeness and parallelism memberships measure and prove that the defuzzified estimate is bounded by the neighbors' targets, that under local linearity each rule's error is bounded by its membership degrees (so strongly firing rules are provably accurate and agree with each other), that support decays exponentially with the distance to the nearest case, and that inference is invariant to similarity transformations of the latent space (Section 3.6).
* **A geometric reliability score:** We turn DFFE's fuzzy firing strengths into a bounded score $\rho(\mathbf{x}^*) \in [0, 1]$ that combines *geometric support* and *inter-rule consensus*. It requires no auxiliary uncertainty model, flags out-of-distribution queries, and ranks predictions by their actual error. It is a ranking score for selective prediction, not a calibrated probability.
* **Faithful, case-grounded explanations:** Each prediction is exactly the weighted combination of its active rules, and each rule refers to identifiable source records. We quantify how explanations concentrate on a few real cases and illustrate them on superconductor critical-temperature prediction, where they resolve to named materials and their measured temperatures.
* **A careful empirical comparison:** Against $k$NN, gradient-boosted trees, MC-Dropout networks and Gaussian Processes on three benchmarks of $50$ to $384$ dimensions, LS-DFFE is the most accurate on the highest-dimensional benchmark, competitive on the others, and has the best or jointly best risk-coverage performance on both real-world datasets. The protocol scores OOD detection on held-out points, reports interpolation and extrapolation errors on one scale, and removes duplicate inputs that would otherwise leak between training and test splits.

---

## 2. Related Work

### 2.1 Dynamic and Case-Based Fuzzy Function Estimation

Classical Takagi–Sugeno–Kang (TSK) [2] and Mamdani fuzzy inference systems rely on static rule bases partitioned prior to inference, suffering from exponential rule explosion as input dimensionality grows. To overcome static partitioning, Sun and Davidson [1] proposed DFFE, shifting rule generation from offline training to online query-time synthesis over local neighborhoods. Subsequent studies demonstrated DFFE's effectiveness in scattered spatial interpolation and environmental modeling, employing genetic algorithms to optimize exponential decay parameters for closeness and parallelism [3, 4]. However, these extensions remained restricted to low-dimensional coordinate spaces ($D \le 3$) and brute-force neighbor searches. LS-DFFE preserves the exact multi-neighbor directional inference mechanism of Sun and Davidson [1] while generalizing it to high-dimensional manifolds via learned latent representations and graph-based vector indexing.

### 2.2 Non-Parametric Regression and Deep Kernel Learning

Classical non-parametric estimators—including $k$-Nearest Neighbors ($k$NN), Local Linear Regression [5], and Gaussian Processes (GPs) [6]—share DFFE's reliance on local similarity. While GPs offer principled Bayesian uncertainty estimates, exact GP inference scales at $\mathcal{O}(N^3)$ in training and $\mathcal{O}(N^2)$ in memory, restricting direct application on large datasets without sparse approximations. Deep Kernel Learning (DKL) [7] addresses high dimensionality by feeding neural network features into a GP kernel, yet sacrifices direct rule-level interpretability and remains sensitive to kernel misspecification during boundary extrapolation. In contrast, LS-DFFE replaces global matrix inversion with local pairwise secant projections in latent space, combined with approximate nearest-neighbor retrieval, and yields explicit instance-level explanations.

### 2.3 Uncertainty Quantification and Retrieval-Grounded AI

Quantifying epistemic uncertainty—distinguishing what a model knows from regions lacking empirical evidence—is critical for trustworthy deployment. Popular deep learning approximations include Monte Carlo Dropout [8], Deep Ensembles [9], and Deep Evidential Regression [10], alongside distribution-free Conformal Prediction [11]. Despite strong in-distribution calibration, purely parametric neural models can exhibit silent overconfidence when exposed to covariate shifts [12]. Recently, retrieval-augmented architectures [13] and deep $k$NN models [14, 15] have demonstrated that querying training neighbors at test time dramatically improves OOD detection and interpretability. LS-DFFE bridges this modern retrieval paradigm with classical fuzzy logic, deriving epistemic reliability directly from geometric closeness and directional rule consensus.

---

## 3. Methodology: Latent-Space DFFE

Figure 1 summarizes the method. Step 1 trains the secant-consistent encoder once and stores the encoded case base in an HNSW index (Sections 3.2–3.3). Step 2 runs per query: it retrieves the $K$ nearest cases, synthesizes and prunes the rules (Section 3.4), and returns the prediction together with the reliability score $\rho$ (Section 3.5) and the rule trace. Section 3.6 analyzes the properties of the resulting rule system.

![LS-DFFE pipeline and the geometry of one rule](figures/fig1_schematic.svg)

**Figure 1:** (a) The two steps of LS-DFFE. (b) One rule $R_{ij}$ in the latent space. The query deviation $\mathbf{v}_i^*$ is projected onto the secant $\mathbf{v}_{ij}$ from the anchor $\mathbf{z}_{(i)}$ to the direction case $\mathbf{z}_{(j)}$; the position $t$ of the projection gives the consequent $\tilde{y}^*_{ij}$, which interpolates for $0 \le t \le 1$ and extrapolates along the dashed line otherwise. The rule fires strongly when the query is close to the anchor and $\mathbf{v}_i^*$ is nearly parallel to $\mathbf{v}_{ij}$ (small $\theta$).

### 3.1 Problem Formulation

Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ denote a historical case base of $N$ observations, where $\mathbf{x}_i \in \mathbb{R}^D$ represents a high-dimensional input feature vector ($D \gg 1$) and $y_i \in \mathbb{R}$ represents the corresponding continuous target output. Prior to encoding, inputs and targets are z-score standardized using training-split statistics. Given an unseen query vector $\mathbf{x}^* \in \mathbb{R}^D$, the objective is threefold:

1. Estimate the unknown target value $\hat{y}^* \in \mathbb{R}$ via local interpolation or extrapolation.
2. Compute a bounded, interpretable **reliability score** $\rho(\mathbf{x}^*) \in [0, 1]$ indicating how well the estimate is supported by nearby, mutually consistent cases.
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

### 3.3 Approximate Vector Indexing and Neighborhood Retrieval

To avoid the $\mathcal{O}(N)$ linear scan of the 1996 formulation, $\mathcal{Z}$ is indexed into a **Hierarchical Navigable Small World (HNSW)** graph $\mathcal{G}_{\text{HNSW}}$ [17]. At inference time, an unseen query $\mathbf{x}^*$ is encoded into $\mathbf{z}^* = f_\theta(\mathbf{x}^*)$. Querying $\mathcal{G}_{\text{HNSW}}$ retrieves the $K$ nearest latent neighbors $\mathcal{N}_K(\mathbf{z}^*) = \{(\mathbf{z}_{(1)}, y_{(1)}), \dots, (\mathbf{z}_{(K)}, y_{(K)})\}$ ordered by increasing Euclidean distance. HNSW search is approximate: it may miss a true neighbor, and its query cost, empirically sub-linear in $N$ [17], carries no worst-case logarithmic guarantee. At the case-base sizes of our experiments ($3{,}200$–$6{,}400$ cases) the retrieved neighbors agree with an exact search for at least $99.96\%$ of neighbors (Section 4.2), so the approximation has a negligible effect on the results. Alongside each latent vector and target, the case base stores the identifier of the source record (for example a database key), so every retrieved neighbor, and hence every rule, can be traced back to an original observation in its native units. If $\|\mathbf{z}^* - \mathbf{z}_{(1)}\|_2 = 0$, the query coincides with one or more stored cases $\mathcal{E} = \{(i) : \|\mathbf{z}^* - \mathbf{z}_{(i)}\|_2 = 0\}$, and the system returns their mean target $\hat{y}^* = \bar{y}_{\mathcal{E}}$ without rule synthesis; its reliability is defined in Section 3.5.

### 3.4 Dynamic Fuzzy Rule Generation in Latent Space

Following Sun and Davidson [1], the **Dynamic Knowledge Base Creator** constructs local reasoning rules on the fly from ordered pairs of retrieved neighbors $(\mathbf{z}_{(i)}, \mathbf{z}_{(j)}) \in \mathcal{N}_K(\mathbf{z}^*) \times \mathcal{N}_K(\mathbf{z}^*)$ with $i \neq j$. In the formulas below we omit the constant $\delta = 10^{-6}$ that guards divisions by zero in the implementation; it does not affect the analysis of Section 3.6.

#### 3.4.1 Latent Deviation Vectors and Secant Projection

For each neighbor pair $(i, j)$, we define the **base neighbor vector** $\mathbf{v}_{ij}$ and the **query deviation vector** $\mathbf{v}_{i}^*$ originating from anchor neighbor $\mathbf{z}_{(i)}$:

$$\mathbf{v}_{ij} = \mathbf{z}_{(j)} - \mathbf{z}_{(i)}, \qquad \mathbf{v}_{i}^* = \mathbf{z}^* - \mathbf{z}_{(i)}$$

The empirical directional secant slope along $\mathbf{v}_{ij}$ is $s_{ij} = (y_{(j)} - y_{(i)}) / \|\mathbf{v}_{ij}\|_2$. Neighbor pair $(i, j)$ projects the query onto the line through $\mathbf{z}_{(i)}$ and $\mathbf{z}_{(j)}$ and follows the secant to that point:

$$y_{(i)} + s_{ij} \, \frac{\mathbf{v}_{i}^* \cdot \mathbf{v}_{ij}}{\|\mathbf{v}_{ij}\|_2} = y_{(i)} + t_{ij} \left( y_{(j)} - y_{(i)} \right), \qquad t_{ij} = \frac{\mathbf{v}_{i}^* \cdot \mathbf{v}_{ij}}{\|\mathbf{v}_{ij}\|_2^2}$$

The projection position $t_{ij}$ is $0$ at the anchor and $1$ at the direction case. For $0 \le t_{ij} \le 1$ the rule performs **local interpolation** between $y_{(i)}$ and $y_{(j)}$; for $t_{ij} < 0$ or $t_{ij} > 1$ it performs **directional extrapolation** along the local secant. To prevent extreme overshoot, the position is clamped to $\tilde{t}_{ij} = \min(\max(t_{ij}, -1.5), 2.5)$, and the rule consequent is

$$\tilde{y}_{ij}^* = y_{(i)} + \tilde{t}_{ij} \left( y_{(j)} - y_{(i)} \right).$$

#### 3.4.2 Fuzzy Geometric Preconditions

Each dynamic rule $R_{ij}$ takes the linguistic form:

> **IF** $\mathbf{z}^*$ is *close* to $\mathbf{z}_{(i)}$ **AND** $\mathbf{v}_{i}^*$ is *parallel* to $\mathbf{v}_{ij}$, **THEN** $\hat{y}^* \approx \tilde{y}_{ij}^*$.

Let $\bar{d}_K = \frac{1}{K}\sum_{m=1}^K \|\mathbf{z}_{(m)} - \mathbf{z}_{(1)}\|_2$ denote the local neighborhood scale. The two geometric membership functions are evaluated as:

$$\begin{aligned}
\mu_{\text{close}}^*(i) &= \exp\left( -b \cdot \frac{\|\mathbf{v}_{i}^*\|_2}{\bar{d}_K} \right) \\
\mu_{\text{par}}(i, j) &= \exp\left( -a \cdot \left(1 - |\cos\theta_{ij}|\right) \right), \qquad \cos\theta_{ij} = \frac{\mathbf{v}_{i}^* \cdot \mathbf{v}_{ij}}{\|\mathbf{v}_{i}^*\|_2 \|\mathbf{v}_{ij}\|_2}
\end{aligned}$$

where $a, b > 0$ control angular and distance decay rates. Using the absolute cosine permits both forward ($\theta_{ij} \approx 0^\circ$) and backward ($\theta_{ij} \approx 180^\circ$) collinear extrapolation along the secant line.

**Semantics of the memberships.** $\mu_{\text{close}}^*(i)$ is the degree to which the query is close to the anchor case, measured in units of the local case spacing $\bar{d}_K$: it equals $1$ at the anchor and $e^{-b} \approx 0.22$ at distance $\bar{d}_K$ (for $b = 1.5$). $\mu_{\text{par}}(i, j)$ is the degree to which the query lies on the secant line through the anchor and the direction case: it equals $1$ for collinear points and $e^{-a} \approx 0.007$ (for $a = 5$) when $\mathbf{v}_i^*$ is orthogonal to $\mathbf{v}_{ij}$. Together the two memberships grade how far the premise of the rule's consequent is satisfied. A secant projection reproduces a locally linear target exactly when the query lies on the secant line, and its error grows with the distance travelled off that line; Proposition 2 (Section 3.6) makes this precise by bounding each rule's error by a function of its two membership degrees. The fuzzy antecedent therefore expresses graded confidence in the rule's own linear-projection premise, not a generic similarity.

We deliberately omit a third, neighbor-to-anchor closeness precondition ("$\mathbf{z}_{(j)}$ is close to $\mathbf{z}_{(i)}$"). Such a term is independent of the query and favors short baselines $\|\mathbf{v}_{ij}\|_2$, whose secant slopes $s_{ij}$ are the most sensitive to target noise; in our ablation (Section 4.4) adding it degraded accuracy and the risk-coverage performance.

#### 3.4.3 Rule Pruning and Defuzzification

The rule firing strength $w_{ij}$ is computed via the algebraic product $t$-norm:

$$w_{ij} = \mu_{\text{close}}^*(i) \cdot \mu_{\text{par}}(i, j)$$

Self-pairs ($i = j$) are excluded, and ill-conditioned short-baseline pairs with $\|\mathbf{v}_{ij}\|_2 < 0.25\,\bar{d}_K$ are assigned $w_{ij} = 0$, since dividing target noise by a small baseline yields unstable secant slopes. To suppress $\mathcal{O}(K^2)$ combinatorial noise from nearly orthogonal pairs, we retain the set $\mathcal{R}_M$ of the $M$ rules with the highest firing strengths ($M \le K(K-1)$) and compute the crisp point estimate by normalized weighted defuzzification:

$$\hat{y}^* = \sum_{(i,j) \in \mathcal{R}_M} \pi_{ij} \, \tilde{y}_{ij}^*, \qquad \pi_{ij} = \frac{w_{ij}}{W}, \qquad W = \sum_{(i,j) \in \mathcal{R}_M} w_{ij}$$

The normalized weights $\pi_{ij}$ are the rule *shares* reported in explanations (Section 4.5). Proposition 3 shows that $W > 0$ whenever the retrieved neighbors are not all identical; the degenerate case $W = 0$ is handled in Section 3.5.

### 3.5 Geometric Reliability Score

LS-DFFE derives a reliability score $\rho(\mathbf{x}^*)$ directly from its dynamic rule base by combining **geometric support** $S(\mathbf{x}^*)$, the mean firing strength of the active rules, and **inter-rule consensus** $C(\mathbf{x}^*)$, the agreement of their consequents. In the regular case ($W > 0$):

$$S(\mathbf{x}^*) = \frac{1}{M} \sum_{(i,j) \in \mathcal{R}_M} w_{ij}, \qquad \sigma_{\mathcal{R}}(\mathbf{x}^*) = \Big( \sum_{(i,j) \in \mathcal{R}_M} \pi_{ij} \, \big(\tilde{y}_{ij}^* - \hat{y}^*\big)^2 \Big)^{1/2},$$

$$C(\mathbf{x}^*) = \exp\left( -\gamma \, \frac{\sigma_{\mathcal{R}}(\mathbf{x}^*)}{\sigma_y} \right), \qquad \rho(\mathbf{x}^*) = S(\mathbf{x}^*) \cdot C(\mathbf{x}^*),$$

where $\sigma_{\mathcal{R}}$ is the share-weighted standard deviation of the active consequents, $\sigma_y$ is the standard deviation of the case-base targets, and $\gamma > 0$ is a consensus sensitivity parameter. Two further cases complete the definition:

* **Exact match** ($\|\mathbf{z}^* - \mathbf{z}_{(1)}\|_2 = 0$, Section 3.3): support is maximal, $S = 1$, and consensus is computed from the matching targets, $\rho(\mathbf{x}^*) = C_{\mathcal{E}} = \exp(-\gamma\, s_{\mathcal{E}} / \sigma_y)$, where $s_{\mathcal{E}}$ is the standard deviation of $\{y_{(i)}\}_{(i) \in \mathcal{E}}$. A unique match, or duplicates with equal targets, gives $\rho = 1$; conflicting records of the same input lower it.
* **No supported rule** ($W = 0$): this occurs only if the $K$ neighbors coincide in the latent space (Proposition 3), or in floating-point arithmetic when every firing strength underflows for a query extremely far from the case base. The estimate falls back to the nearest case, $\hat{y}^* = y_{(1)}$, and $\rho(\mathbf{x}^*) = 0$.

**Ranges and limiting values.** In the regular case, every $w_{ij} \le \mu_{\text{close}}^*(i) < 1$ because $\|\mathbf{v}_i^*\|_2 > 0$, so $0 < S < 1$. Consensus satisfies $0 < C \le 1$, with $C = 1$ exactly when all active rules with positive weight share one consequent, and it is bounded below by $\exp(-2\gamma\,\Delta_K/\sigma_y)$, where $\Delta_K$ is the range of the neighbors' targets (Proposition 1). Hence $\rho \in (0, 1)$ in the regular case, $\rho = 1$ only for an exact match with consistent targets, $\rho = 0$ only when no rule is supported, and $\rho \in [0, 1]$ overall. When a query moves away from the case base, $S$, and with it $\rho$, decays at least exponentially in the distance to the nearest case (Proposition 3); when local secants disagree, $\sigma_{\mathcal{R}}$ grows and $C$ falls.

**What $\rho$ is and is not.** $\rho$ is a bounded score for *ranking* predictions by how well they are supported by close and mutually consistent cases. It is not a probability, and we do not claim that it is calibrated in the probabilistic sense (for example, that $\rho = 0.8$ corresponds to a fixed error rate). We therefore evaluate it with ranking-based criteria: the area under the risk-coverage curve, which measures how well the score orders predictions by error, and the AUROC for separating held-out clusters (Section 4.2). Turning $\rho$ into calibrated intervals, for example with conformal prediction, is left for future work.

### 3.6 Properties of the Rule System

We now state properties of the estimator of Sections 3.4–3.5 for one query in the regular case. Let $\underline{y}_K$ and $\overline{y}_K$ denote the smallest and largest target among the $K$ retrieved neighbors and $\Delta_K = \overline{y}_K - \underline{y}_K$ their range. The analysis uses exact arithmetic ($\delta = 0$); proofs are given in Appendix C.

**Proposition 1 (Bounded estimate).** Every rule consequent satisfies $\tilde{y}_{ij}^* \in [\underline{y}_K - 1.5\,\Delta_K,\ \overline{y}_K + 1.5\,\Delta_K]$, and interpolating consequents ($0 \le \tilde{t}_{ij} \le 1$) lie in $[\underline{y}_K, \overline{y}_K]$. The estimate $\hat{y}^*$ is a convex combination of the active consequents and lies in the same interval. Consequently $\sigma_{\mathcal{R}} \le 2\,\Delta_K$ and $C(\mathbf{x}^*) \ge \exp(-2\gamma\,\Delta_K/\sigma_y)$.

Proposition 1 guarantees that LS-DFFE cannot produce an estimate far outside the evidence it retrieved. The same property limits extrapolation beyond the observed target range: the estimate can exceed the largest neighbor target by at most $1.5\,\Delta_K$, which is one reason for the extrapolation results of Section 4.3.

**Proposition 2 (Rule error under local linearity).** Suppose that on the neighborhood the target follows an affine function of the latent code up to bounded noise: there are $\alpha \in \mathbb{R}$, $\boldsymbol{\beta} \in \mathbb{R}^d$ and $\eta \ge 0$ such that $|y_{(m)} - (\alpha + \boldsymbol{\beta}^\top \mathbf{z}_{(m)})| \le \eta$ for $m = 1, \dots, K$, and let $f^* = \alpha + \boldsymbol{\beta}^\top \mathbf{z}^*$. Then every rule whose position is not clamped ($\tilde{t}_{ij} = t_{ij}$) satisfies

$$\big|\tilde{y}_{ij}^* - f^*\big| \;\le\; \|\boldsymbol{\beta}\|_2 \, \|\mathbf{v}_i^*\|_2 \sin\theta_{ij} + \big(|1 - t_{ij}| + |t_{ij}|\big)\,\eta \;\le\; \varepsilon_{ij},$$

$$\varepsilon_{ij} = \|\boldsymbol{\beta}\|_2\, \frac{\bar{d}_K}{b} \, \ln\frac{1}{\mu_{\text{close}}^*(i)} \, \sqrt{\frac{2}{a} \ln\frac{1}{\mu_{\text{par}}(i,j)}} \;+\; 4\eta .$$

The noise factor $|1 - t_{ij}| + |t_{ij}|$ equals $1$ for interpolating rules and is at most $4$ otherwise. If all active rules are unclamped, then $|\hat{y}^* - f^*| \le \sum \pi_{ij} \varepsilon_{ij} \le \max \varepsilon_{ij}$ and $\sigma_{\mathcal{R}} \le \max \varepsilon_{ij}$, so $C(\mathbf{x}^*) \ge \exp(-\gamma \max \varepsilon_{ij} / \sigma_y)$.

Proposition 2 is the formal content of the rule semantics in Section 3.4.2. The error bound of a rule vanishes, apart from noise, as either membership degree approaches $1$: a rule whose query lies on its secant line ($\mu_{\text{par}} = 1$) and whose position is not clamped is exact for a locally linear target, whatever its distance from the anchor. A strongly firing rule is therefore a provably accurate rule under local linearity. Because the product $t$-norm makes $w_{ij}$ large only when both memberships are large, the defuzzifier puts its weight on rules with small error bounds, and when those rules dominate, their consequents must agree, which keeps consensus high. Local linearity in the latent space is exactly what the secant-consistency loss of Section 3.2 encourages, so the encoder is trained to make the premise of Proposition 2 hold.

**Proposition 3 (Support and distance).** Let $d_1 = \|\mathbf{z}^* - \mathbf{z}_{(1)}\|_2$ be the distance to the nearest case. Then

$$\rho(\mathbf{x}^*) \;\le\; S(\mathbf{x}^*) \;\le\; \max_{(i,j)} w_{ij} \;\le\; \exp\!\left(-b\,\frac{d_1}{\bar{d}_K}\right).$$

Moreover, if the $K$ neighbors are not all identical ($\bar{d}_K > 0$) and $M \ge 2$, at least two rules have positive firing strength, so $W > 0$ and $S > 0$.

Proposition 3 makes the out-of-distribution behavior of $\rho$ explicit: reliability decays at least exponentially with the distance to the nearest case. The distance is measured in units of the local spacing $\bar{d}_K$, which is the limitation discussed in Section 5: the neighbors of a distant query are themselves spread out, which inflates $\bar{d}_K$ and slows the decay.

**Proposition 4 (Invariance).** Let $\mathbf{z} \mapsto c\,\mathbf{Q}\mathbf{z} + \mathbf{u}$, with $c > 0$, $\mathbf{Q}$ orthogonal and $\mathbf{u} \in \mathbb{R}^d$, be applied to the query and to every stored case. With exact neighbor retrieval, the retrieved neighbors, all memberships, firing strengths, consequents, the estimate $\hat{y}^*$ and the score $\rho(\mathbf{x}^*)$ are unchanged.

The absolute scale, orientation and position of the latent coordinates carry no meaning of their own and differ between training runs. Proposition 4 shows that LS-DFFE's inference depends only on the shape of the neighborhood, not on these choices.

Finally, $\hat{y}^*$ is continuous in $\mathbf{z}^*$ wherever the retrieved neighbor set and the selected rules $\mathcal{R}_M$ do not change, but it can jump where the neighbor set or the top-$M$ selection changes. This is the price of local case selection, which LS-DFFE shares with $k$NN regression.

**Relation to the original DFFE.** LS-DFFE keeps the core inference of Sun and Davidson [1]: rules synthesized at query time from pairs of neighbors, closeness and parallelism preconditions combined by a $t$-norm, and weighted defuzzification of secant projections. Its fuzzy formulation differs in five respects: (i) the preconditions are evaluated in a learned latent space, with closeness normalized by the local case spacing $\bar{d}_K$, which makes the rule system invariant to similarity transformations (Proposition 4); (ii) the antecedent has two premises, without the neighbor-to-anchor closeness term, and the absolute cosine admits bidirectional extrapolation; (iii) the consequent is a clamped projection, which bounds every estimate (Proposition 1); (iv) short-baseline pairs are excluded and only the top-$M$ rules are retained; and (v) the firing strengths and consequents of the active rules are summarized in the reliability score of Section 3.5. Propositions 1–4 add guarantees on the behavior of the DFFE rule system that, to our knowledge, neither the original formulation [1] nor its extensions [3, 4] stated: bounded estimates, error bounds expressed in membership degrees, and an explicit decay of support with distance.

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

We compare LS-DFFE against **$k$NN Regressor** ($K=12$), **HistGradientBoosting**, **MC-Dropout MLP** ($p=0.15$, $30$ stochastic forward passes) [8], and exact **Gaussian Process (GP)** regression [6] (RBF + white-noise kernel with marginal-likelihood hyperparameter fitting and target normalization, subsampled to $1{,}500$ training points due to $\mathcal{O}(N^3)$ scaling). Neural models (MC-Dropout and the LS-DFFE encoder) are trained with batch size $128$; the number of epochs is chosen per dataset and model by the same rule, the lowest validation RMSE over $\{20, 45, 80, 150, 250\}$ epochs on $20\%$ of the regime-A training data (Appendix B; the test split is never used). This gives $250$ epochs for MC-Dropout on all three datasets, and $250$ (Friedman-50D) or $45$ (Superconductivity, CT Slice) for the LS-DFFE encoder. LS-DFFE uses $d = \min(32, \max(20, \lfloor D/8 \rfloor))$, $K = 12$, $M = 15$, $a = 5.0$, $b = 1.5$, $\gamma = 2.0$, loss weights $\lambda_{\text{rec}} = 0.25$, $\lambda_{\text{sup}} = 1.0$, $\lambda_{\text{sec}} = 0.5$, AdamW ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$) with cosine annealing, and an HNSW index with $32$ links per node and $ef_{\text{construction}} = ef_{\text{search}} = 64$. Baselines without an intrinsic uncertainty signal ($k$NN, HistGradientBoosting) receive a constant reliability score and therefore an OOD AUROC of $0.5$ by construction. We report **ID RMSE ($\downarrow$)**, **ID $R^2$ ($\uparrow$)**, the **Area Under the Risk-Coverage Curve (AURC $\downarrow$)**, **Extrap RMSE ($\downarrow$)**, **OOD AUROC ($\uparrow$)**, and post-training **Inference Latency (ms/query)**. AURC evaluates selective prediction: it measures how well a model's reliability score ranks its predictions by error, not whether the score is calibrated as a probability, and we use it only in that sense.

**Latency measurement.** Latency is the wall-clock time to predict the whole regime-A test split ($800$ queries for Friedman-50D, $1{,}600$ otherwise) in one batch, divided by the number of queries. For LS-DFFE it includes encoding, HNSW search, rule synthesis and the reliability score, and excludes encoder training and index construction; for MC-Dropout it includes all $30$ stochastic forward passes. All timings were taken on one machine, an NVIDIA DGX Spark used on its CPU only ($20$-core Arm CPU with $10$ Cortex-X925 and $10$ Cortex-A725 cores), with Python 3.13, PyTorch 2.15 ($20$ threads), NumPy 2.5, scikit-learn 1.9.1, and FAISS 1.16.0 (`IndexHNSWFlat`, settings above). LS-DFFE's rule synthesis runs as a per-query Python loop over NumPy operations. Against an exact (brute-force) search on the regime-A case bases, HNSW retrieves $100.00\%$, $99.96\%$ and $99.98\%$ of the true $12$ nearest neighbors on Friedman-50D, Superconductivity and CT Slice (means over seeds; at least $99.93\%$ in every run).

### 4.3 Quantitative Results

**Table 1:** Quantitative comparison across three high-dimensional benchmarks (mean ± standard deviation over five seeds). ID and Extrap RMSE are normalized by the reference scale $\sigma_{\text{ref}}$ and AURC by $\sigma_{\text{ref}}^2$ (Section 4.1), so ID and extrapolation errors share one scale per dataset. Best mean per dataset is highlighted in **bold**. The regime (B) split is defined by a target percentile and does not depend on the seed; the small Extrap RMSE variance of the deterministic baselines comes only from $\sigma_{\text{ref}}$ varying slightly across seeds. Latency is post-training inference time per query, measured in one batch (setup in Section 4.2).

| Dataset (Dims) | Model | ID RMSE $\downarrow$ | ID $R^2$ $\uparrow$ | AURC $\downarrow$ | Extrap RMSE $\downarrow$ | OOD AUROC $\uparrow$ | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Friedman-50D** ($D = 50$) | $k$NN Regressor | 0.4763 ± 0.0078 | 0.7770 ± 0.0109 | 0.2247 ± 0.0178 | 1.1499 ± 0.0063 | 0.5000 ± 0.0000 | 0.0100 ± 0.0001 |
|  | HistGradientBoosting | 0.3201 ± 0.0072 | 0.8993 ± 0.0057 | 0.1036 ± 0.0065 | 0.8207 ± 0.0045 | 0.5000 ± 0.0000 | 0.0015 ± 0.0000 |
|  | MC-Dropout MLP | **0.0763 ± 0.0027** | **0.9943 ± 0.0007** | **0.0036 ± 0.0001** | **0.3369 ± 0.0240** | 0.5745 ± 0.0246 | 0.1949 ± 0.0121 |
|  | Gaussian Process | 0.1544 ± 0.0065 | 0.9765 ± 0.0021 | 0.0118 ± 0.0013 | 0.3653 ± 0.0020 | **0.7728 ± 0.0244** | 0.0438 ± 0.0072 |
|  | **LS-DFFE (Ours)** | 0.1156 ± 0.0130 | 0.9867 ± 0.0032 | 0.0079 ± 0.0016 | 0.7340 ± 0.0116 | 0.6874 ± 0.0276 | 0.0468 ± 0.0034 |
| **Superconductivity** ($D = 81$) | $k$NN Regressor | 0.3572 ± 0.0084 | 0.8682 ± 0.0098 | 0.1198 ± 0.0127 | 1.2057 ± 0.0046 | 0.5000 ± 0.0000 | 0.0236 ± 0.0002 |
|  | HistGradientBoosting | **0.3232 ± 0.0060** | **0.8922 ± 0.0071** | 0.1021 ± 0.0118 | **1.1224 ± 0.0043** | 0.5000 ± 0.0000 | 0.0009 ± 0.0000 |
|  | MC-Dropout MLP | 0.3702 ± 0.0111 | 0.8584 ± 0.0119 | **0.0532 ± 0.0047** | 1.1497 ± 0.0361 | **0.9947 ± 0.0117** | 0.1497 ± 0.0201 |
|  | Gaussian Process | 0.4555 ± 0.0047 | 0.7860 ± 0.0101 | 0.3329 ± 0.0132 | 1.2113 ± 0.0046 | 0.9650 ± 0.0106 | 0.0474 ± 0.0056 |
|  | **LS-DFFE (Ours)** | 0.3424 ± 0.0058 | 0.8791 ± 0.0056 | 0.0535 ± 0.0033 | 1.1688 ± 0.0212 | 0.9087 ± 0.0057 | 0.0414 ± 0.0016 |
| **CT Slice** ($D = 384$) | $k$NN Regressor | 0.1863 ± 0.0304 | 0.9649 ± 0.0111 | 0.0321 ± 0.0137 | 1.6315 ± 0.0035 | 0.5000 ± 0.0000 | 0.0837 ± 0.0008 |
|  | HistGradientBoosting | 0.1578 ± 0.0126 | 0.9752 ± 0.0045 | 0.0248 ± 0.0035 | 1.9642 ± 0.0042 | 0.5000 ± 0.0000 | 0.0015 ± 0.0009 |
|  | MC-Dropout MLP | 0.0854 ± 0.0093 | 0.9927 ± 0.0016 | 0.0026 ± 0.0001 | 1.7841 ± 0.0232 | 0.9310 ± 0.0791 | 0.1550 ± 0.0068 |
|  | Gaussian Process | 0.2362 ± 0.0134 | 0.9446 ± 0.0070 | 0.0301 ± 0.0038 | **1.5869 ± 0.0034** | 0.8810 ± 0.1008 | 0.1227 ± 0.0012 |
|  | **LS-DFFE (Ours)** | **0.0497 ± 0.0234** | **0.9971 ± 0.0025** | **0.0007 ± 0.0012** | 1.8595 ± 0.0122 | **0.9593 ± 0.0164** | 0.0426 ± 0.0015 |

Table 1 shows that on the $384$-dimensional **CT Slice** manifold LS-DFFE achieves the lowest error ($\text{ID RMSE} = 0.0497$, $R^2 = 0.9971$), the best risk-coverage performance ($\text{AURC} = 0.0007$), and the highest OOD AUROC ($0.9593$), reducing ID RMSE relative to raw $k$NN by $3.7\times$, Gaussian Processes by $4.8\times$, and MC-Dropout MLP by $42\%$. On **Superconductivity**, HistGradientBoosting attains the lowest point error ($0.3232$), followed by LS-DFFE ($0.3424$), which improves on raw $k$NN ($0.3572$), MC-Dropout ($0.3702$) and the GP ($0.4555$); LS-DFFE and MC-Dropout have nearly equal AURC ($ 0.0535 \pm 0.0033$ and $0.0532 \pm 0.0047$, vs. $0.1021$ for HistGradientBoosting), and LS-DFFE's OOD AUROC of $0.9087$ is behind MC-Dropout ($0.9947$) and the GP ($0.9650$). On **Friedman-50D**, LS-DFFE ranks second in accuracy ($0.1156$), ahead of the GP ($0.1544$) but behind MC-Dropout ($0.0763$), and its AURC ranks the same way ($0.0079$ vs. $0.0118$ for the GP and $0.0036$ for MC-Dropout); the GP yields the strongest OOD separation ($0.7728$ vs. $0.6874$ for LS-DFFE), while MC-Dropout drops to $0.5745$. Because both regimes share one scale, the cost of extrapolation can be read directly: for every model, Extrap RMSE is $2.4$–$37\times$ its ID RMSE, and it exceeds one reference standard deviation for all models on Superconductivity and CT Slice. Target-boundary extrapolation is LS-DFFE's main weakness: its first-order secant projection is outperformed by the smooth global models on Friedman-50D ($0.7340$ vs. $0.3369$ for MC-Dropout and $0.3653$ for the GP) and on CT Slice ($1.8595$ vs. $1.5869$ for the GP and $1.6315$ for $k$NN), while on Superconductivity it ranks third, close behind HistGradientBoosting and MC-Dropout ($1.1688$ vs. $1.1224$ and $1.1497$). Under the held-out protocol of Section 4.1 no method attains a perfect OOD AUROC on all three benchmarks.

Figure 2 shows where the AURC differences come from. A risk-coverage curve plots the error of the predictions a model is most confident about, as the share of predictions it answers grows; AURC is the area under it. Models without a reliability signal (kNN, HistGradientBoosting) answer in arbitrary order, so their curves are flat at their overall error. On **CT Slice**, LS-DFFE has the lowest risk at every coverage from $10\%$ upward. Its risk rises again at the lowest coverages because of a single confidently wrong query in one seed (squared error $1.07\,\sigma_{\text{ref}}^2$, in the top $2\%$ of $\rho$), and it jumps at full coverage because the least reliable queries carry a large share of the error: in two of the five seeds, the least reliable $1\%$ of queries account for more than three quarters of the squared error. On **Superconductivity**, MC-Dropout has the lower risk among its most confident $55\%$ of predictions and LS-DFFE from about $60\%$ coverage onward, so their AURC values are nearly equal. The GP's curve falls with coverage: its most confident predictions are its least accurate on this dataset (risk $0.50$ at $5\%$ coverage vs. $0.21$ overall). On **Friedman-50D**, MC-Dropout has the lowest risk throughout, and LS-DFFE is below the GP at every coverage.

![Risk-coverage curves](figures/fig2_risk_coverage.svg)

**Figure 2:** Risk-coverage curves on the regime-A test split: mean squared error of the most reliable fraction of predictions (normalized by $\sigma_{\text{ref}}^2$, log scale) against that fraction, averaged over five seeds. AURC in Table 1 is the area under each curve. kNN and HistGradientBoosting have a constant reliability score, so their order is arbitrary.

Figure 3 examines $\rho$ directly. In panel (a), the mean absolute error falls monotonically from the least to the most reliable fifth of the in-distribution test queries on all three datasets; the least reliable fifth has $2.0\times$ (Friedman-50D), $3.7\times$ (Superconductivity) and $9.1\times$ (CT Slice) the error of the most reliable fifth (averages over seeds; ranges $1.9$–$2.2$, $3.4$–$4.3$ and $5.9$–$11.5$). Panel (b) shows the score distributions behind the OOD AUROC of Table 1: on CT Slice and Superconductivity the held-out cluster receives clearly lower $\rho$, whereas on Friedman-50D the two distributions overlap substantially, the limitation discussed in Section 5.

![Reliability and error](figures/fig3_reliability.svg)

**Figure 3:** (a) Mean absolute error of LS-DFFE per quintile of $\rho$ on the regime-A test split, relative to the dataset's mean absolute error (mean ± standard deviation over five seeds). (b) Distribution of $\rho$ in regime C for held-out in-distribution queries and for the held-out feature cluster, pooled over five seeds; the lowest $0.5\%$ of scores are pooled into the first bin. AUROC values are the means of Table 1.

### 4.4 Ablation Study

**Table 2:** Component ablation on Superconductivity (mean ± standard deviation over five seeds; metrics normalized as in Table 1; all other hyperparameters as in Section 4.2).

| Dataset | Model | ID RMSE $\downarrow$ | ID $R^2$ $\uparrow$ | AURC $\downarrow$ | Extrap RMSE $\downarrow$ | OOD AUROC $\uparrow$ | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Superconductivity | Unsupervised AE ($\lambda_{\text{sup}}=0$, $d=5$) | 0.3667 ± 0.0076 | 0.8613 ± 0.0072 | 0.0579 ± 0.0053 | 1.2491 ± 0.0229 | 0.7388 ± 0.0518 | 0.0390 ± 0.0012 |
|  | **LS-DFFE** ($\lambda_{\text{sup}}=1$, $d=20$) | 0.3424 ± 0.0058 | 0.8791 ± 0.0056 | **0.0535 ± 0.0033** | 1.1688 ± 0.0212 | 0.9087 ± 0.0057 | 0.0398 ± 0.0007 |
|  | w/o secant loss ($\lambda_{\text{sec}}=0$) | **0.3342 ± 0.0087** | **0.8849 ± 0.0037** | 0.0588 ± 0.0050 | **1.0970 ± 0.0162** | **0.9270 ± 0.0073** | 0.0405 ± 0.0019 |
|  | + neighbor-to-anchor closeness ($b_2=1.5$) | 0.3720 ± 0.0056 | 0.8573 ± 0.0061 | 0.0611 ± 0.0051 | 1.1855 ± 0.0351 | 0.9144 ± 0.0028 | 0.0401 ± 0.0008 |

Replacing an unsupervised secant autoencoder ($\lambda_{\text{sup}}=0, d=5$) with the supervised linear-probed encoder ($\lambda_{\text{sup}}=1.0, d=20$) reduces ID RMSE from $0.3667$ to $0.3424$ ($6.6\%$), lowers AURC from $0.0579$ to $0.0535$, improves Extrap RMSE from $1.2491$ to $1.1688$, and raises OOD AUROC from $0.7388$ to $0.9087$. Adding the neighbor-to-anchor closeness precondition ($b_2 = 1.5$) to the rule antecedent degrades ID RMSE by $8.6\%$ ($0.3720$) and worsens AURC ($0.0611$), which motivates the two-term firing strength of Section 3.4.3; the same trend was observed on Friedman-50D. With the current weight $\lambda_{\text{sec}} = 0.5$, the secant-consistency regularizer has a mixed effect: removing it slightly lowers ID RMSE ($0.3342 \pm 0.0087$ vs. $0.3424 \pm 0.0058$) and improves extrapolation ($1.0970$) and OOD detection ($0.9270$), but worsens the risk-coverage performance ($\text{AURC} = 0.0588$ vs. $0.0535$). A systematic study of $\lambda_{\text{sec}}$ and the neighborhood size used to form secant triplets is left for future work.

### 4.5 Explanation Case Study: Superconductivity

Every LS-DFFE prediction comes with a rule trace that names the anchor and direction cases, their firing strengths, and the interpolation or extrapolation mode of each rule. Because the prediction is by construction the weighted average of the active rule consequents (Section 3.4.3), this trace is the model's actual computation rather than a post-hoc approximation of it: summing the traced rule outputs reproduces every one of the $8{,}000$ test predictions below (five seeds) to within $4 \times 10^{-6}$ K, i.e. single-precision rounding. Each stored case carries the identifier of its source record (Section 3.3), so a rule can be resolved to real materials: their chemical formulas, measured critical temperatures, and feature values. We use the regime-A model of seed $0$ ($6{,}400$ stored cases, $1{,}600$ held-out queries, test RMSE $11.86$ K); all values are in kelvin. The statistics below were consistent across all five seeds, and ranges are given where relevant. After curation (Section 4.1) no test query coincides with a stored case, so every prediction is formed by rules.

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

The first query, a cobalt-doped BaFe$_2$As$_2$ superconductor, is explained by two compositions from the same doping series that differ from it only in the third decimal of the Co content (latent distances $0.009$ and $0.019$; no feature differs by more than $0.012$ training standard deviations). Their critical temperatures ($17.1$ and $15.8$ K) bracket the prediction, all $15$ rule outputs lie between $14.3$ and $16.9$ K, consensus is high ($C = 0.949$), and the prediction is off by $1.5$ K. The explanation can be checked directly against the source records: the model predicts by interpolating along the Co doping series. Whether such explanations are useful to domain experts in practice has not been evaluated here (Section 5).

The second query, an unusual titanium-containing cuprate, has no close case ($\mu_{\text{close}}^* \le 0.20$, hence low support $S = 0.030$). Its weight is spread over nine cuprates from several structural families whose critical temperatures range from $5.5$ to $105.2$ K, and the rule outputs range from $10.7$ to $53.9$ K, which lowers consensus to $C = 0.535$. Its strongest rule reads

> IF $\mathbf{z}^*$ is close to case #7366 (LaBaCaCu$_{2.5}$P$_{0.5}$O$_9$, $T_c = 20.0$ K) AND $(\mathbf{z}^* - \mathbf{z}_{7366})$ is parallel to $(\mathbf{z}_{6788} - \mathbf{z}_{7366})$ (Pb$_{0.5}$Cd$_{0.5}$Sr$_{1.8}$Eu$_{1.6}$Ce$_{0.6}$Cu$_2$O$_9$, $27.2$ K) THEN $T_c \approx 24.3$ K
> ($\mu_{\text{close}}^* = 0.140$, $\mu_{\text{par}} = 0.369$, $t = 0.59$, interpolation, weight share $11.4\%$),

and the source records show why closeness is weak: the query differs from #7366 by up to $1.5$ training standard deviations, mostly in thermal-conductivity and density statistics. The prediction misses by $8.2$ K; both factors of $\rho$ signal in advance that it should not be trusted, and the trace shows that the reason is the absence of chemically similar materials in the case base.

### 4.6 Controlled Input-Dimension Study

The benchmarks of Table 1 differ in more than their dimension, so they cannot show how input dimension alone affects LS-DFFE. We therefore hold one regression problem fixed and vary only the number of input dimensions $D \in \{10, 20, 50, 100, 200, 500\}$. The problem is Friedman #1 [18]: the same $4{,}000$ samples of $10$ uniform variables ($5$ informative) and the same targets in every run. Two embeddings bring these samples to $D$ dimensions:

* **Projected:** $\mathbf{x} = \mathbf{P}^\top \mathbf{x}_{\text{core}} + 0.05\,\boldsymbol{\epsilon}$ with a random Gaussian $\mathbf{P} \in \mathbb{R}^{10 \times D}$. Every input feature mixes all ten variables, as the correlated histogram features of CT Slice do. At $D = 50$ this is exactly the Friedman-50D dataset, and the sweep reproduces its Table 1 results.
* **Distractors:** the ten original variables followed by $D - 10$ independent uniform features that are unrelated to the target. The informative signal is confined to $5$ of the $D$ features.

All five models keep their Friedman-50D settings for every $D$ (Section 4.2; no per-$D$ tuning). Each configuration is evaluated over five seeds on regime A (ID RMSE, normalized by the target standard deviation) and regime C (OOD AUROC), with the protocol of Section 4.1. Figure 4 shows the results, and Appendix D lists them.

![Input-dimension study](figures/fig4_dimension.svg)

**Figure 4:** ID RMSE (log scale) and OOD AUROC against the input dimension $D$ for one fixed Friedman #1 problem, with the informative variables projected into all $D$ features (top) or accompanied by $D - 10$ irrelevant features (bottom). Mean ± standard deviation over five seeds; $k$NN and HistGradientBoosting have a constant reliability score (OOD AUROC $0.5$) and are omitted from the AUROC panels.

**Projected embedding.** Here additional dimensions carry redundant views of the same ten variables, and LS-DFFE's error stays nearly constant from $D = 50$ to $D = 200$ ($0.116$, $0.112$, $0.116$) and rises moderately at $D = 500$ ($0.162$). Retrieving neighbors in the learned latent space instead of the input space reduces the error by $3.5$–$4.2\times$ relative to $k$NN for $D = 20$–$200$ ($2.7\times$ at $D = 500$). LS-DFFE ranks second to MC-Dropout for $D = 10$–$100$ and at $D = 500$, and close to the GP at $D = 200$ ($0.116$ vs. $0.107$), while the GP becomes unstable at $D = 500$ ($0.648 \pm 0.504$). Its OOD AUROC stays between $0.67$ and $0.74$ at every $D$ and is the highest of all models at $D = 500$ ($0.703$).

**Distractor embedding.** When most features are irrelevant, every distance-based or neural model degrades as $D$ grows: LS-DFFE from $0.101$ to $0.586$, MC-Dropout from $0.061$ to $0.560$, $k$NN from $0.432$ to $0.952$, and the GP falls back to predicting the mean from $D = 50$ ($1.010$). HistGradientBoosting, whose splits ignore irrelevant features, is almost unaffected ($0.138$ to $0.159$) and is the most accurate model from $D = 100$. LS-DFFE remains $1.5$–$4.3\times$ more accurate than $k$NN, so the encoder suppresses part of the noise, but with $3{,}200$ training cases it does not isolate the five informative variables among hundreds of distractors. Longer training does not help: on a validation split, $250$ epochs remained the best or nearly best budget for both neural models up to $D = 500$. The OOD AUROC of all models falls to about $0.5$ from $D = 50$ onward. In this embedding the held-out $k$-means cluster is determined mostly by the irrelevant features, so it is not a meaningful out-of-distribution set for a model that learns to ignore them; LS-DFFE's support then hardly differs between held-out and retained clusters (AUROC $0.47$–$0.50$).

The study therefore qualifies the motivation of this paper. LS-DFFE handles high input dimension when the information is spread over many correlated features, the situation of CT Slice and Friedman-50D, where the learned latent space makes neighborhood geometry meaningful again. It does not by itself solve sparse high-dimensional problems in which a few relevant features are hidden among many irrelevant ones; there, models with built-in feature selection are more accurate.

---

## 5. Discussion and Limitations

Comparing results across **CT Slice** ($384$D) and **Superconductivity** ($81$D) reveals a clear geometric distinction. On continuous manifolds where tangent planes vary smoothly, secant-based fuzzy projection outperforms both deep networks and tree ensembles. On heterogeneous tabular data with discrete chemical thresholds, axis-aligned trees retain an edge in raw point error ($0.3232$ vs. $0.3424$), while LS-DFFE and MC-Dropout have the lowest AURC ($ 0.0535$ and $0.0532$ vs. $0.1021$ for the trees) and a usable OOD signal ($0.9087$ vs. $0.5000$ for the trees by construction), although MC-Dropout and the GP separate held-out clusters better on this dataset. Several limitations stand out. First, boundary extrapolation is a first-order local linear approximation rather than a global nonlinear curve, and by Proposition 1 it cannot move more than $1.5\,\Delta_K$ beyond the largest neighbor target; it is weaker than the smooth global models on Friedman-50D and CT Slice, though comparable to them on Superconductivity. Second, $\mu_{\text{close}}^*$ is normalized by the local neighborhood scale $\bar{d}_K$; because the retrieved neighbors of a distant query are themselves spread out, the support score decays more slowly than the absolute distance would suggest (Proposition 3 bounds it in units of $\bar{d}_K$), which limits OOD separation on Friedman-50D ($0.6874$). Normalizing by a global case-base distance scale is a natural remedy. Third, a case base can contain identical inputs with conflicting targets, as raw Superconductivity does; LS-DFFE then averages the matching cases and lowers $\rho$ by their disagreement (Section 3.3), but such duplicates are better resolved by curation before indexing (Section 4.1). Fourth, LS-DFFE inherits the limits of its encoder on sparse high-dimensional problems: in the controlled study of Section 4.6, when $5$ informative variables are hidden among up to $495$ irrelevant features, its error grows about sixfold, and gradient-boosted trees, which select features, are more accurate; a sparsity penalty or feature gating in the encoder is a natural remedy. Fifth, the present formulation handles a single continuous target $y \in \mathbb{R}$; problems with several outputs, such as multi-property prediction or pose estimation, currently require one model per output. Sixth, explanations are expressed in terms of cases rather than features: closeness and parallelism are measured in the learned latent space, so feature-level attributions must be read off the identified source records, as in Section 4.5. Finally, the evidence is limited to public benchmark datasets: we have not evaluated the usefulness of the explanations with domain experts, nor the behavior of LS-DFFE in a deployed decision process, and applications in such settings remain potential rather than demonstrated. Regarding practical trade-offs, batched inference took $0.04$–$0.05$ ms per query at the case-base sizes tested ($3{,}200$–$6{,}400$ cases; Section 4.2). We did not measure how latency grows with $N$, and HNSW offers no worst-case guarantee, so the behavior on much larger case bases remains to be verified; storing the encoded latent vectors $\mathcal{Z} \in \mathbb{R}^{N \times d}$ also requires more memory than a parametric model's weights when $N$ is very large.

---

## 6. Conclusion

Three decades after Sun and Davidson [1] introduced DFFE, its core reasoning loop—retrieving real neighboring cases at inference time and synthesizing transparent `IF–THEN` rules from them—addresses two requirements often raised for interpretable regression: predictions that can be traced to evidence, and a signal when evidence is lacking. **LS-DFFE** makes this reasoning practical on high-dimensional data whose information is spread over many correlated features, by evaluating the rules in a supervised, secant-consistent latent space, retrieving cases with HNSW search, and summarizing each rule set in a geometric reliability score $\rho(\mathbf{x}^*)$. We gave the fuzzy memberships an explicit meaning and proved that the rule system produces bounded estimates, that the error of a rule under local linearity is bounded by its membership degrees, that support decays exponentially with the distance to the nearest case, and that inference is invariant to similarity transformations of the latent space. The experiments support positioning LS-DFFE as an interpretable alternative rather than a universally more accurate regressor. Its accuracy is competitive with established black-box models, and best on the $384$-dimensional benchmark; its reliability score has the best or jointly best risk-coverage performance on both real-world datasets and ranks predictions by their error; and its explanations are exact and resolve to a small number of real records, such as neighboring compositions in a superconductor doping series. Its main weakness is extrapolation beyond the observed target range, where smooth global models are more accurate. Future work will address this with higher-order or globally informed extrapolation rules, study the secant-consistency weight and globally normalized closeness scales for stronger OOD separation, add feature selection or sparsity to the encoder for problems in which few of many input features are relevant (Section 4.6), evaluate the usefulness of the explanations with domain experts, extend LS-DFFE to vector-valued targets $\mathbf{y} \in \mathbb{R}^m$ with a multi-output readout, vector secant slopes and a consensus measure across output dimensions, and combine $\rho(\mathbf{x}^*)$ with conformal prediction intervals.

---

## Data and Code Availability

All datasets used in this study are publicly available. Friedman-50D is generated synthetically with `make_friedman1` from scikit-learn ($4{,}000$ samples, $10$ informative variables, noise $0.1$), followed by a fixed random linear projection to $50$ dimensions with additive Gaussian noise (generation seed $42$). The Superconductivity dataset [19] and the CT Slice Localization dataset [20] are obtained from the UCI Machine Learning Repository through OpenML [21] (data IDs $43174$ and $46300$); the chemical formulas used in Section 4.5 come from the `unique_m.csv` file of the UCI distribution (dataset $464$), which is row-aligned with the OpenML version. The duplicate curation of Section 4.1 is performed by the released code, so no modified copies of the data need to be distributed.

The reference implementation of LS-DFFE, the baseline configurations, and the scripts that reproduce every table, figure and the case study of this paper (`main.py`, `ablation.py`, `train_encoder.py`, `explain.py`, `epoch_sweep.py`, `dim_sweep.py`, `figures.py`) are openly available under the MIT licence at <https://github.com/wsun99/ls-dffe>, together with the per-seed raw results.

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
|  | **LS-DFFE (Ours)** | 11.547 ± 0.191 | 60.910 ± 4.131 | 39.418 ± 0.831 |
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

## Appendix C. Proofs of Section 3.6

Throughout, the query is in the regular case of Section 3.5 ($\mathbf{z}^* \ne \mathbf{z}_{(1)}$, $W > 0$), arithmetic is exact ($\delta = 0$), and $\pi_{ij} = w_{ij}/W$, so $\pi_{ij} \ge 0$ and $\sum_{\mathcal{R}_M} \pi_{ij} = 1$.

**Proof of Proposition 1.** Write $\tilde{y}_{ij}^* = y_{(i)} + \tilde{t}_{ij}(y_{(j)} - y_{(i)})$ with $\tilde{t}_{ij} \in [-1.5, 2.5]$, and assume $y_{(j)} \ge y_{(i)}$ (the other case is symmetric). The consequent is affine and increasing in $\tilde{t}_{ij}$, so it lies between its values at the two clamping limits: $y_{(i)} - 1.5\,(y_{(j)} - y_{(i)}) \ge \underline{y}_K - 1.5\,\Delta_K$ and $y_{(j)} + 1.5\,(y_{(j)} - y_{(i)}) \le \overline{y}_K + 1.5\,\Delta_K$. For $\tilde{t}_{ij} \in [0, 1]$ the consequent is a convex combination of $y_{(i)}$ and $y_{(j)}$ and lies in $[\underline{y}_K, \overline{y}_K]$. Since $\hat{y}^* = \sum \pi_{ij} \tilde{y}_{ij}^*$ is a convex combination, it lies in any interval that contains all consequents. The consequents lie in an interval of length $4\,\Delta_K$, and the standard deviation of any distribution on an interval is at most half its length (Popoviciu's inequality), so $\sigma_{\mathcal{R}} \le 2\,\Delta_K$; the bound on $C$ follows because $C$ is decreasing in $\sigma_{\mathcal{R}}$. $\square$

**Proof of Proposition 2.** Write $y_{(m)} = \alpha + \boldsymbol{\beta}^\top \mathbf{z}_{(m)} + e_m$ with $|e_m| \le \eta$. Then $y_{(j)} - y_{(i)} = \boldsymbol{\beta}^\top \mathbf{v}_{ij} + e_j - e_i$ and, for an unclamped rule,

$$\tilde{y}_{ij}^* - f^* = \boldsymbol{\beta}^\top\big(\mathbf{z}_{(i)} + t_{ij}\mathbf{v}_{ij} - \mathbf{z}^*\big) + (1 - t_{ij})\,e_i + t_{ij}\,e_j = -\boldsymbol{\beta}^\top \mathbf{v}_\perp + (1 - t_{ij})\,e_i + t_{ij}\,e_j,$$

where $\mathbf{v}_\perp = \mathbf{v}_i^* - t_{ij}\mathbf{v}_{ij}$ is the component of $\mathbf{v}_i^*$ orthogonal to $\mathbf{v}_{ij}$ (by the definition of $t_{ij}$), with $\|\mathbf{v}_\perp\|_2 = \|\mathbf{v}_i^*\|_2 \sin\theta_{ij}$. The Cauchy–Schwarz and triangle inequalities give the first bound. For the second, invert the memberships: $\|\mathbf{v}_i^*\|_2 = (\bar{d}_K/b)\ln(1/\mu_{\text{close}}^*(i))$ and $1 - |\cos\theta_{ij}| = (1/a)\ln(1/\mu_{\text{par}}(i,j))$, and use $\sin^2\theta = (1 - |\cos\theta|)(1 + |\cos\theta|) \le 2(1 - |\cos\theta|)$. Finally $|1 - t| + |t| = 1$ for $t \in [0, 1]$ and $|1 - t| + |t| = |1 - 2t| \le 4$ for $t \in [-1.5, 0) \cup (1, 2.5]$. If all active rules satisfy $|\tilde{y}_{ij}^* - f^*| \le \varepsilon_{ij}$, the convex combination gives $|\hat{y}^* - f^*| \le \sum \pi_{ij}\varepsilon_{ij} \le \max \varepsilon_{ij}$, and since the weighted mean $\hat{y}^*$ minimizes the weighted mean squared deviation, $\sigma_{\mathcal{R}}^2 = \sum \pi_{ij}(\tilde{y}_{ij}^* - \hat{y}^*)^2 \le \sum \pi_{ij}(\tilde{y}_{ij}^* - f^*)^2 \le \max \varepsilon_{ij}^2$. $\square$

**Proof of Proposition 3.** Because $C \le 1$, $\rho \le S$, and a mean is at most the maximum, so $S \le \max w_{ij}$. Since $\mu_{\text{par}} \le 1$, $w_{ij} \le \mu_{\text{close}}^*(i)$, and $\mu_{\text{close}}^*$ is decreasing in $\|\mathbf{v}_i^*\|_2 \ge d_1$, so $w_{ij} \le \exp(-b\,d_1/\bar{d}_K)$. For the second statement, let $m^\dagger$ maximize $\|\mathbf{z}_{(m)} - \mathbf{z}_{(1)}\|_2$. A maximum is at least the mean, so $\|\mathbf{v}_{1 m^\dagger}\|_2 \ge \bar{d}_K > 0.25\,\bar{d}_K$, and neither $(1, m^\dagger)$ nor $(m^\dagger, 1)$ is excluded as a short baseline. Their firing strengths are products of exponentials and hence positive, so the $M \ge 2$ strongest rules include at least two with positive weight. $\square$

**Proof of Proposition 4.** Distances between latent points are multiplied by $c$, so the neighbor ranking, and with exact retrieval the neighbor set, is unchanged, and $\bar{d}_K$, $\|\mathbf{v}_i^*\|_2$ and $\|\mathbf{v}_{ij}\|_2$ are all multiplied by $c$. The ratios entering $\mu_{\text{close}}^*$ and the short-baseline test are therefore unchanged. Inner products are multiplied by $c^2$, so $\cos\theta_{ij}$, $\mu_{\text{par}}$ and $t_{ij}$ are unchanged. The targets are not transformed, so the consequents, firing strengths, shares, $\hat{y}^*$, $\sigma_{\mathcal{R}}$, $\sigma_y$ and hence $S$, $C$ and $\rho$ are unchanged; the exact-match test $\|\mathbf{z}^* - \mathbf{z}_{(1)}\|_2 = 0$ is also unaffected. $\square$

## Appendix D. Input-Dimension Study

**Table D1:** ID RMSE (normalized by the target standard deviation) in the input-dimension study of Section 4.6 (mean ± standard deviation over five seeds; best mean per row in **bold**). Projected $D = 50$ is the Friedman-50D dataset of Table 1.

| Embedding | $D$ | LS-DFFE (Ours) | $k$NN Regressor | HistGradientBoosting | MC-Dropout MLP | Gaussian Process |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Projected** | 10 | 0.392 ± 0.012 | 0.558 ± 0.008 | 0.490 ± 0.011 | **0.317 ± 0.008** | 0.395 ± 0.009 |
|  | 20 | 0.155 ± 0.018 | 0.542 ± 0.010 | 0.415 ± 0.010 | **0.103 ± 0.004** | 0.169 ± 0.005 |
|  | 50 | 0.116 ± 0.013 | 0.476 ± 0.008 | 0.320 ± 0.007 | **0.076 ± 0.003** | 0.154 ± 0.007 |
|  | 100 | 0.112 ± 0.014 | 0.474 ± 0.007 | 0.291 ± 0.011 | **0.076 ± 0.003** | 0.124 ± 0.006 |
|  | 200 | 0.116 ± 0.011 | 0.464 ± 0.006 | 0.238 ± 0.007 | **0.079 ± 0.009** | 0.107 ± 0.005 |
|  | 500 | 0.162 ± 0.028 | 0.437 ± 0.009 | 0.206 ± 0.010 | **0.098 ± 0.009** | 0.648 ± 0.504 |
| **Distractors** | 10 | 0.101 ± 0.015 | 0.432 ± 0.009 | 0.138 ± 0.002 | **0.061 ± 0.006** | 0.080 ± 0.002 |
|  | 20 | 0.195 ± 0.011 | 0.613 ± 0.016 | 0.140 ± 0.002 | **0.061 ± 0.006** | 0.271 ± 0.006 |
|  | 50 | 0.240 ± 0.018 | 0.770 ± 0.015 | 0.148 ± 0.004 | **0.090 ± 0.003** | 1.010 ± 0.027 |
|  | 100 | 0.474 ± 0.027 | 0.848 ± 0.020 | **0.152 ± 0.004** | 0.153 ± 0.008 | 1.010 ± 0.027 |
|  | 200 | 0.599 ± 0.007 | 0.899 ± 0.025 | **0.155 ± 0.004** | 0.461 ± 0.011 | 1.010 ± 0.027 |
|  | 500 | 0.586 ± 0.013 | 0.952 ± 0.022 | **0.159 ± 0.006** | 0.560 ± 0.011 | 1.010 ± 0.027 |

**Table D2:** OOD AUROC in the same study. $k$NN and HistGradientBoosting have a constant reliability score and an AUROC of $0.5$ by construction. AURC values and per-seed results are in `results/dim_sweep_raw.csv`.

| Embedding | $D$ | LS-DFFE (Ours) | $k$NN Regressor | HistGradientBoosting | MC-Dropout MLP | Gaussian Process |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Projected** | 10 | 0.741 ± 0.080 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.617 ± 0.070 | **0.821 ± 0.081** |
|  | 20 | 0.699 ± 0.034 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.529 ± 0.048 | **0.787 ± 0.030** |
|  | 50 | 0.687 ± 0.028 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.575 ± 0.025 | **0.773 ± 0.024** |
|  | 100 | 0.680 ± 0.018 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.606 ± 0.066 | **0.758 ± 0.013** |
|  | 200 | 0.673 ± 0.049 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.608 ± 0.085 | **0.751 ± 0.018** |
|  | 500 | **0.703 ± 0.027** | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.560 ± 0.066 | 0.600 ± 0.137 |
| **Distractors** | 10 | 0.648 ± 0.018 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.621 ± 0.077 | **0.746 ± 0.011** |
|  | 20 | 0.521 ± 0.036 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.556 ± 0.059 | **0.644 ± 0.012** |
|  | 50 | 0.466 ± 0.015 | 0.500 ± 0.000 | 0.500 ± 0.000 | **0.535 ± 0.030** | 0.502 ± 0.002 |
|  | 100 | 0.477 ± 0.018 | 0.500 ± 0.000 | 0.500 ± 0.000 | **0.592 ± 0.034** | 0.500 ± 0.000 |
|  | 200 | 0.476 ± 0.030 | 0.500 ± 0.000 | 0.500 ± 0.000 | **0.518 ± 0.030** | 0.500 ± 0.000 |
|  | 500 | 0.496 ± 0.019 | 0.500 ± 0.000 | 0.500 ± 0.000 | **0.543 ± 0.048** | 0.500 ± 0.000 |
