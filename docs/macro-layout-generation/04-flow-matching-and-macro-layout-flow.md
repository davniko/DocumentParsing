# 04 — Flow Matching Foundations, `MacroLayoutFlow` (v1), `MacroLayoutDiTFlow` (v3) & Multi-Page DiT (v4)

This guide is a complete, first-principles walkthrough of **Flow Matching** and how our learned layout generators evolved from a flat MLP flow (`v1`) to our current **21-slot AdaLN-Zero Diffusion Transformer (`MacroLayoutDiTFlow`, v3)** and **Two-Stage Multi-Page Flow (`ContinuationPageDiTFlow`, v4)**.

It is written for a reader who already understands Autoencoders and VAEs (see [02 — `MacroLayoutCVAE` Foundations](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/02-cvae-math-realizer-and-gates.md)) and wants to build genuine intuition for:
- **Where Flow Matching comes from** in the generative modeling lineage (and how it relates to VAEs, Normalizing Flows, and Diffusion),
- **How to *think* about Flow Matching** visually and physically—and what every equation actually *means* and *does*,
- **Why** Optimal-Transport Conditional Flow Matching (OT-CFM) works so well on structured 2D document layouts,
- **How** `MacroLayoutDiTFlow` (v3) improves on the flat `MacroLayoutFlow` MLP (v1) via cross-slot self-attention, AdaLN-Zero, presence-masked transport, exact Flow Inpainting, and `FlowEdit`, and
- **How** the exact same DiT Flow engine extends to coherent `1–5`-page documents in `v4`.

Primary code references:
- Page-0 Flow & DiT Flow (`MacroLayoutFlow`, `MacroLayoutDiTFlow`, Inpainting, `FlowEdit`): [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py)
- Page-0 Schema (`148-D` / `258-D` 21-slot codec & projection): [`schema.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/schema.py)
- Stage-2 Multi-Page Continuation Flow (`PageSequencePrior`, `ContinuationPageDiTFlow`): [`continuation_flow.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py), [`continuation_schema.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_schema.py)
- Figure generator (reproducible 300-DPI mathematical simulations): [`generate_flow_matching_diagrams.py`](file:///d:/Projects/DocumentParsing/scripts/generate_flow_matching_diagrams.py)

---

## 1. Where Flow Matching Comes From (And Why We Moved Beyond CVAEs)

### 1.1 The Five-Step Lineage of Deep Generative Models

Flow Matching did not appear out of thin air—it is the synthesis of a decade of trade-offs between **training simplicity**, **expressive power**, and **sampling speed**:

| Generation Family | Core Mechanism | Training Signal | Strengths | Core Limitation |
|---|---|---|---|---|
| **1. Variational Autoencoder (VAE / CVAE)** | Single-shot decode $z \sim p(z \mid c) \mapsto \hat{x}$ through a low-dim bottleneck | Reconstruction loss + KL penalty | Very fast 1-step sampling; compact latent space | **Mean regression & variance shrinkage:** single pass + KL blurs sharp multi-modal distributions into their average |
| **2. Discrete Normalizing Flows** *(RealNVP, Glow)* | Stack $K$ invertible layers $f_K \circ \dots \circ f_1(x_0)$ with tractable Jacobian determinants | Exact log-likelihood via change-of-variables | Exact density; zero bottleneck compression | Every layer must be algebraically invertible with cheap Jacobian → **cripples network architecture** |
| **3. Continuous Normalizing Flows (CNFs)** *(Neural ODEs, Chen 2018)* | Replace discrete layers with an unconstrained smooth velocity field $\frac{dx}{dt} = v_\theta(x, t)$ | Backprop *through* an ODE solver + trace estimator | Arbitrary unconstrained neural architecture; smooth continuous transport | **Painfully slow to train:** must simulate ODE forward & backward on every minibatch |
| **4. Score-Based Diffusion** *(DDPM / VP-SDE, Ho 2020; Song 2021)* | Corrupt data with Gaussian noise schedule, train network to predict noise / score $\nabla_x \log p_t(x)$ | **Simulation-free** supervised MSE on noisy pairs | Stable, ultra-sharp multi-modal samples; unconstrained architecture | **Curved stochastic trajectories:** variance-preserving noise schedules bend paths and require `50–1,000` denoising steps |
| **5. Optimal-Transport Flow Matching (OT-CFM)** *(Lipman 2023; Tong 2024)* | Directly regress $v_\theta(x_t, t)$ onto **straight linear velocities** $x_1 - x_0$ between OT-paired noise & data | **Simulation-free** supervised MSE on linear interpolants | **Best of all worlds:** unconstrained architecture (MLP or DiT), zero bottleneck/KL, **nearly straight paths**, crisp multi-modal tails in **`16–24` deterministic steps** | Requires `NFE = 24–48` forward passes at sampling (still `< 0.5 s` for 650 layouts on GPU!) |

**Takeaway:** Think of Flow Matching as **keeping the clean continuous ODE of CNFs**, **keeping the simulation-free supervised MSE training of Diffusion**, and **replacing curved stochastic diffusion paths with straight optimal-transport highways**.

### 1.2 Forensic Evidence From Our Track 3 CVAE Audit

Before building `MacroLayoutFlow`, we probed `MacroLayoutCVAE` (`818,513` params) against all `1,217` real blueprints and uncovered three structural limits baked into the CVAE paradigm itself:

1. **The KL–Variance Tug-of-War (`0.672×` Variance Shrinkage):**
   Forcing a `145-D` layout through a `32-D` diagonal Gaussian bottleneck $q_\phi(z \mid x, c)$ regularized toward $p_\psi(z \mid c)$ pulls stochastic single-shot reconstructions toward the **conditional mean** of nearby modes. Even with free bits ($\lambda_{\text{fb}} = 0.15$) and cyclical annealing ($\beta_{\max} = 0.08$), CVAE samples retained only **`67.2%`** of real active-dimension standard deviation (`p50 = 0.712×`), clipping rare boutique margins, asymmetric gutters, and non-standard B/L placements.
2. **Unimodal Gaussian Bottleneck vs. Multi-Modal Document Topologies:**
   Under a single condition $c$ (e.g., *"1-page, 1-container forwarder HBL"*), real Bills of Lading split into **genuinely disconnected structural modes**: a narrow ruled 2-column liner grid, a wide open-text FIATA header with a top-left B/L box, or a compact US Letter unified-upper form. A unimodal Gaussian latent smears probability mass across the empty "dead zone" between modes (Panel A of Figure 1 below).
3. **Unencoded Global Page Structure:**
   The `145-D` CVAE vector assumed a fixed portrait A4 canvas (`aspect_ratio = 0.707`, `sd = 0.000` vs. real `sd = 0.038`), omitted upper-half topology (`quadrant_split` vs. `unified_upper`), and did not model page-0 OCR region density.

**The core question:** Can we generate layouts directly in full data space—with **zero bottleneck compression, zero KL penalty, sharp multi-modal fidelity, and exact geometric control**? That is what OT-CFM delivers.

---

## 2. How to Think About Flow Matching: Intuition First, Then Exact Math

Before staring at integrals, build **three complementary mental models** of what Flow Matching is doing. Once these three pictures click, every equation below becomes obvious.

![How to Think About Flow Matching: Continuous Transport, Vector Fields & Conditional Averaging](figures/fig01_generative_paradigms_and_flow_field.png)

### 2.1 Three Mental Models That Make Flow Matching Click

#### Mental Model 1 — Ink Droplets in a River Current (The Physics View)
Imagine pouring a circular cloud of blue ink droplets onto a table at time $t = 0$. Every droplet is a random noise point $x_0 \in \mathbb{R}^D$ drawn from a simple Gaussian cloud $p_0$. Now turn on a smooth, time-varying **river current**—a vector field $v_\theta(x, t, c) \in \mathbb{R}^D$ that tells every droplet which direction and how fast to drift at location $x$ and clock time $t \in [0, 1]$:

- Where the current's arrows **converge inward**, droplets pile up and probability density **rises**—carving out sharp peaks (the distinct B/L layout modes in Figure 1B).
- Where the current's arrows **diverge outward**, droplets sweep away and density **drops toward zero**—clearing out the unrealistic "dead zones" between modes (unlike a VAE, which leaves blurred droplets sitting in the middle!).
- By clock time $t = 1$, the single round cloud of noise has been continuously **sculpted** into the exact multi-modal shape of real shipping documents—preserving narrow tails, crisp corners, and exact correlations between margins, columns, and fonts.

In physics, conservation of ink mass obeys the **Continuity Equation**:

$$
\frac{\partial p_t(x)}{\partial t} + \nabla_x \cdot \!\big(p_t(x)\, v_t(x)\big) = 0
$$

Read that equation in plain English: *the rate at which probability density $p_t(x)$ increases at point $x$ equals the negative divergence of probability flux $p_t(x)v_t(x)$*—i.e., **mass only rises if more flow enters $x$ than leaves $x$**. No mass is ever magically created or destroyed; the neural network $v_\theta$ merely **moves** probability mass from $p_0$ to $p_1$.

#### Mental Model 2 — Teaching a Universal "GPS Compass" Instead of One-Shot Teleportation
- A **VAE** tries to perform **one-shot teleportation**: given $z$, output the entire finished document in a single jump. Whenever multiple valid layouts could correspond to $z$, the optimal L2 jump is their blurry average.
- A **Flow model** instead learns a **universal time-aware GPS compass** $v_\theta(x, t, c)$: *"Standing at partially formed layout $x$ at progress $t$, nudge every coordinate in this direction right now."*
  - At **$t = 0.05$ (almost pure noise)**: the compass only commits to coarse macro decisions (*"drift toward a wide portrait canvas with a unified upper header"*).
  - At **$t = 0.50$ (halfway formed)**: the compass separates competing modes (*"pull `shipper` left of the gutter and push `port_of_loading` above `cargo_header`"*).
  - At **$t = 0.92$ (nearly finished)**: the compass makes microscopic adjustments (*"snap `port_of_discharge` flush against `port_of_loading.x2` with zero overlap"*).

Breaking generation into a continuous coarse-to-fine trajectory is *why* Flow models achieve both multi-modal sharpness and global geometric coherence.

#### Mental Model 3 — Solving the "Conflicting Arrows" Paradox (Why Simple Regression Works!)
When engineers first see Flow Matching's training loop, they almost always pause and ask the sharpest possible question:

> *"Wait a second! During training, we pair random noise $x_0$ with a real layout $x_1$, pick a point $x_t = (1-t)x_0 + t x_1$ along the straight line between them, and train $v_\theta(x_t, t)$ to predict $x_1 - x_0$. But at $t = 0.5$, **dozens of different straight lines** from different pairs $(x_0^{(i)}, x_1^{(i)})$ pass through the **exact same point $x^*$** pointing in completely different directions! Doesn't MSE regression just get confused and produce garbage?!"*

Look at **Panel C of Figure 1** above—it resolves this paradox visually:
- Suppose 5 training pairs $(x_0^{(i)}, x_1^{(i)})$ all cross through point $x^*$ at $t = 0.5$ with 5 different individual arrows (amber).
- Under squared-error (MSE) loss, the unique optimal prediction at $(x^*, t)$ is the **conditional expectation** (average) of all arrows passing through $x^*$:
  $$
  u_t(x^*) = \mathbb{E}_{(x_0, x_1)}\!\big[\,x_1 - x_0 \;\big|\; x_t = x^*\,\big]
  $$
- **Here is the deep mathematical miracle (Lipman et al., ICLR 2023):** That exact conditional average vector field $u_t(x)$ (the red arrow in Panel C) is **provably guaranteed to satisfy the Continuity Equation** for the true marginal density $p_t(x) = \int p_t(x \mid x_0, x_1)\,d\pi(x_0, x_1)$!
- Intuitively, think of traffic at an intersection: individual cars have crossing straight-line intentions, so if you replace crossing paths with their local average flow vector at every point $(x, t)$, trajectories **never collide or cross**—instead, particles smoothly bend and split like streamlines in laminar fluid flow, arriving at the **exact same target density $p_1$**!
- *Even better:* when we add **Minibatch Optimal Transport (Section 3.1)**, almost all crossings vanish *before* averaging, so the conditional expectation agrees closely with every individual straight line!

---

### 2.2 What Every Equation Means & Does (Step-by-Step Rigor)

#### Step 1: The Sampling ODE (Generating a Layout)
At inference time, starting from a random sample $x(0) = x_0 \sim p_0$, a generated layout is the solution at $t = 1$ of the Ordinary Differential Equation (ODE):

$$
\frac{dx(t)}{dt} = v_\theta\!\left(x(t),\, t,\, c\right), \qquad t \in [0, 1]
$$

Equivalently, in integral form:

$$
x(1) = x(0) + \int_{0}^{1} v_\theta\!\left(x(s),\, s,\, c\right)\,ds
$$

- **What $x(t)$ is:** A continuous vector of normalized layout numbers (`148-D` in v1, `258-D` in v3/v4 Page-0, `162-D` in v4 Continuation) evolving from noise ($t=0$) to a finished blueprint ($t=1$).
- **What $v_\theta(x(t), t, c)$ is:** A neural network (MLP in v1, Diffusion Transformer in v3/v4) that takes the current noisy layout $x(t)$, scalar clock time $t$, and document condition $c$, and outputs the instantaneous **velocity vector** (same dimensionality as $x$).
- **What the integral does:** Accumulates tiny velocity nudges from $t = 0$ to $t = 1$ (computed numerically via 24 steps of Heun's method, Section 3.4).

#### Step 2: The Intractable Ideal Loss (Marginal Flow Matching)
If an oracle handed us the true marginal velocity field $u_t(x)$ that transforms $p_0 \to p_1$, training $v_\theta$ would simply be supervised vector regression:

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0, 1),\; x \sim p_t(x)}\!\left[\big\|\,v_\theta(x, t) - u_t(x)\,\big\|_2^2\right]
$$

We cannot compute $\mathcal{L}_{\text{FM}}$ directly because $u_t(x)$ requires integrating over the unknown dataset density.

#### Step 3: The Tractable Per-Pair Straight Line (Conditional Flow Matching)
For any **single pair** $(x_0, x_1) \sim \pi(x_0, x_1)$ (one noise point $x_0$ paired with one real training blueprint $x_1$), define the straight-line **conditional probability path** and its constant velocity:

$$
x_t = \psi_t(x_0, x_1) = (1 - t)\,x_0 + t\,x_1, \qquad u_t(x_t \mid x_0, x_1) = \frac{d x_t}{dt} = x_1 - x_0
$$

Now replace the unknown marginal target $u_t(x)$ with the trivially known per-pair vector $x_1 - x_0$:

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0, 1),\; (x_0, x_1) \sim \pi}\!\left[\big\|\,v_\theta(x_t, t) - (x_1 - x_0)\,\big\|_2^2\right]
$$

#### Step 4: Exact 4-Line Proof That $\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)$
Expand the squared L2 norm inside $\mathcal{L}_{\text{CFM}}(\theta)$ and apply the tower property of conditional expectation (conditioning on $x_t = x$):

$$
\begin{aligned}
\mathcal{L}_{\text{CFM}}(\theta)
&= \mathbb{E}_{t, x_0, x_1}\!\Big[\,\|v_\theta(x_t, t)\|_2^2 - 2\langle v_\theta(x_t, t),\, u_t(x_t \mid x_0, x_1)\rangle + \|u_t(x_t \mid x_0, x_1)\|_2^2\,\Big] \\
&= \mathbb{E}_{t, x \sim p_t}\!\Big[\,\|v_\theta(x, t)\|_2^2 - 2\big\langle v_\theta(x, t),\; \underbrace{\mathbb{E}[u_t(x \mid x_0, x_1) \mid x_t = x]}_{=\,u_t(x)}\big\rangle\,\Big] + C_1 \\
&= \mathbb{E}_{t, x \sim p_t}\!\Big[\,\|v_\theta(x, t) - u_t(x)\|_2^2\,\Big] + \underbrace{\big(C_1 - \mathbb{E}_{t, x}[\|u_t(x)\|_2^2]\big)}_{\text{constant independent of }\theta} \\
&= \mathcal{L}_{\text{FM}}(\theta) + \text{const}
\end{aligned}
$$

Differentiating both sides with respect to $\theta$ kills the constant term immediately:

$$
\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)
$$

#### What Happens Inside One Training Step? (Concrete Mental Trace)
1. Grab a batch of $B = 64$ real B/L layout vectors $x_1$ and their conditions $c$.
2. Sample $B = 64$ centered noise vectors $x_0 \sim \mathcal{N}(0.5\,\mathbf{1}, 0.35^2 I)$ and reorder $x_0$ by Hungarian Optimal Transport so every real layout pairs with its nearest noise point (Section 3.1).
3. Draw one random clock time $t_i \sim \mathcal{U}(0, 1)$ per layout in the batch.
4. Form the linear blend $x_{t_i} = (1 - t_i)x_0^{(i)} + t_i x_1^{(i)}$ and the ground-truth straight arrow $u_i = x_1^{(i)} - x_0^{(i)}$.
5. Run **one** forward pass $v_\theta(x_{t_i}, t_i, c_i)$ (dropping $c_i \to 0$ on 15% of rows for CFG).
6. Compute presence-masked MSE against $u_i$, plus $t_i^2$-weighted geometric overlap/hierarchy penalties on the 1-step clean estimate $\hat{x}_1 = \operatorname{clamp}(x_{t_i} + (1 - t_i)v_\theta, 0, 1)$.
7. Backpropagate and step AdamW. **Zero ODE solver calls during training!**

#### Why Flow Matching Beats Classic Diffusion (DDPM / VP-SDE) Here
In classic variance-preserving diffusion, $x_t = \sqrt{\bar{\alpha}_t}\,x_1 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon$ traces a trigonometric quarter-circle arc whose noise variance explodes near $t \to 0$ and bends sharply near $t \to 1$. Even its deterministic probability-flow ODE is curved and requires careful noise-schedule tuning and `50–250` steps. Linear OT-CFM traces **nearly straight, constant-speed segments** across $[0, 1]$, so `24` steps of 2nd-order Heun integration reach clean, sharp layouts in milliseconds.

---

## 3. Four Refinements That Make Flow Matching Excel on B/L Layouts

Plain CFM works out of the box, but four specific refinements turn it into a sharp, non-overlapping, high-variance document layout generator.

### 3.1 Centered Prior + Minibatch Optimal Transport (OT-CFM, Tong et al., TMLR 2024)

#### Why centering $p_0$ matters
Every coordinate in our layout vectors lives inside the unit hypercube $[0, 1]^D$. Rather than starting particles around the origin $\mathcal{N}(0, I)$ (offset by `0.5` in every dimension, forcing every velocity arrow to carry a wasteful constant drift `+0.5`), all of our Flow models start from a centered Gaussian covering $[0, 1]^D$:

$$
x_0 \sim p_0 = \mathcal{N}\!\left(0.5\,\mathbf{1},\; 0.35^2 I\right)
$$

Roughly 95% of initial particles start in $[-0.2, 1.2]^D$, minimizing travel distance and balancing gradient scale across all coordinates.

#### Why independent pairing bends trajectories—and how Minibatch OT straightens them
If you pair $B = 64$ real layouts $\{x_1^{(i)}\}$ with $B = 64$ noise points $\{x_0^{(j)}\}$ randomly, particles starting on opposite sides of $[0, 1]^D$ get paired across the middle, creating **hundreds of path crossings** near $t \approx 0.5$. Every crossing forces $v_\theta$ to average contradictory directions, raising gradient variance and curving the learned ODE trajectories.

**Minibatch OT-CFM** (Tong et al., TMLR 2024) straightens the coupling *before* computing $x_t$:
1. Compute the $B \times B$ pairwise squared distance matrix $C_{ij} = \sum_d m_{i,d}\,(x_{1,d}^{(i)} - x_{0,d}^{(j)})^2$ (where $m_{i,d}$ is the active feature/presence mask).
2. Solve the exact linear sum assignment via the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`):
   $$
   \pi^* = \arg\min_{\pi \in S_B} \sum_{i=1}^{B} C_{i,\,\pi(i)}
   $$
3. Reorder noise as $x_0 \leftarrow \{x_0^{(\pi^*(i))}\}_{i=1}^B$.

![Minibatch Optimal Transport (OT-CFM): Eliminating Path Crossings & Straightening ODE Trajectories](figures/fig02_independent_vs_minibatch_ot.png)

Look at **Figure 2**: on the *exact same* 2D batch, Hungarian OT slashes pairwise crossings from **`293 → 22`** (`-92.5%`!) and cuts mean squared transport cost by **`-21%`**, turning tangled crossed segments into nearly parallel, non-crossing highways. At $B = 64$, `linear_sum_assignment` takes `< 0.3 ms` on CPU—virtually free!

### 3.2 Feature-Group & Presence-Masked Velocity Weighting

Not all layout dimensions carry equal structural weight: a `0.03` error in `shipper.x1` or `page_aspect_ratio` reshapes the entire document, whereas a `0.03` wobble in a binary alignment logit is absorbed cleanly by argmax decoding.

- In **`MacroLayoutFlow` (v1, `148-D`)**, `_build_dim_weights()` ([`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L183-L191)) assigns normalized per-dimension weights (`3.0` on global `aspect_ratio/topology/density`, `2.6` on `zone_geom_typo`, `2.5` on `gutter_x/seam_y/footer_y`, `2.2` on 5-column cargo spans, `1.5` on `zone_present`, `1.0` on alignment/aux flags).
- In **`MacroLayoutDiTFlow` (v3/v4, `258-D`)** and **`ContinuationPageDiTFlow` (v4, `162-D`)**, we upgrade this to **per-sample presence-masked weights** (`_build_dit_sample_dim_mask`, Section 5.4) so absent optional slots never pollute geometry velocities or OT distances.

### 3.3 The 1-Step Clean Projection $\hat{x}_1$ & $t^2$-Weighted *LACE* Geometric Penalties

How do you enforce geometric layout laws (zero overlapping boxes, valid top-to-bottom reading hierarchy, strictly ordered 5-column cargo widths) when the network outputs a *velocity* $v_\theta$ rather than boxes directly?

Because our conditional paths are straight lines ($x_t = (1-t)x_0 + t x_1$ and $u_t = x_1 - x_0$), one line of algebra gives an **exact 1-step clean layout estimate** from *any* intermediate state $(x_t, t)$:

$$
\hat{x}_1(x_t, t) = \operatorname{clamp}\!\Big(\,x_t + (1 - t)\,v_\theta(x_t, t, c),\;\; 0,\;\; 1\,\Big)
$$

Verify the identity: if $v_\theta = x_1 - x_0$ exactly, then:

$$
x_t + (1 - t)(x_1 - x_0) = \big((1-t)x_0 + t x_1\big) + (1 - t)x_1 - (1 - t)x_0 = x_1
$$

**Why weight geometric penalties by $t^2$?** (Inspired by *LACE*, Chen et al., ICLR 2024; visualized in **Figure 3B**):
- At **$t = 0.15$** ($t^2 = 0.0225$): $x_t$ is 85% noise, so $\hat{x}_1$ is an uncertain rough guess—heavy overlap penalties here would fight global mode exploration.
- At **$t = 0.85$** ($t^2 = 0.7225$): $x_t$ is 85% formed, so $\hat{x}_1$ is sharp and any overlapping boxes or inverted vertical bands are genuine structural errors that get firmly pushed apart!

$$
\mathcal{L}_{\text{geom}}^{(i)} = t_i^2 \Big(\,\lambda_{\text{ov}}\,\mathcal{L}_{\text{ov}}(\hat{x}_1^{(i)}) + \lambda_{\text{hier}}\,\mathcal{L}_{\text{hier}}(\hat{x}_1^{(i)}) + \lambda_{\text{col}}\,\mathcal{L}_{\text{col}}(\hat{x}_1^{(i)})\,\Big)
$$

*(For Stage 2b continuation pages, we add a fourth term $+ 2.5\,\mathcal{L}_{\text{two\_col}}(\hat{x}_1^{(i)})$ preventing left/right legal clause columns from crossing horizontally.)*

### 3.4 Classifier-Free Guidance (CFG) & 2nd-Order Heun (RK2) Integration

![Three Key Mechanics Behind Sharp, Non-Overlapping Flow Matching Layouts](figures/fig03_cfg_lace_and_heun_geometry.png)

#### Classifier-Free Guidance (Figure 3A)
A pure conditional flow $v_\theta(x_t, t, c)$ can slightly under-adhere to rare conditioning regimes (such as `0_ctr` breakbulk + `negotiable` + `3plus_page`). **CFG** (Ho & Salimans, 2022) trains one shared network as *both* conditional and unconditional velocity estimator:
- **During training (`cond_drop_prob = 0.15`):** Zero out the condition embedding `c_emb` (`cond_mask = 0`) on 15% of batch samples, teaching $v_\theta(x_t, t, \emptyset)$.
- **During sampling (`cfg_scale` $w = 1.35$–$1.45$):** Evaluate both branches at every ODE query and extrapolate along the condition-specific difference vector:
  $$
  v_{\text{cfg}}(x_t, t, c) = v_\theta(x_t, t, \emptyset) + w \cdot \Big(\,v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset)\,\Big)
  $$
- **Geometric reading of $w$ (Figure 3A):**
  - $w = 0$: Purely generic unconditional B/L flow.
  - $w = 1.0$: Standard conditional flow.
  - $w = 1.35\text{–}1.45$: Nudges trajectories `35–45%` further in the direction that *distinguishes* condition $c$ from an average document—sharpening condition fidelity while preserving wide sample diversity.
  - $w \ge 2.4$: Over-extrapolates into the $[0, 1]$ clipping walls, collapsing diversity.

#### 2nd-Order Heun (RK2) Integration (Figures 2C & 3C)
A naive 1st-order Euler step $x_{k+1} = x_k + \Delta t \cdot v_0$ uses only the slope at the *start* of the interval (global error $O(\Delta t)$). Whenever the flow field curves—for instance, as trajectories fork toward `quadrant_split` vs. `unified_upper`—Euler overshoots outward (Figure 3C).

**Heun's method (explicit trapezoidal RK2)** takes a tentative Euler lookahead $x_{\text{euler}}$, probes the velocity $v_1$ at the destination $(x_{\text{euler}}, t_{k+1})$, and averages the start and end slopes:

$$
x_{\text{euler}} = x_k + \Delta t \cdot v_{\text{cfg}}(x_k, t_k, c), \qquad x_{k+1} = x_k + \frac{\Delta t}{2}\Big(\,v_{\text{cfg}}(x_k, t_k, c) + v_{\text{cfg}}(x_{\text{euler}}, t_{k+1}, c)\,\Big)
$$

This drops global error to **$O(\Delta t^2)$**—over **10× lower endpoint error** than Euler at `24` steps (verified directly in **Figure 2C**!). After 24 steps ($\Delta t = 1/24$, `48` NFE), we apply anti-memorization L1 novelty filtering against all real training blueprints (`min_l1_novelty = 0.015`) and deterministic zero-overlap projection (`project_blueprint` / `project_fine_slots`), guaranteeing **`0.000000` overlap** on 100% of samples.

---

## 4. Baseline Flow Architecture: `MacroLayoutFlow` (`v1`, `148-D` Flat AdaLN MLP)

Before introducing the DiT upgrade, let's anchor on our first Flow Matching backbone, [`MacroLayoutFlow`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L76-L181) (`1,307,796` params). Notice how clean it already was compared to `MacroLayoutCVAE`—no encoder, no latent bottleneck, no KL loss, and no 12 split decoder heads:

```mermaid
flowchart TD
    T["Scalar Flow Time t in [0, 1]"] --> SIN["Sinusoidal Fourier Embedding (64-D) + 2-Layer SiLU MLP"]
    C["Condition c (19-D / 20-D)"] --> CENC["cond_encoder: Linear -> LayerNorm -> SiLU -> Linear (64-D)"]
    MASK["CFG Mask (1.0 or 0.0, p_drop=0.15)"] --> MUL["Elementwise Multiply"]
    CENC --> MUL
    SIN --> MOD["Concat mod_emb (128-D)"]
    MUL --> MOD

    XT["Noisy Flat Layout State x_t (148-D)"] --> INP["Concat(x_t, mod_emb) -> Linear(276 -> 320)"]
    MOD --> INP

    INP --> B1["AdaResBlock #1 (dim=320, AdaLN scale/shift)"]
    MOD --> B1
    B1 --> B2["AdaResBlock #2 (dim=320)"]
    MOD --> B2
    B2 --> B3["AdaResBlock #3 (dim=320)"]
    MOD --> B3
    B3 --> B4["AdaResBlock #4 (dim=320)"]
    MOD --> B4

    B4 --> OUT["LayerNorm -> SiLU -> Linear(320 -> 148)"]
    OUT --> VP["Predicted Velocity v_theta(x_t, t, c) (148-D)"]
```

### Key Building Blocks Inherited by `v3` & `v4`
1. **Fourier Sinusoidal Time Embedding (`_SinusoidalTimeEmbedding`, `64-D`):** Maps scalar $t \in [0, 1]$ across 32 log-spaced frequencies $\omega_k = \exp(-\frac{\ln 10000}{32}k)$ via $[\sin(2\pi t \omega_k), \cos(2\pi t \omega_k)] \to \text{Linear}(64, 64) \to \text{SiLU} \to \text{Linear}(64, 64)$, giving fine temporal resolution across both coarse early steps and boundary-snapping late steps.
2. **Condition Encoder (`cond_encoder`, `20 → 64`):** `Linear → LayerNorm → SiLU → Linear`, masked by `cond_mask` for CFG.
3. **AdaLN Modulation:** Injecting `mod_emb = [t_emb, c_emb]` (`128-D`) via scale-and-shift into **every** layer prevents deep blocks from forgetting the current time $t$ or target document regime $c$.
4. **3 Learned Global Page Dimensions:** `page_aspect_ratio` (`[0.60, 0.90]`), `is_unified_upper` (`quadrant_split` vs. `unified_upper`), and `p0_density_norm` (`p0_region_count / 200`).

**Result of `v1` over CVAE (`v2`):** Active-dimension std ratio jumped **`0.672 → 0.864`** (`+19.2 pp`), page aspect std jumped **`0.000 → 0.032`** (matching real `0.038`), Gate B purity reached **`100.00%` (`399/399`)**, and within-layout diversity reached #1 (`0.598`).

---

## 5. The `v3` Architectural Upgrade: `MacroLayoutDiTFlow` (21 Fine Slots, Set-Transformer / DiT, AdaLN-Zero)

### 5.1 Why a Flat MLP Hits a Ceiling at Fine-Grained Layout Resolution

When we upgraded our blueprint representation from **10 coarse zones (`148-D`)** to **21 fine-grained field slots (`258-D`)**—splitting coarse `route_vessel` into 6 individual cells (`pre_carriage`, `place_of_receipt`, `vessel_voyage`, `port_of_loading`, `port_of_discharge`, `place_of_delivery`), splitting coarse `footer_issue` into 5 individual cells (`freight_terms`, `declared_totals`, `place_of_issue`, `issue_sob_date`, `signature_stamp`), and separating `booking_export_ref` and `forwarding_agent`—three fundamental weaknesses of the flat MLP appeared:

1. **Flat Vector Blindness to Pairwise Geometry:**
   A dense `Linear(276 → 320)` sees `port_of_loading.x2` (index 113) and `port_of_discharge.x1` (index 121) as arbitrary ungrouped floats. It has **no structural inductive bias** that a document is a *set of interacting 2D rectangles* where widening `port_of_loading` must directly shift `port_of_discharge` right and align with `vessel_voyage` above.
2. **Zero-Padding Corruption on Optional Fine Slots:**
   Unlike coarse bands, many fine slots are genuinely optional on real B/Ls (`pre_carriage`, `booking_export_ref`, `forwarding_agent`, `delivery_agent`, `declared_totals`). In a flat unmasked MSE loss, absent slots have their `(cx, cy, w, h)` stored as `0.0`. Regressing velocities toward `0.0` drags nearby present slots toward the top-left origin `(0, 0)` and distorts Hungarian OT distances!
3. **No Native Partial-Layout Conditioning:**
   A flat MLP mixes every coordinate immediately at layer 1, making it clumsy to pin 6 specific field boxes while asking the model to harmoniously synthesize the remaining 15 boxes around them.

**The solution:** Treat a document blueprint as a **typed set of 22 interacting geometric tokens** and replace the flat MLP with an **AdaLN-Zero Diffusion Transformer (`MacroLayoutDiTFlow`, `2,017,722` params)** ([`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L606-L753))!

### 5.2 Turning a Document Into a Typed Token Set (`258-D` → `22` Tokens)

Instead of feeding one flat `258-D` vector into a wide dense layer, `MacroLayoutDiTFlow` slices `x_t` cleanly into **`21` fine-slot tokens + `1` global page/cargo token**:

| Token Group | Count | Raw Input Dim | Token Contents | Projection + Identity Embedding |
|---|---:|---:|---|---|
| **Fine-Slot Tokens (`0..20`)** | `21` | `10-D` each (`210-D`) | `[present, cx, cy, w, h, font_h, line_pitch, align_L, align_C, align_R]` | `Linear(10 → 192) + slot_id_embed[i]` |
| **Global Page/Cargo Token (`21`)** | `1` | `48-D` | `cargo_col_spans(10)`, `cargo_flags(3)`, `placements(12)`, `logo/stamp/rider(11)`, `gutter/seam/footer(3)`, `same_row_pairs(6)`, `aspect/topo/density(3)` | `Linear(48 → 192) + global_id_embed` |
| **Combined Sequence** | **`22`** | **`258-D` total** | Shape `[B, 22, 192]` fed through `4 × _DiTBlock` | Decoded back via `slot_out_proj(192→10)` + `global_out_proj(192→48)` |

> [!NOTE]
> **Why there is NO 1D sinusoidal positional encoding:** Unlike text sentences, document slots do not live on a 1D left-to-right tape—they form a **typed unordered set in 2D space**. Each token receives a learnable semantic identity embedding (`slot_id_embed` telling attention *"I am `port_of_loading`"*), while its live 2D spatial position `(cx, cy, w, h)` enters directly through `slot_in_proj(slot_x)`. At every step $t$, attention heads read *both* who each token is and where it currently sits on the canvas!

### 5.3 Inside `_DiTBlock`: Cross-Slot Self-Attention & AdaLN-Zero

```mermaid
flowchart TD
    XT["Noisy State x_t (258-D)"] --> SPLIT{"Split Token Stream"}
    SPLIT --> SLOTS["21 Fine-Slot Tokens (21 x 10-D)\n[present, cx, cy, w, h, fh, lp, align(3)]"]
    SPLIT --> GLOB["1 Global Page/Cargo Token (48-D)\n[cargo_grid, placements, aux, hints, aspect, topo, density]"]

    SLOTS --> SP["Linear(10 -> 192) + slot_id_embed"]
    GLOB --> GP["Linear(48 -> 192) + global_id_embed"]
    SP --> CAT["Token Set H_0 (22 x 192)"]
    GP --> CAT

    T["Scalar Time t"] --> TE["Sinusoidal Fourier Embed (64-D)"]
    C["20-D LayoutCondition (w/ 15% CFG drop)"] --> CE["Condition MLP (64-D)"]
    TE --> MOD["mod_emb (128-D)"]
    CE --> MOD

    CAT --> DIT["4 x _DiTBlock (d=192, 6-Head Cross-Slot Self-Attn + GELU FFN)\nAdaLN-Zero: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)"]
    MOD --> DIT
    DIT --> FN["Final AdaLN-Zero LayerNorm (shift, scale)"]
    MOD --> FN
    FN --> OUTS["slot_out_proj (21 x 10) + global_out_proj (48)"]
    OUTS --> V["Predicted Velocity v_theta(x_t, t, c) (258-D)"]
```

#### Exact AdaLN-Zero Equations (`_DiTBlock`, Peebles & Xie, ICCV 2023)
Inside each of the 4 DiT layers (`d_model = 192`, `n_heads = 6`, `mlp_ratio = 2.5 → 480`), `mod_emb` (`128-D`) passes through `SiLU → Linear(128, 6 * 192)` to produce **six** per-channel modulation vectors $(\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{192}$:

$$
\begin{aligned}
h_1 &= \operatorname{LayerNorm}(H) \odot (1 + \gamma_1) + \beta_1 \\
H' &= H + \alpha_1 \odot \operatorname{MultiHeadSelfAttn}(h_1, h_1, h_1) \\
h_2 &= \operatorname{LayerNorm}(H') \odot (1 + \gamma_2) + \beta_2 \\
H_{\text{out}} &= H' + \alpha_2 \odot \operatorname{MLP}_{\text{GELU}}(h_2)
\end{aligned}
$$

**Why "AdaLN-*Zero*" matters (and why it beats standard AdaLN):**
Look at lines `979–981` of [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L979-L981):
```python
nn.init.zeros_(self.ada_ln[1].weight)
nn.init.zeros_(self.ada_ln[1].bias)
```
Zero-initializing the `ada_ln` linear layer makes all six vectors—specifically the residual gates $\alpha_1$ and $\alpha_2$—start at **exact `0.0`** at initialization! Therefore:
- At step 0, every single DiT block acts as a **perfect identity map** ($H_{\text{out}} = H + 0 + 0$), guaranteeing completely clean, unattenuated gradient flow from output projections back to token embeddings with zero Transformer warmup instability.
- As training progresses, `mod_emb` smoothly opens $\alpha_1(t, c)$ and $\alpha_2(t, c)$ *conditionally by flow time $t$*—so early steps can route stronger global-token attention while late steps emphasize local pairwise box-snapping attention!

**Why `22 × 22` Cross-Slot Self-Attention Is Geometrically Native:**
Across `6` heads × `4` layers, every slot token directly queries all `21` peers plus the global token (`484` pairwise interactions per head!). Attention heads naturally specialize—for example, aligning all 6 route cells along shared horizontal bands, coupling `cargo_header` + `cargo_body` to the `5`-column spans inside the global token, and coordinating upper-left `shipper/consignee` boxes with upper-right `bl_number/booking_export_ref` boxes across `gutter_x` (Figure 4B).

### 5.4 Presence-Masked Velocity MSE & Presence-Masked Minibatch OT

![From Flat MLP (v1) to 21-Slot AdaLN-Zero DiT (v3/v4): Presence Masking, Slot Attention & Gains](figures/fig04_mlp_vs_dit_architecture_and_masking.png)

Look at **Panel A of Figure 4**—this single design detail (`_build_dit_sample_dim_mask` + `_minibatch_ot_pair_masked` in [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1195-L1229)) is essential whenever a layout has optional slots:

For each target blueprint $x_1^{(i)}$ and each fine slot $s \in \{0,\dots,20\}$, let $p_{i,s} = \mathbb{1}[x_{1,s,0}^{(i)} > 0.5] \in \{0, 1\}$ denote whether slot $s$ is actually present:

| Slot Token Slice | Dims | Weight When Present ($p_{i,s} = 1$) | Weight When Absent ($p_{i,s} = 0$) | Why |
|---|---:|---:|---:|---|
| `dim 0` (`present`) | `1` | **`2.0`** | **`2.0`** | The model must *always* learn whether optional slots exist for condition $c$. |
| `dims 1..4` (`cx, cy, w, h`) | `4` | **`3.0`** | **`0.0`** | Never regress absent slot boxes toward fake `(0, 0)` coordinates! |
| `dims 5..6` (`font_h, line_pitch`) | `2` | **`1.8`** | **`0.0`** | Typography only exists for present slots. |
| `dims 7..9` (`align` one-hot) | `3` | **`1.0`** | **`0.0`** | Alignment only exists for present slots. |

Critically, this exact same per-sample mask $M \in \mathbb{R}^{B \times 258}$ is used in **BOTH**:
1. **Velocity MSE normalization:**
   $$
   \mathcal{L}_{\text{vel}}^{(i)} = \frac{\sum_{d=1}^{258} M_{i,d}\,\big(v_{\theta, d}(x_t^{(i)}, t_i, c_i) - (x_{1,d}^{(i)} - x_{0,d}^{(i)})\big)^2}{\sum_{d=1}^{258} M_{i,d}}
   $$
2. **Presence-Masked Minibatch OT Cost Matrix (`_minibatch_ot_pair_masked`):**
   $$
   C_{ij} = \sum_{d=1}^{258} M_{i,d}\,\big(x_{1,d}^{(i)} - x_{0,d}^{(j)}\big)^2
   $$
   If we computed unmasked Euclidean distance, random initial noise on 8 absent optional slots would dominate $C_{ij}$ and scramble the Hungarian matching of actual present boxes! Masking $C_{ij}$ by $M_{i,d}$ pairs every real document strictly by the geometry of its **present** slots and global page properties.

### 5.5 Vectorized 21-Slot LACE Penalties & Uniform Sample Weighting

- **21-Slot Pairwise Overlap (`_differentiable_fine_overlap_penalty`):** Computes exact pairwise rectangle intersection areas across all $\binom{21}{2} = 210$ slot pairs in one vectorized tensor op, masked by $p_{i,a} \cdot p_{i,b}$ so absent slots contribute zero spurious penalty.
- **Fine Vertical Band Hierarchy (`_fine_hierarchy_penalty`):** Enforces top-to-bottom ordering across `header_banner → shipper/bl_number → consignee → notify`, `consignee → all 6 route slots → cargo_body`, and `cargo_body → all 5 footer slots` (`margin = 0.004`), weighted by $t_i^2$.
- **Uniform Sample Weighting (`v4` Finalized Corpus):** Across our finalized `1,870`-doc `v4` dataset (`490` `gold_real` + `1,087` `silver_r33` + `286` `silver_r33_relaxed` + `7` `llm_layout_tagged`, **`0` unlabeled**), empirical slot-anchoring audits showed silver and gold layouts match within `0.1–1.2 pp`. Accordingly, all layout Flow configs (`MacroLayoutDiTConfig`, `ContinuationDiTConfig`, `MacroLayoutFlowConfig`) now default to **uniform `1.0` weighting** (`gold_sample_weight = silver_sample_weight = unlabeled_sample_weight = 1.0`), avoiding artificial oversampling bias toward the `490` gold subset.

---

## 6. What Straight-Line DiT Flow Unlocks: Flow Inpainting, `FlowEdit` & Multi-Page Flow (`v4`)

Because `MacroLayoutDiTFlow` and `ContinuationPageDiTFlow` combine **straight linear OT trajectories** with **cross-slot self-attention**, they support both *training-free* editing out of the box and a lightweight **warm-started mask-conditioned inpainting extension** that gives exact collision-free layout variations of existing real templates!

![What Straight-Line DiT Flow Unlocks: Exact Inpainting, FlowEdit Augmentation & Two-Stage Multi-Page](figures/fig05_inpainting_flowedit_and_multipage.png)

### 6.1 Flow Inpainting: Training-Free OT-Rail vs. Warm-Started Mask-Conditioned Inpainting (`inpaint_dit_flow_blueprints` & `inpaint_continuation_blueprints`)

Suppose we want to **preserve** a chosen subset of layout slots from a real seed blueprint $x_1^{\text{seed}}$ (for example, keeping a rare carrier's header, B/L box, and shipper/consignee frame fixed while varying the cargo table and footer—or keeping a rare 0-container/DG cargo block fixed while varying the upper carrier header) to diversify high-descendant real templates without breaking their layout structure.

Our codebase supports **two complementary inpainting modes** under one unified inference API (`inpaint_dit_flow_blueprints` in [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1892-L1976) and `inpaint_continuation_blueprints` in [`continuation_flow.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py#L805-L867)):

#### 6.1.1 Mode A (Training-Free): Exact OT-Rail Replacement (`inpaint_conditioning=False`)

With any pretrained base DiT checkpoint and a binary pin mask $m \in \{0, 1\}^{D}$ (`1` = pinned, `0` = regenerate; built via `build_dit_pin_mask` / `build_continuation_pin_mask`), [`_integrate_heun_cfg_range`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1714-L1776) clamps only the pinned dimensions onto their **exact straight OT rail** at every Heun step $t \in [0, 1]$ while letting unpinned dimensions integrate freely:

$$
x_{\text{pin}}(t) = (1 - t)\,x_0 + t\,x_1^{\text{seed}}, \qquad x \leftarrow m \odot x_{\text{pin}}(t) + (1 - m) \odot x
$$

- **Why it works out of the box (Figure 5A):** Because the base model was trained on straight OT interpolants, $(x_{\text{pin}}(t), t)$ stays in-distribution at every step $t$, and cross-slot attention lets unpinned slots read the pinned slots' moving positions (`pinned_mean_l1_error = 0.000306` vs. `unpinned_mean_l1_variation = 0.093665`—`306×` separation on our `v3` probe).
- **Its fundamental limitation:** At early ODE steps ($t \approx 0.0\text{–}0.3$), $x_{\text{pin}}(t)$ is still **mostly random Gaussian noise** $x_0$. The unpinned slots cannot yet see the sharp final walls of $x_1^{\text{seed}}$, so they start flowing toward a global guess and only discover tight pinned boundaries late in the trajectory ($t > 0.6$). On tight forms (e.g., dense 5-column cargo tables or narrow margins), that late negotiation can create boundary friction that deterministic overlap projection has to clean up.

#### 6.1.2 Mode B (Recommended for Production): Warm-Started Mask-Conditioned Flow Inpainting (`inpaint_conditioning=True`)

To eliminate early-step blindness completely, both Stage 1 (`MacroLayoutDiTFlow`) and Stage 2b (`ContinuationPageDiTFlow`) support **native mask-conditioned Flow Inpainting** following the **ControlNet / Flux-Fill zero-initialized input-widening** pattern ([`warm_start_inpaint_dit_from_base`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1135-L1179)):

```mermaid
flowchart TD
    XT["Noisy / Clean-Wall State x_t_eff\n= m * x_1 + (1 - m) * x_t"] --> SPLIT{"Split Token Stream"}
    M["Binary Pin Mask m\n(1 = pinned, 0 = generate)"] --> SPLIT
    CTX["Clean Pinned Context\nm * x_1"] --> SPLIT

    SPLIT --> SLOTS["Per-Slot Concat (N x 21-D)\n[slot_x (10), is_pinned (1), clean_slot (10)]"]
    SPLIT --> GLOB["Global Concat (3G-D)\n[glob_x (G), glob_mask (G), clean_glob (G)]"]

    SLOTS --> SP["Widened slot_in_proj: Linear(21 -> 192)\nCols 0..9 = Base Weights | Cols 10..20 = Zero-Init"]
    GLOB --> GP["Widened global_in_proj: Linear(3G -> 192)\nCols 0..G-1 = Base Weights | Cols G..3G-1 = Zero-Init"]

    SP --> DIT["Same 4 x _DiTBlock (AdaLN-Zero, 6-Head Cross-Slot Self-Attn)\nAll Pretrained Weights Copied Verbatim"]
    GP --> DIT
    DIT --> OUT["Predicted Velocity v_theta(x_t_eff, t, c, m, m*x_1)\nLoss Computed ONLY on Unpinned Dims (1 - m)"]
```

- **Exact input widening:**
  - Every slot token concatenates `[slot_x, is_pinned, clean_pinned_slot]`, widening `slot_in_proj` from `10 → 21` (`2 * slot_dim + 1`).
  - The global page token concatenates `[glob_x, glob_mask, clean_pinned_glob]`, widening `global_in_proj` from `48 → 144` (Stage 1) and `22 → 66` (Stage 2b).
- **Zero-init warm-start equivalence:** Every existing weight in the `v4` base checkpoint (`trained-v4-xl` Stage 1 `@best_epoch=1295` and `trained-v4-long` Stage 2b `@best_epoch=580`) is copied verbatim, while the newly added mask and clean-context columns of `slot_in_proj.weight` and `global_in_proj.weight` are initialized to exact **`0.0`**.
  - **Consequence:** At step 0 with `m = 0`, the inpainting model outputs **identical velocities** to the pretrained base checkpoint (verified live: `max_diff = 1.43e-6` on both Stage 1 and Stage 2b), with negligible parameter growth:
    - Stage 1 (`MacroLayoutDiTFlow`): `2,017,722 → 2,038,266` params (`+1.0%`)
    - Stage 2b (`ContinuationPageDiTFlow`): `2,175,552 → 2,186,112` params (`+0.5%`)

#### 6.1.3 Why No Separate Inpainting Dataset Is Needed (On-the-Fly Structured Mask Curriculum)

A common question is whether inpainting requires preparing a separate static dataset of masked layouts. **It does not.** Both Stage 1 and Stage 2b train on the exact same leak-free `artifacts/macro-layout-flow-v4/{page0,continuation}-blueprints-v4.jsonl` files (`1,870` Page-0 + `1,724` Continuation blueprints).

Instead of pre-baking static masked copies on disk, [`sample_inpaint_pin_masks`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L789-L881) draws a fresh binary mask $m \in \{0, 1\}^D$ **dynamically on the fly for every blueprint in every minibatch** according to `InpaintMaskConfig`:

| Regime | Default Prob | What Gets Pinned (`m = 1`) | Why It Matters |
|---|---:|---|---|
| **Empty mask (`unconditional`)** | `20%` | Nothing (`m = 0`) | Preserves full unconditional/CFG from-scratch generation inside the same weights—zero catastrophic forgetting of base quality! |
| **Semantic band (`band`)** | `30%` | One semantic layout band from `PAGE0_INPAINT_BAND_GROUPS` (5 groups: upper header+parties, cargo+footer, outer carrier frame, route+cargo, upper+route) or `CONT_INPAINT_BAND_GROUPS` (4 groups: repeat header, header+footer frame, body, left legal column) | Matches real-world template augmentation use cases (e.g., pinning a carrier's header+parties to vary cargo/footer on rare DG / 0-ctr templates, or pinning the cargo block to vary the surrounding form). |
| **Random Bernoulli slots (`random`)** | `30%` | Each slot independently pinned with ratio $p \sim \mathcal{U}(0.15, 0.75)$ | Generalizes to arbitrary user-specified `--pin-slots` subsets at inference time. |
| **Local edit (`local`)** | `20%` | All slots pinned **except** `1–3` unpinned slots (Stage 1) or `1–2` unpinned slots (Stage 2b) | Teaches tight surgical edits (e.g., shifting only `booking_export_ref` and `issue_sob_date` without disturbing neighboring cells). |
| **Global token groups (`pin_global_prob`)** | `35%` *(when masked)* | Randomly pins cargo column spans/flags, page margins/aspect/topology, or the full global token (`_PAGE0_GLOBAL_GROUP_SLICES` / `_CONT_GLOBAL_GROUP_SLICES`) | Supports `--pin-global` / `--pin-cargo-columns` so users can lock aspect ratio or 5-column table boundaries while re-generating slots. |

Every sampled mask is guaranteed to leave **at least one slot unpinned** so velocity supervision never degenerates. Dynamic masking exposes the model to combinatorially diverse masks across epochs (`~2^21` combinations per blueprint), preventing mask overfitting while requiring zero extra disk artifacts.

#### 6.1.4 Exact Inpainting Training Objective (Clean-Wall Input, Unpinned Velocity MSE & Composite LACE)

During training ([`compute_dit_flow_loss`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1287-L1371) and [`compute_continuation_dit_loss`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py#L268-L362)), given a paired `(x_0, x_1)` minibatch, flow time $t \in [0, 1]$, and sampled pin mask $m \in \{0, 1\}^D$:

1. **Clean-wall input state:** Pinned dimensions stay locked at their clean ground-truth coordinates $x_1$ across all $t$, while unpinned dimensions move along the standard linear OT interpolant:
   $$
   x_t^{\text{eff}} = m \odot x_1 + (1 - m) \odot \big((1 - t)\,x_0 + t\,x_1\big)
   $$
2. **Unpinned-only presence-masked velocity MSE:** The model predicts $v_\theta(x_t^{\text{eff}}, t, c, m, m \odot x_1)$, and velocity MSE is masked by **both** slot presence $M_{i,d}$ and unpinned indicator $(1 - m_{i,d})$:
   $$
   \mathcal{L}_{\text{vel}}^{\text{inpaint}} = \frac{\sum_{d=1}^{D} (1 - m_{i,d})\,M_{i,d}\,\big(v_{\theta,d} - (x_{1,d} - x_{0,d})\big)^2}{\max\!\big(\sum_{d=1}^{D} (1 - m_{i,d})\,M_{i,d},\; 1\big)}
   $$
   Pinned dimensions contribute **zero** velocity loss (since they are already known and clamped at $x_1$), focusing 100% of gradient capacity on moving the unpinned slots cleanly into place.
3. **Composite-layout LACE geometric penalties:** From the 1-step clean estimate $\hat{x}_1 = \operatorname{clamp}(x_t^{\text{eff}} + (1 - t)\,v_\theta, 0, 1)$, we assemble the **composite layout** before computing overlap, vertical hierarchy, column-order, and 2-column legal separation penalties:
   $$
   \hat{x}_1^{\text{comp}} = m \odot x_1 + (1 - m) \odot \hat{x}_1
   $$
   This directly teaches unpinned slots to avoid colliding with the exact pinned walls $m \odot x_1$ and to obey band ordering relative to pinned neighbors!

#### 6.1.5 Native Clean-Wall Inference, Fixed Validation Grid & `ScheduleFreeAdamW`

- **Clean-wall Heun RK2 ODE integration:** When `model.inpaint_conditioning` is `True`, [`_integrate_heun_cfg_range`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1714-L1776) automatically switches from OT-rail clamping to **clean-wall clamping** at every Heun predictor and corrector substep:
  $$
  x \leftarrow m \odot x_1^{\text{seed}} + (1 - m) \odot x, \qquad v_{\text{cfg}} = v_\theta(x, t, \emptyset, m, m \odot x_1^{\text{seed}}) + w\big(v_\theta(x, t, c, m, m \odot x_1^{\text{seed}}) - v_\theta(x, t, \emptyset, m, m \odot x_1^{\text{seed}})\big)
  $$
  Unpinned slots see the exact final pinned geometry from step $t = 0$ onward, producing **`0.000000` pin drift** and tight collision-free alignment right out of the ODE solver.
- **Deterministic fixed 8-point `(x_0, t, pin_mask)` validation grid (`build_fixed_inpaint_val_grid`):** To eliminate epoch-to-epoch validation noise during checkpoint selection, validation evaluates every epoch on a fixed CPU-seeded 8-point time grid (`t = 0.0625 .. 0.9375`) covering all 4 mask regimes (`empty`, `band`, `random`, `local`), logging `val_base_vel_mse` (pure empty-mask generation), `val_inpaint_vel_mse` (masked regimes), `val_vel_mse` (combined selection metric), and `best_epoch`.
- **`ScheduleFreeAdamW` default optimizer (`optimizers.py`):** All Flow trainers (`MacroLayoutFlow`, `MacroLayoutDiTFlow`, `ContinuationPageDiTFlow`, both base and inpaint) default to `ScheduleFreeAdamW` (Defazio et al., NeurIPS 2024) with explicit `optimizer.train()` before training steps and `optimizer.eval()` before every validation pass and best-checkpoint snapshot—eliminating cosine decay horizon guesswork while retaining `AdamW` as a configurable alternative (`--optimizer adamw`).

### 6.2 `FlowEdit` Partial-Noise Failure-Mode Augmentation (`augment_around_blueprints`, Proposal #2B)

Suppose our downstream KIE model struggles on a handful of hard real templates $\{x_1^{\text{fail}}\}$ (e.g., dense asymmetric breakbulk B/Ls). Instead of sampling blindly from $t = 0$ (which generates globally random layouts), `augment_around_blueprints` ([`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1978-L2093)) exploits the invertibility of linear OT paths:

1. Draw random noise $x_0 \sim p_0$ and **jump partially backward** along the straight OT line to intermediate time $t_{\text{start}} \in [0.10, 0.90]$ (default **`t_start = 0.45`**):
   $$
   x_{t_{\text{start}}} = (1 - t_{\text{start}})\,x_0 + t_{\text{start}}\,x_1^{\text{fail}}
   $$
2. Integrate forward from $t_{\text{start}} \to 1.0$ via Heun RK2 CFG (`eff_steps = round(24 * (1 - t_start)) = 13` steps).
3. Filter generated neighbors into the controlled geometric neighborhood annulus `min_l1_novelty <= d_L1 <= max_l1_distance` (`[0.008, 0.16]`).

**Intuition for `t_start` (Figure 5B):**
- Lower `t_start` (`0.25–0.35`): More noise injected → larger structural departures from the seed.
- Default `t_start = 0.45`: Keeps the seed's core topology and hard visual regime intact while generating genuinely novel geometric cousins (`100.0%` inside `[0.008, 0.16]`, median L1 = `0.0785`, `0.000000` overlap, `75.8 blueprints/s` on CPU!).
- Higher `t_start` (`0.65–0.80`): Subtle micro-variations of margins and column splits.

### 6.3 Extending DiT Flow to Multi-Page Documents (`v4` Two-Stage Architecture)

Real Bills of Lading are not just Page 0—over `66.7%` of our `1,870`-doc `v4` corpus (`1,248` unique documents, `1,724` genuine `p2..p5` pages after copy-boundary trimming) have rich continuation pages spanning 8 distinct archetypes (`legal_terms`, `party_cargo_cont`, `goods_desc_cont`, `mixed_continuation`, `tabular_ctr_cargo`, `freight_schedule`, `sparse_overflow`, `container_list`).

Rather than cramming 5 pages into one bloated `~1,000-D` model (which would suffer severe data sparsity on 4-page and 5-page documents), **`v4` factorizes multi-page layout generation cleanly into Two Stages** (Figure 5C), **reusing the exact same `MacroLayoutDiTFlow` AdaLN-Zero backbone** ([`continuation_flow.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py#L112-L143)):

1. **Stage 1 — Page-0 Generator (`MacroLayoutDiTFlow`, `258-D`):**
   Samples Page 0 ($L_0$) conditioned on the `20-D` `LayoutCondition` $c$, establishing the document's identity: margins, `page_aspect_ratio`, font scale, line pitch, and 5-column cargo grid.
2. **Stage 2a — Controllable Page-Sequence Planner (`PageSequencePrior`, [`continuation_schema.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_schema.py)):**
   An empirical + first-order Markov chain fitted on all `1,870` `v4` documents that samples total page count $N \in \{1..5\}$ and the archetype sequence $(a_2, \dots, a_N)$ (e.g., `goods_desc_cont → legal_terms` or `tabular_ctr_cargo → freight_schedule → legal_terms`), with explicit runtime overrides for targeted stress-testing.
3. **Stage 2b — Autoregressive Continuation Generator (`ContinuationPageDiTFlow`, `162-D`, `2,175,552` params):**
   For each subsequent page $k = 2, \dots, N$, runs the exact same 4-layer 6-head AdaLN-Zero DiT over **`14` continuation slot tokens × `10-D` + `1` global continuation token (`22-D`) = `162-D`**, conditioned on a **`57-D` `ContinuationPageCondition`**:
   $$
   c_{\text{cont}}(k) = \Big[\;\underbrace{s(L_0)}_{\text{Page-0 margins, font, cargo grid}},\;\; \underbrace{\text{prev}(L_{k-1})}_{\text{previous page archetype \& density}},\;\; \underbrace{a_k}_{\text{8-way target archetype}},\;\; \underbrace{k / N}_{\text{page progress}},\;\; \underbrace{c}_{\text{doc regime}}\;\Big]
   $$
   - **Continuation-specific inductive biases:**
     * Masks continuation cargo-column velocity weights down when a page has no cargo/container body (e.g., pure `legal_terms` or `freight_schedule`).
     * Adds **`_two_column_separation_penalty`** ($\lambda = 2.5$) so 2-column fine-print legal clause pages maintain a crisp central gutter (`legal_clauses_col1.x2 + 0.006 <= legal_clauses_col2.x1`).
     * Enforces **document-grouped train/val splits** (`source_document_id`) so pages from the same PDF never straddle train and validation!
   - **Data efficiency win:** Every single continuation page (`p2`, `p3`, `p4`, `p5`) becomes a training example for one shared `ContinuationPageDiTFlow`—yielding **`1,724` training pages** instead of starving on just `46` 4-page and `14` 5-page whole documents!

---

## 7. Complete Architectural Progression & Measured Scoreboard

| Dimension | `MacroLayoutCVAE` (v2) | `MacroLayoutFlow` (v1 MLP) | **`MacroLayoutDiTFlow` (v3 Page-0)** | **`ContinuationPageDiTFlow` (v4 Stage 2b)** |
|---|---|---|---|---|
| **Generative Paradigm** | 1-shot decode from `32-D` Gaussian latent | `24`-step Heun RK2 OT-CFM (flat vector) | `24`-step Heun RK2 OT-CFM (typed token set) | Autoregressive `24`-step Heun RK2 OT-CFM (`p2..p5`) |
| **Backbone** | ResBlock Encoder/Decoder + 12 heads | 4 × AdaLN ResBlock MLP (`dim=320`) | **4-Layer, 6-Head AdaLN-Zero DiT (`d=192`)** | **4-Layer, 6-Head AdaLN-Zero DiT (`d=192`)** |
| **State Space / Tokens** | `145-D` flat (10 coarse zones) | `148-D` flat (+ aspect, topo, density) | **`258-D` (`21` fine slots × `10` + `48` global)** | **`162-D` (`14` cont slots × `10` + `22` global)** |
| **Conditioning** | `19-D` doc regime | `19-D` doc regime | **`20-D`** (+ 3-way `1p/2p/3+p` bucket) | **`57-D`** (`s(L_0)` + `L_{k-1}` + archetype + $k/N$ + regime) |
| **Parameters** | `818,513` | `1,307,796` | `2,017,722` (`2,038,266` inpaint) | `2,175,552` (`2,186,112` inpaint) |
| **Absent-Slot Handling** | Unmasked (zero-bias on optional zones) | Unmasked | **Presence-masked MSE & Hungarian OT** | **Presence-masked MSE, cargo & Hungarian OT** |
| **Sample Weighting** | Gold `1.5` / Silver `1.0` | Gold `1.5` / Silver `1.0` | **Uniform `1.0`** *(updated for finalized v4)* | **Uniform `1.0`** *(all 1,724 pages)* |
| **Partial Editing** | Not supported | Not supported | **OT-Rail + Native Mask-Conditioned Inpainting & `FlowEdit`** | **OT-Rail + Native Mask-Conditioned Inpainting & `FlowEdit`** |
| **Active-Dim Std (`mean` / `p50`)** | `0.672` / `0.712` | `0.864` / `0.894` | **`0.904` / `0.987`** (`258-D` p50 = `1.009`) | Tracked per-stage in `train_multipage_flow_v4.py` |
| **[Gate 1] Realism AUC (↓ better)** | `~0.840` | `0.8243 ± 0.0196` | **`0.7775 ± 0.0544`** (**`-4.7 pp`** jump!) | Validated via 4-Gate multi-page eval |
| **[Gate B] Forensic Purity** | `99.48%` | `100.00%` | **`100.00%`** (`0.000000` coarse & 21-slot overlap) | **`100.00%`** (`0.000000` 14-slot overlap, zero-GT distractors) |
| **[Gate C] TSTR `Δ Macro-F1`** | `-0.019` | `-0.0189` | **`-0.0085`** (**`+1.04 pp`** closer to Base!) | Evaluated in full v4 run |
| **Training Dataset (`v4` Finalized)** | `1,217` docs (`v2`) | `1,217` docs (`v1`) | **`1,870` Page-0 docs (`0` unlabeled, 100% leak-free)** | **`1,724` `p2..p5` pages (`1,248` multi-page docs)** |

---

## 8. Unified Configuration Reference

Defined in [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py) (`MacroLayoutFlowConfig`, `MacroLayoutDiTConfig`) and [`continuation_flow.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py) (`ContinuationDiTConfig`):

| Parameter | `MacroLayoutFlowConfig` (v1) | `MacroLayoutDiTConfig` (v3/v4 Stage 1) | `ContinuationDiTConfig` (v4 Stage 2b) | Role / Tuning Guidance |
|---|---:|---:|---:|---|
| **Width / Depth / Heads** | `320` / `4` blocks / — | `d=192` / `4` layers / `6` heads | `d=192` / `4` layers / `6` heads | `mlp_ratio = 2.5` (`480` FFN dim) in DiT blocks. |
| `time_embed_dim` / `cond_embed_dim` | `64` / `64` | `64` / `64` (`128-D` mod) | `64` / `96` (`160-D` mod) | Wider `cond_embed_dim` in Stage 2b accommodates `57-D` multi-page context. |
| `dropout` | `0.05` | `0.05` | `0.05` | Kept light to preserve crisp velocity gradients. |
| `epochs` / `batch_size` / `lr` | `300` / `64` / `1.2e-3` | `260` (`1500` base / `500` inpaint) / `64` / `1.0e-3` (`3e-4` inpaint) | `450` (`1000` base / `400` inpaint) / `64` / `8.0e-4` (`3e-4` inpaint) | Default `ScheduleFreeAdamW` (`wd=1e-4`, `warmup_fraction=0.05`, grad clip `2.0`; optional `AdamW` + cosine); best checkpoint selected on fixed 8-point `val_vel_mse`. |
| `val_t_grid_size` | `8` | `8` | `8` | Deterministic stratified `(x_0, t [, pin_mask])` validation grid for variance-free `best_epoch` tracking. |
| `inpaint_conditioning` / `warm_start_checkpoint` | — | `False` / `None` (`True` + `trained-v4-xl` in YAML) | `False` / `None` (`True` + `trained-v4-long` in YAML) | Enables widened `[x_t, m, m*x_1]` inputs (`slot 10→21`, `global G→3G`) with ControlNet zero-init warm-start. |
| `inpaint_mask` (`InpaintMaskConfig`) | — | `20/30/30/20` (`local 1–3`, `pin_global 0.35`) | `20/30/30/20` (`local 1–2`, `pin_global 0.35`) | On-the-fly structured mask curriculum (`empty / band / random / local`); reuses existing `v4` blueprints. |
| `cond_drop_prob` | `0.15` | `0.15` | `0.15` | Condition dropout probability enabling CFG. |
| `use_minibatch_ot` | `True` | `True` (presence-masked) | `True` (presence-masked) | Exact $B \times B$ Hungarian OT pairing before interpolation. |
| `overlap` / `hierarchy` / `col_order` / `two_col` | `3.0` / `1.5` / `2.5` / — | `3.5` / `1.5` / `2.5` / — | `3.0` / `1.5` / `2.0` / `2.5` | Weights on $t^2$-scaled LACE penalties on $\hat{x}_1$. |
| **Sample Weights** (`gold / silver / unlab`) | `1.0` / `1.0` / — | **`1.0` / `1.0` / `1.0`** | **`1.0` / `1.0` / `1.0`** | Uniform weighting across finalized `v4` corpus (`0` unlabeled). |
| `n_steps` / `cfg_scale` (sampling) | `24` / `1.35` | `24` / `1.35–1.45` | `24` / `1.35–1.45` | Heun RK2 ODE solver (`48` NFE); `16–32` steps is the sweet spot. |
| `noise_scale` / `min_l1_novelty` | `1.0` / `0.015` | `1.0` / `0.015` | `1.0` / — | Controls tail exploration and enforces anti-memorization separation. |
| `t_start` (`FlowEdit` only) | — | `0.45` (`[0.10, 0.90]`) | `0.45` | Partial backward OT noise jump for neighborhood augmentation. |

---

## 9. Literature Foundations & Citations

1. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023).** *Flow Matching for Generative Modeling.* ICLR 2023. *(Simulation-free Conditional Flow Matching theorem and straight optimal-transport conditional paths.)*
2. **Liu, X., Gong, C., & Liu, Q. (2023).** *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. *(Intuitive crossing-elimination view of straight linear ODE transport and low-step sampling.)*
3. **Tong, A., Fatras, K., Malkin, N., Huguet, G., Zhang, Y., Rector-Brooks, J., Wolf, G., & Bengio, Y. (2024).** *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024. *(Minibatch OT-CFM using exact Hungarian linear assignment to straighten flow trajectories and preserve multi-modal variance.)*
4. **Peebles, W., & Xie, S. (2023).** *Scalable Diffusion Models with Transformers (DiT).* ICCV 2023. *(Tokenized Transformer velocity backbone with zero-initialized Adaptive Layer Normalization—AdaLN-Zero—conditioning.)*
5. **Guerreiro, J. J. A., Inoue, N., Masui, K., Otani, M., & Nakayama, H. (2024).** *LayoutFlow: Flow Matching for Layout Generation.* ECCV 2024. *(Continuous Flow Matching over structured document layout sets outperforming diffusion and VAEs with far fewer steps.)*
6. **Chen, J., Zhang, R., Zhou, Y., & Chen, C. (2024).** *Towards Aligned Layout Generation via Diffusion Model with Aesthetic Constraints (LACE).* ICLR 2024. *(Time-weighted differentiable overlap, alignment, and hierarchy constraints applied to the 1-step clean estimate $\hat{x}_1$.)*
7. **Kulikov, V., Kleiner, M., Huberman-Spiegelglas, I., & Michaeli, T. (2024).** *FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models.* arXiv:2412.08629. *(Inspiration for partial-time OT neighborhood jumps preserving seed structure while exploring local variations.)*
8. **Ho, J., & Salimans, T. (2022).** *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop / arXiv:2207.12598. *(Condition dropout during training and extrapolated velocity guidance at inference.)*
9. **Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018).** *Neural Ordinary Differential Equations.* NeurIPS 2018. *(Continuous Normalizing Flow formulation and ODE integration.)*
10. **Zhang, L., Rao, A., & Agrawala, M. (2023).** *Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet).* ICCV 2023. *(Zero-initialized input-widening warm-start preserving pretrained model outputs at step 0 while adding spatial conditioning channels.)*
11. **Lugmayr, A., Danelljan, M., Romero, A., Yu, F., Timofte, R., & Van Gool, L. (2022).** *RePaint: Inpainting Using Denoising Diffusion Probabilistic Models.* CVPR 2022. *(Training-free replacement-path inpainting baseline contrasted with native mask-conditioned inpainting.)*
12. **Defazio, A., Yang, X. A., Mehta, H., Mishchenko, K., Khaled, A., & Cutkosky, A. (2024).** *The Road Less Scheduled (Schedule-Free AdamW).* NeurIPS 2024. *(Schedule-free iterate averaging optimizer used across our Flow and Inpainting trainers with explicit `train()` / `eval()` weight-swap lifecycle.)*

---

**Next:** Read **[05 — Dual-Topology Realizer & Geometric Hardening (Upgrade B)](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/05-dual-topology-realizer-upgrade-b.md)** for how sampled blueprints are realized into `100.00%`-clean OCR-space training documents, and **[06 — `MacroLayoutDiTFlow` (v3) Benchmarks & Operations](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/06-dit-flow-21slots-inpainting-and-flowedit.md)** for full CLI commands and live probe reports.
