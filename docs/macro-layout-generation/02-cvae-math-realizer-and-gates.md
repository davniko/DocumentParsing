# 02 — `MacroLayoutCVAE` Foundations, Mathematics, Realizer Mechanics, 5-Gate Audits & Citations

This guide builds up from standard Autoencoders and VAEs to the exact Conditional VAE (`MacroLayoutCVAE`) and Quadrant-Atomic Realizer currently deployed in Track 3, explains *why* every mathematical term is present, walks through our 5-Gate zero-training validation results, and cites the underlying literature.

---

## 1. From Autoencoder → VAE → Conditional VAE with a Learned Prior

### Step 1: Standard Autoencoder vs. Variational Autoencoder (VAE)
- A standard **Autoencoder** compresses an input layout vector $x \in \mathbb{R}^{145}$ into a deterministic code $z = f_\phi(x)$ and reconstructs $\hat{x} = g_\theta(z)$. It reconstructs training layouts accurately, but its latent space has "holes"—sampling a random $z$ usually decodes to garbage.
- A **Variational Autoencoder (VAE)** fixes this by encoding $x$ into a *distribution* $q_\phi(z \mid x) = \mathcal{N}(\mu_q(x), \operatorname{diag}(\sigma_q^2(x)))$ and regularizing it toward a known prior $p(z) = \mathcal{N}(0, I)$ via the KL divergence $D_{\text{KL}}(q_\phi(z \mid x) \,\|\, p(z))$. At generation time, we sample $z \sim \mathcal{N}(0, I)$ and decode $\hat{x} = g_\theta(z)$.
- Using the **reparameterization trick**, $z = \mu_q + \sigma_q \odot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$, gradients flow cleanly back through $\mu_q$ and $\sigma_q$.

### Step 2: Why a *Conditional* VAE (CVAE) — and Why a *Learned Conditional Prior*?
With an unconditional VAE, we cannot ask for *"a 1-page non-negotiable boutique forwarder HBL with 0 containers for an Egypt ACID corridor"*.

A **Conditional VAE** (Sohn et al., NIPS 2015) feeds a condition vector $c \in \mathbb{R}^{19}$ into both the encoder $q_\phi(z \mid x, c)$ and the decoder $p_\theta(x \mid z, c)$.

In `MacroLayoutCVAE`, we go one step further and parameterize a **learned conditional Gaussian prior** $p_\psi(z \mid c)$:

$$
p_\psi(z \mid c) = \mathcal{N}\!\left(\mu_p(c),\; \operatorname{diag}\!\left(\sigma_p^2(c)\right)\right),
\qquad
q_\phi(z \mid x, c) = \mathcal{N}\!\left(\mu_q(x, c),\; \operatorname{diag}\!\left(\sigma_q^2(x, c)\right)\right)
$$

**Plain-language intuition:** A single fixed $\mathcal{N}(0, I)$ prior forces completely different document families (compact 1-page bulk-grain waybills vs. dense 5-container major-liner B/Ls) to map onto the *same* Gaussian ball around the origin, forcing the decoder to do all conditional separation alone. A learned conditional prior lets each condition $c$ carve out its **own mean $\mu_p(c)$ and spread $\sigma_p(c)$** in the 32-D latent space.

---

## 2. Architecture of `MacroLayoutCVAE` (`818,513` Parameters)

Implemented in [`model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/model.py):

```mermaid
flowchart LR
    C["Condition c (19-D)"] --> CE["cond_encoder MLP (19 -> 64)"]
    CE --> PR["prior_net MLP (64 -> 128 -> 64)"]
    PR --> MP["mu_p, logvar_p (32-D each)"]

    X["Blueprint x (145-D)"] --> CAT1["Concat(x, ce) (209-D)"]
    CE --> CAT1
    CAT1 --> ENC["enc_in + 2x PreNorm ResBlock (256-D)"]
    ENC --> MQ["mu_q, logvar_q (32-D each)"]

    MQ --> REP["Training: z = mu_q + sigma_q * eps"]
    MP --> SAMP["Sampling: z = mu_p + (T * sigma_p) * eps"]

    REP --> CAT2["Concat(z, ce) (96-D)"]
    SAMP --> CAT2
    CE --> CAT2
    CAT2 --> DEC["dec_in + 3x PreNorm ResBlock (256-D)"]
    DEC --> HEADS["12 Typed Output Heads (Sigmoid / Softmax / Logits -> 145-D)"]
```

- **Pre-Norm Residual Blocks (`_ResBlock`):** `LayerNorm → SiLU → Linear(256, 256) → Dropout(0.10) → LayerNorm → SiLU → Linear(256, 256)` with skip connection.
- **12 Dedicated Output Heads:** Rather than dumping all 145 heterogeneous coordinates, binary flags, and categorical enums through one MSE layer, the decoder uses typed heads:
  - Continuous bounded outputs (`sigmoid`): `geom_typo` (`10×6`), `cargo_spans` (`10`), `aux_rects` (`8`), `hints_cont` (`3`).
  - Binary flags (`BCEWithLogits`): `present` (`10`), `cargo_flags` (`3`), `aux_flags` (`3`), `hints_pairs` (`6`).
  - Multi-class categoricals (`CrossEntropy`): `align` (`10×3`), `notify_placement` (`4`), `deliv_placement` (`4`), `bl_placement` (`4`).
- **Variance Clamping:** $\log \sigma_p^2 \in [-5, 2]$ and $\log \sigma_q^2 \in [-6, 2]$ prevent numerical overflow or singular collapses during early epochs.

---

## 3. Complete Training Objective (Math + Meaning)

For each blueprint $x_i$ with condition $c_i$ and reliability weight $w_i$ (`1.5` for gold real, `1.0` for R33 silver, normalized by batch mean $\bar{w}$), the total per-document training objective is:

$$
\mathcal{L}_i = \mathcal{L}_{\text{recon}}(x_i, \hat{x}_i) + \beta(e)\,\mathcal{L}_{\text{KL}}^{\text{FB}}(q_i \,\|\, p_i) + \lambda_{\text{ov}}\,\mathcal{L}_{\text{ov}}(\hat{x}_i) + \lambda_{\text{hier}}\,\mathcal{L}_{\text{hier}}(\hat{x}_i) + \lambda_{\text{col}}\,\mathcal{L}_{\text{col}}(\hat{x}_i)
$$

### 3.1 Weighted Masked Reconstruction Loss $\mathcal{L}_{\text{recon}}$

$$
\mathcal{L}_{\text{recon}} = 1.5\,\mathcal{L}_{\text{present}} + 18.0\,\mathcal{L}_{\text{geom}} + 0.45\,\mathcal{L}_{\text{align}} + 6.0\,\mathcal{L}_{\text{cargo}} + 0.65\,\mathcal{L}_{\text{place}} + 0.45\,\mathcal{L}_{\text{aux\_f}} + 1.5\,\mathcal{L}_{\text{aux\_r}} + 4.0\,\mathcal{L}_{\text{hints}}
$$

- **Why masked?** Absent zones (`gt_present == 0`) and absent logos/stamps (`gt_aux_flags == 0`) are masked out of `SmoothL1` and `CrossEntropy` so the decoder never wastes capacity memorizing dummy placeholder coordinates.
- **Why heavy `18.0×` weight on $\mathcal{L}_{\text{geom}}$ and `6.0×` on $\mathcal{L}_{\text{cargo}}$?** Spatial boxes use Huber / Smooth-L1 ($\beta_{\text{Huber}} = 0.05$) in normalized `[0, 1]` units, whose raw numerical magnitude (`~0.01–0.05`) is roughly `20×` smaller than cross-entropy logits (`~0.5–1.5`). Weighting balances gradient magnitudes across geometry and discrete attributes.

### 3.2 Analytical KL Divergence with Free Bits & 2-Cycle Annealing

Between two 32-D diagonal Gaussians $q = \mathcal{N}(\mu_q, \sigma_q^2)$ and $p = \mathcal{N}(\mu_p, \sigma_p^2)$, the per-dimension KL divergence has an exact closed form:

$$
d_k = \frac{1}{2}\!\left(\log \sigma_{p,k}^2 - \log \sigma_{q,k}^2 + \frac{\sigma_{q,k}^2 + (\mu_{q,k} - \mu_{p,k})^2}{\sigma_{p,k}^2} - 1\right), \qquad k = 1, \dots, 32
$$

- **Free Bits Floor (Kingma et al., NIPS 2016):** During our early prototype, standard KL drove $q \to p$ completely (`val_kl = 0.0057`), causing **posterior collapse** where the decoder ignored $z$ and generated identical average blueprints for any condition $c$. Clamping each dimension at $\lambda_{\text{fb}} = 0.15$ nats before summing:

$$
\mathcal{L}_{\text{KL}}^{\text{FB}} = \sum_{k=1}^{32} \max(d_k,\; 0.15)
$$

  gives every latent dimension a "free information budget" of `0.15` nats (`4.8` nats total floor across 32 dims), keeping the latent space actively utilized (`val_kl ≈ 8.0` nats).
- **2-Cycle Cyclical Annealing (Fu et al., NAACL 2019):** Over `epochs = 200` (`cycle_len = 100`), $\beta(e) = 0.08 \cdot \min\!\left(1.0,\; 1.4 \cdot \frac{(e-1) \bmod 100}{99}\right)$ ramps from `0 → 0.08` twice, acting as a warm restart that lets the model first lock in sharp geometry and then regularize latent smoothness.

### 3.3 Differentiable Geometric Regularization Losses

Borrowed conceptually from constrained layout synthesis (*LACE*, ICLR 2024), three differentiable penalties discourage physically illegal layouts *inside backpropagation*:

1. **Pairwise Inter-Zone Overlap ($\lambda_{\text{ov}} = 4.0$):** Converts predicted $(c_x, c_y, w, h)$ into corners $(x_1, y_1, x_2, y_2)$ and penalizes the mean pairwise intersection area across all present upper-triangle zone pairs $(i < j)$.
2. **Vertical Reading Hierarchy ($\lambda_{\text{hier}} = 2.0$):** Penalizes inversions of canonical B/L top-to-bottom order (`header_banner → shipper → consignee → route_vessel → cargo_header → cargo_body → footer_issue`) via $\operatorname{ReLU}((c_{y,\text{top}} + 0.02) - c_{y,\text{bot}})$.
3. **5-Column Cargo Monotonicity ($\lambda_{\text{col}} = 3.0$):** Enforces minimum column width (`0.06`) and left-to-right ordering (`marks → pkgs → desc → weight → volume`) via $\operatorname{ReLU}((x_{1,j} + 0.06) - x_{2,j})$ and $\operatorname{ReLU}((x_{1,j} + 0.06) - x_{1,j+1})$.

---

## 4. Sampling, Novelty Filtering, and Deterministic Projection

At generation time (`sample_macro_blueprints`):
1. Given target conditions $\{c_i\}$, sample $z_i = \mu_p(c_i) + T \cdot \sigma_p(c_i) \odot \varepsilon_i$ (`temperature = 1.05`).
2. Decode $\hat{x}_i = \text{decode}(z_i, c_i)$.
3. **L1 Novelty Filter:** Compute the minimum mean L1 distance on the `60-D` zone geometry slice against all `1,217` real training blueprints; reject and resample (up to `4×` rounds) any sample closer than `min_l1_novelty = 0.020`.
4. **Deterministic Zero-Overlap Projection (`project_blueprint`):** Runs a fast deterministic pass enforcing strict column separation across `gutter_x`, vertical non-overlap clearance in the left and right columns, `route_vessel` below both party columns, `cargo_header → cargo_body → footer_issue` strict ordering, and valid 5-column cargo spans. Result: **`100.0%` exact `0.000000` zone overlap across all sampled blueprints**.

---

## 5. Quadrant-Atomic Realizer & Fail-Closed Purity Guards (`realizer.py`)

A blueprint only specifies *where macro zones go*. [`realize_macro_blueprint`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py) turns that blueprint into a real-OCR training document:

```mermaid
flowchart TD
    BP["Projected MacroLayoutBlueprint"] --> PICK["Pick Compatible 3-Donor Tuple (A: Left+Route, B: Banner+Right/BL, C: Cargo+Footer+Riders)"]
    PICK --> QUAD["find_clean_quadrant on A & B + find_clean_seam on C"]
    QUAD --> COH["Pre-Assembly Coherence: Negotiability, 3-Way Font Ratio [0.82,1.22], 3-Way Brand, Corridor, Freight, Optional Party Ownership"]
    COH --> PLACE["CVAE-Guided Placement: gutter_x, outer margins, banner align, bl_placement, logo reservation, 5-Col CargoColumnSubGrid warp"]
    PLACE --> REW["Rewrite Stale Donor-C Literals (B/L, Vessel, Voyage, POL, Exporter/Consignee Country)"]
    REW --> JIT["rectangle_order + Calibrated v2 PaddleLayoutJitterPolicy"]
    JIT --> GUARD["Fail-Closed Gate-B & Gate-0: 0 Collisions (IoU<=0.30), 0 Dup Cargo Headers, 0 Rider B/L Conflicts, 100% OCR Grounding, Canonical R33 Target"]
    GUARD --> REC["Verified Synthetic Training Record"]
```

**Why three design details in `realizer.py` proved decisive (v1 → v2 audit):**
1. **Quadrant-Atomic Upper Blocks:** Early v1 sliced Donor A's upper half into individual party sub-zones (`shipper`, `consignee`, `notify`, `route_vessel`) via regex needles—causing street-address continuation lines to detach from their parent party. Switching to verified zero-crossing geometric quadrants (`find_clean_quadrant`) eliminated address splitting completely.
2. **Decoupled Native Glyph Heights vs. Vertical Whitespace Scaling:** Rather than shrinking bounding box heights uniformly to fit tighter vertical budgets (which creates an immediate `box_h` discriminator giveaway), glyph heights stay tightly locked to authentic OCR heights (`font_scale ∈ [0.95, 1.05]`) while only inter-line vertical spacing compresses (`y_spacing_scale ∈ [0.84, 1.08]`), and blocks that would exceed column width at `scale_x < 0.78` are rejected cleanly instead of clamped into right-margin collisions.
3. **Exact Canonical R33 Target Merge (`validated.canonical_target()`):** Merges `billOfLadingNumber` / `masterBillOfLadingNumber` from B; `negotiability` / `parties` / `transport` / `route` from A (with exact quadrant ownership of `deliveryAgent` and `forwardingAgent`); and `containerInformation` / `goodsItemDetails` / `freight` / `placeOfIssue` / `issueDate` / `shippedOnBoardDate` from C—validated strictly via `BillOfLadingR33DirectTarget.canonical_target()` so required explicit-null keys like `notifyParties[*].sameAs: null` are preserved byte-for-byte.

---

## 6. Five-Gate Zero-Training Benchmark Results (Matched `n = 200` / Arm)

Before spending GPU hours on full training runs, every generator is audited across **five orthogonal zero-training gates**:
- **Gate 1 (Spatial Realism & Diversity):** 5-fold CV logistic discriminator AUC (`0.50` = indistinguishable from real) + within-set diversity (`real = 0.572`) + `%` novel (`cos < 0.85`).
- **Gate A (Unseen Boutique Coverage):** Nearest-neighbor coverage gain on the `150` strictly unseen Gate-2 boutique PDFs.
- **Gate B (Forensic Purity):** 9 automated structural & semantic checks (box collisions `IoU > 0.30`, duplicate cargo headers, brand conflicts, exporter/consignee country conflicts, Egypt ACID corridor leaks, negotiability conflicts, stale rider B/L IDs, grounding failures).
- **Gate C (TSTR Unseen-Real Transfer):** Pure-NumPy 2-layer MLP trained *only* on synthetic spatial+caption features (`400` matched docs) and tested zero-shot on 9-role extraction across the `170` unseen real eval docs.
- **Gate D (R33 Zero-Shot Fidelity):** Official `structured_metrics` of our finished R33 `final-adapter` decoding `200` generated samples zero-shot.

| Generator Arm | Gate 1 AUC ↓ | Div | Nov% | Gate A `dSim` ↑ | Gate A `dUnc` ↓ | Gate B Clean ↑ | Gate C 9-Role F1 ↑ (`dF1`) | Gate D R33 Comp / Field F1 (`JSON%` / `EM%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base R34 Only | `0.6223` | `0.581` | `59.5%` | `+0.0096` | `-8.67 pp` | `29.5%` | `0.4840` (`+0.0000`) | *(in-domain baseline)* |
| Zone-Mix v2.3 | `0.7975` | `0.578` | `91.5%` | `+0.0113` | `-7.33 pp` | `79.0%`* | `0.5157` (`+0.0317`) | `99.17%` / `98.35%` (`100%` / `53.0%`) |
| Quadrant-Mix v1 | `0.8300` | `0.567` | `100.0%` | `+0.0095` | `-10.00 pp` | `81.0%`* | `0.5165` (`+0.0325`) | `97.65%` / `95.13%` (`100%` / `10.0%`) |
| Boutique-Elastic QM | `0.8817` | `0.551` | `99.0%` | `+0.0117` | `-9.33 pp` | `80.0%`* | `0.5203` (`+0.0363`) | `98.12%` / `94.37%` (`100%` / `4.0%`) |
| **Track 3 Macro-CVAE v2** | `0.8023` | **`0.584`** | **`99.5%`** | `+0.0087` | `-5.33 pp` | **`100.0%`** | **`0.5206` (`+0.0366`)** | `96.54%` all / **`97.42%` vj** (`95.35%` Field, `96%` / `15.5%`) |
| **Portfolio (`ZM+QE+T3`)** | **`0.7968`** | `0.581` | `96.0%` | **`+0.0121`** | `-9.33 pp` | `88.0%`* | `0.5174` (`+0.0334`) | *(blended)* |

*\*Note: After porting Track 3's Gate-B collision/duplicate-header/rider-B/L guards into `zone_mix.py` and `quadrant_mix.py`, the full 684-doc rebuilt Arm C Portfolio achieved **`98.83%` Gate B clean** (`0.0%` collisions, `0.0%` duplicate headers).*

---

## 7. Authoritative Literature & Idea Sources

1. **Conditional Variational Autoencoder (CVAE):**
   Kihyuk Sohn, Honglak Lee, Xinchen Yan, *"Learning Structured Output Representation using Deep Conditional Generative Models"*, **NeurIPS (NIPS) 2015**. *(Source of conditional recognition/prior/decoder formulation $q_\phi(z|x,c)$, $p_\psi(z|c)$, $p_\theta(x|z,c)$.)*
2. **Free-Bits KL Floor:**
   Diederik P. Kingma, Tim Salimans, Rafal Jozefowicz, Xi Chen, Ilya Sutskever, Max Welling, *"Improved Variational Inference with Inverse Autoregressive Flow"*, **NeurIPS (NIPS) 2016**. *(Source of per-dimension KL floor $\max(d_k, \lambda)$ preventing posterior collapse.)*
3. **Cyclical KL Annealing:**
   Hao Fu, Chunyuan Li, Xiaodong Liu, Jianfeng Gao, Asli Celikyilmaz, Lawrence Carin, *"Cyclical Annealing Schedule: A Simple Approach to Mitigating KL Vanishing"*, **NAACL 2019**. *(Source of multi-cycle $\beta(e)$ schedule.)*
4. **Stochastic Layout VAE:**
   Akash Abdu Jyothi, Thibaut Durand, Jiawei He, Leonid Sigal, Greg Mori, *"LayoutVAE: Stochastic Scene Layout Generation From a Label Set"*, **ICCV 2019**. *(Inspiration for conditional multi-element bounding-box VAEs.)*
5. **Discrete Diffusion & Autoregressive Layout Baselines (Comparative Context):**
   - Naoto Inoue, Kotaro Kikuchi, Edgar Simo-Serra, Mayu Otani, Kota Yamaguchi, *"LayoutDM: Discrete Diffusion Model for Controllable Layout Generation"*, **CVPR 2023**.
   - Zhaoyun Jiang, Jiaqi Guo, Shizhao Sun, Huayu Deng, Zhongkai Wu, Vuksan Mijovic, Zijiang James Yang, Jian-Guang Lou, Dongmei Zhang, *"LayoutFormer++: Conditional Graphic Layout Generation via Constraint Serialization and Decoding Space Restriction"*, **CVPR 2023**.
6. **Differentiable Geometric Constraints in Continuous Layout Generation (LACE):**
   Jian Chen, Ruiyi Zhang, Yufan Zhou, Rajiv Jain, Zhiqiang Xu, Ryan Rossi, Changyou Chen, *"Towards Aligned Layout Generation via Diffusion Model with Aesthetic Constraints"*, **ICLR 2024** (`arXiv:2402.04754`). *(Source of differentiable overlap/alignment regularization and time-weighted constraint scheduling in Upgrade A.)*
7. **Flow Matching & Minibatch Optimal Transport (Upgrade A Foundation):**
   - Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le, *"Flow Matching for Generative Modeling"*, **ICLR 2023**.
   - Alexander Tong, Kilian Fatras, Nikolay Malkin, Guillaume Huguet, Yanlei Zhang, Jarrid Rector-Brooks, Guy Wolf, Yoshua Bengio, *"Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport"*, **TMLR 2024**.
   - Julian Jorge Andrade Guerreiro, Naoto Inoue, Kento Masui, Mayu Otani, Hideki Nakayama, *"LayoutFlow: Flow Matching for Layout Generation"*, **ECCV 2024** (`arXiv:2403.18187`).
8. **Classifier-Free Guidance (CFG):**
   Jonathan Ho, Tim Salimans, *"Classifier-Free Diffusion Guidance"*, **NeurIPS 2021 Workshop / arXiv:2207.12598 (2022)**.
