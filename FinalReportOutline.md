# Final Project Report Outline: Parade of Experts (PoE)

**Author:** Ross Berger  
**Course:** ECE-110 — UCSC Fall Quarter 2026  

---

## Abstract (~150–200 words)
* **Problem Statement:** Traditional feed-forward networks and static Mixture-of-Experts (MoE) layers expend uniform computation on every input regardless of ambiguity, while depth-recurrent architectures struggle with unstable halting and expert collapse.
* **Proposed Approach:** Introduce **Parade of Experts (PoE)**, a recurrent, adaptive-compute Mixture-of-Experts architecture that encodes an image into a 1D working-memory vector (the *"potato"*, $z_t \in \mathbb{R}^d$) and iteratively routes it through a sequence of gated-residual specialist modules under a step-aware central controller.
* **Methodology Highlights:** Detail the **Oracle-Guided Winner-Take-All (WTA)** training paradigm, smooth exponential halting supervision ($y_{\text{halt}} = \exp(-g \cdot \mathcal{L}_{\text{CE}})$), scheduled trajectory sampling, and two load-balancing mechanisms: DeSieno Conscience EMA vs. Darwinian Culling & Cloning via Marginal Regret.
* **Key Findings:** Summarize CIFAR-10 results (~`90.9%–91.2%` test accuracy, `>97%` router-to-oracle agreement, adaptive test-time compute averaging `0.28–1.16` expert passes depending on `min_steps` and halting threshold $\theta$), alongside lessons learned from the $2 \times 2$ ablation across expert count ($N \in \{1, 8\}$) and maximum recurrent depth ($T_{\max} \in \{1, 3\}$).

---

## 1. Introduction & Project Motivation
### 1.1 The Inefficiency of Static Depth
* Contrast "easy" inputs (e.g., high-contrast airplanes against clear sky) with "hard" or occluded inputs (e.g., ambiguous cats vs. dogs) that receive identical FLOP budgets in standard CNNs/ViTs.
* Explain how decoupling **total parameter capacity** (number of experts $N$) from **per-sample inference compute** (sparse top-1 routing + early exit) improves computational and memory efficiency.

### 1.2 Cognitive Inspiration: Global Workspace Theory (GWT)
* Connect PoE to Baars' (1988) *Global Workspace Theory* and Bengio's (2017) *Consciousness Prior*.
* Frame the 1D latent vector $z_t$ ("the potato") as a shared working-memory bottleneck inspected by a central coordinator and iteratively refined by localized unconscious specialists ($E_1, \dots, E_N$).

### 1.3 Stepping Stone Toward Non-Backpropagation Credit Assignment
* Motivate why PoE is uniquely suited for future biologically plausible learning rules (e.g., Reward-Modulated STDP, Forward-Forward, or local Hebbian updates):
  * **Spatial Credit Isolation:** Top-1 discrete routing quarantines active parameter updates to a single specialist per pass.
  * **Temporal Credit Shortcut:** Evaluating local loss reduction after every pass ($\mathcal{L}_t \to \mathcal{L}_{t+1}$) provides an immediate step-wise reward signal without requiring full Backpropagation Through Time (BPTT).

---

## 2. Background & Related Work
* **Depth-Recurrent Networks & Looped Expressivity:** *Universal Transformers* (Dehghani et al., 2019), Adaptive Computation Time (ACT; Graves, 2016), and theoretical expressivity of looped layers (Saunshi et al., 2025).
* **Recurrent & Reused Mixture of Experts:** Compare PoE against *Deep Recurrent MoE* (Chazan et al., 2017), *MoEUT* (Csordás et al., 2024 — which dropped ACT due to training instability), *DynaMix* (Hemmer et al., 2025), and *MoRE* (Qiu et al., 2026). Highlight PoE's distinguishing features: a single shared step-aware router, sparse top-1 sequential refinement of a shared working-memory vector, and stable supervised early halting.
* **Competitive Learning & Anti-Collapse Mechanisms:** DeSieno's (1988) conscience mechanism ("blue-shelling" dominant winners) vs. neuroevolutionary niche splitting.

---

## 3. Architecture & Implementation Methodology
*(Reference code: [`cifar_10_parade_of_experts_training_script.py`](file:///home/user/vscodeprojects/parade_of_experts/cifar_10_parade_of_experts_training_script.py) and [`parade_of_experts_with_evo.py`](file:///home/user/vscodeprojects/parade_of_experts/parade_of_experts_with_evo.py); include [`PoEDiagram.png`](file:///home/user/vscodeprojects/parade_of_experts/PoEDiagram.png))*

### 3.1 Core Architectural Modules
1. **`ConvPotatoEncoder` (4-Stage Residual Stem):**
   * Explain why our initial 3-layer conv stem suffered from a severe spatial bottleneck on CIFAR-10, and how upgrading to a 4-stage `ResidualConvBlock` stem (`32x32 -> 16x16 -> 8x8 -> 4x4` $\to$ Global Avg Pool $\to z_0 \in \mathbb{R}^{256}$) preserved rich semantic features in the 1D potato.
2. **The `Expert` Pool (GRU-Style Gated Residual Updates):**
   * Formulate the specialist MLP transformation $\Delta z_t = \text{MLP}(z_t)$ and per-dimension sigmoid gate $g_t = \sigma(W_g[z_t; \Delta z_t] + b_g)$ yielding $z_{t+1} = \text{LayerNorm}(z_t + g_t \odot \Delta z_t)$ to prevent catastrophic forgetting across passes.
3. **`ParadeController` (Step-Aware Coordinator):**
   * Detail step-embedding injection ($z_t + e_t$) and the three output heads: linear `classifier` ($\hat{y}_t$), 2-layer `router` ($r_t$), and 2-layer `halter` ($h_t$).

### 3.2 Oracle-Guided Winner-Take-All (WTA) Training
* **Overcoming Non-Differentiable Routing:** Instead of noisy REINFORCE or soft Gumbel-Softmax relaxations, evaluate all $N$ experts in parallel during training lookahead to identify the true loss-minimizing expert $i^*_b = \arg\min_i \mathcal{L}_{\text{CE}}(\hat{y}_{t+1, i}, y_b)$.
* **Exclusive Task Gradient & Progressive Step Weighting:** Backpropagate classification loss exclusively through the winning expert's branch, weighting deeper steps higher ($w_t = [0.5, 1.0, 1.5, 2.0]$) so experts are incentivized to refine features rather than offloading everything onto the encoder at $t = 0$.
* **Direct Router Supervision:** Train the router via Cross-Entropy directly against the Oracle winner $i^*_b$.

### 3.3 Smooth Exponential Halting Supervision & Inference Gating
* **Evolution of the Halting Target:** Explain why early boolean threshold targets caused premature 1-pass collapse, and derive the smooth exponential halting target:
  $$y_{\text{halt}}^{(t)} = \exp\left(-g \cdot \mathcal{L}_t\right) = \left(p_t(y)\right)^g$$
  showing how strictness $g = 3.0$ calibrates the halting gate to true-class correctness rather than raw logit entropy.
* **Scheduled Trajectory Sampling:** Explain exposure bias between Oracle-routed training trajectories and Router-routed test trajectories, solved by ramping `router_sample_prob` ($0.0 \to 0.5$ after Epoch 5).
* **Conservative Sparse Test-Time Inference:** No labels or lookahead; halt when $\min(p_{\text{halt}}, p_{\max}) \ge \theta$ (after `min_steps`), routing remaining active samples exclusively to $\arg\max(r_t)$.

### 3.4 Addressing Expert Collapse: Conscience EMA vs. Darwinian Evolution
* **Method A — Conscience-Based EMA:** Per-step win-rate EMA handicap $\lambda_{\text{margin}}(\text{EMA}_{t,i} - 1/N)$ added to selection scores; guarantees uniform load balancing but occasionally overrides the true best expert.
* **Method B — Darwinian Culling & Cloning:** Conscience-free WTA selection paired with epoch-end **Marginal Regret** ($\mathcal{L}_{\text{2nd-best}} - \mathcal{L}_{\text{1st-best}}$) fitness tracking. Dead/redundant experts ($<1\%$ regret share) are culled and replaced with mutated clones of the highest error-load parent plus inherited router weights.

---

## 4. Experimental Evaluation & Results on CIFAR-10
*(Reference notebooks: [`parade_of_experts_evo_analysis.ipynb`](file:///home/user/vscodeprojects/parade_of_experts/parade_of_experts_evo_analysis.ipynb) and [`summary_charts.ipynb`](file:///home/user/vscodeprojects/parade_of_experts/summary_charts.ipynb))*

### 4.1 Training Dynamics & Overall Performance
* **Test Accuracy Jump:** Show how architectural and halting refinements lifted CIFAR-10 test accuracy from early collapsed runs to **`90.4%–91.2%`** within 25 epochs.
* **Router-to-Oracle Fidelity:** Highlight that the supervised router achieves **`97.3%–97.8%`** top-1 agreement with the all-expert Oracle lookahead—proving the controller learns *which* specialist reduces classification loss without needing ground-truth labels at test time.

### 4.2 Adaptive Compute & Halting Behavior
* **With `min_steps = 1` ($\theta = 0.90$):** Model averages **`1.14–1.16` passes** (`~88%` exit after 1 expert pass, `~8%` after 2 passes, `~4%` after 3 passes), using more passes (`~1.32`) mid-training when representations are uncertain and fewer as confidence sharpens.
* **With `min_steps = 0` ($\theta = 0.95$, $N=8, T_{\max}=3$):** Model exits immediately on `63.1%` of unambiguous test images right after the encoder ($S_0$), routes `22.5%` through 1 expert pass ($S_1$), `5.7%` through 2 passes ($S_2$), and `8.7%` through all 3 passes ($S_3$), averaging just **`0.60` expert passes per image** while maintaining **`90.9%`** test accuracy!

### 4.3 Expert Specialization & Load Balancing Findings
* Analyze win-share and marginal-regret heatmaps across the 8 experts: show how all 8 experts naturally claimed stable, non-zero niches (`~7%–23%` win shares, zero dead experts) even under conscience-free WTA, and how scheduled sampling at Epoch 6 further equalized expert utilization.

### 4.4 $2 \times 2$ Ablation Study: Number of Experts ($N \in \{1, 8\}$) $\times$ Max Steps ($T_{\max} \in \{1, 3\}$)
* Compare the four configurations from [`summary_charts.ipynb`](file:///home/user/vscodeprojects/parade_of_experts/summary_charts.ipynb):
  * `1 Expert, 1 Step` (`91.16%` peak test acc, `0.28` avg passes)
  * `1 Expert, 3 Steps` (`91.11%` peak test acc, `0.77` avg passes)
  * `8 Experts, 1 Step` (`91.22%` peak test acc, `0.28` avg passes)
  * `8 Experts, 3 Steps` (`90.89%` peak test acc, `0.60` avg passes — uses `22%` fewer passes than 1-expert 3-step by resolving ambiguity faster!)
* **Critical Discussion / Honest Takeaway:** Discuss *why* peak test accuracy across all four variants converged near `~91%`:
  1. The 4-stage `ConvPotatoEncoder` is strong enough on clean $32 \times 32$ CIFAR-10 to linearly separate most classes at $z_0$ (train accuracy hits `100%` by Epoch 2).
  2. Once compressed into a 1D global-pooled vector $z_0 \in \mathbb{R}^{256}$, homogeneous 1D MLP experts cannot recover fine spatial details lost during pooling—limiting how much accuracy extra MLP passes can add on clean CIFAR-10, even though 8 experts reduce the average passes needed compared to 1 expert (`0.60` vs. `0.77`).

---

## 5. Future Directions
1. **Spatial / Tokenized Potatoes ($Z_t \in \mathbb{R}^{C \times H \times W}$ or $\mathbb{R}^{L \times d}$):**
   * Delay global pooling so the potato retains spatial structure (`8x8` feature map or ViT patch tokens), allowing experts to perform genuine spatial attention, de-occlusion, and receptive-field expansion across passes.
2. **Heterogeneous Specialist Architectures:**
   * Replace identical MLP experts with structurally diverse modules (e.g., local depthwise conv expert, global self-attention expert, low-rank denoising bottleneck expert) to induce stronger functional specialization.
3. **Multi-Difficulty / Corrupted Benchmarks (CIFAR-10-C, Multi-Digit Cluttered MNIST, Tiny-ImageNet):**
   * Evaluate PoE on datasets with explicit, wide variation in per-sample complexity (noise, blur, rotation, compound corruptions) where a shallow 0-step encoder fails and multi-pass specialist trajectories are essential.
4. **Lookahead-Aware Exponential Halting:**
   * Incorporate marginal lookahead gain $\Delta \mathcal{L}_t = \mathcal{L}_t - \mathcal{L}_{t+1, i^*}$ directly into the smooth halting target so the controller halts both when confident *and* when further expert passes yield diminishing returns.
5. **Local / Non-Backpropagation Learning Rules:**
   * Leverage PoE's step-wise Oracle loss evaluations and top-1 spatial isolation to train experts using local layer-wise objectives (e.g., Forward-Forward or Reward-Modulated Hebbian/STDP updates) without global end-to-end backpropagation.

---

## 6. Conclusion
* Synthesize how Parade of Experts successfully unifies recurrent working memory, sparse Mixture-of-Experts routing, and calibrated early halting into a stable, trainable framework—achieving `>97%` routing accuracy and `>90%` CIFAR-10 test accuracy at a fraction of a single expert pass per image, while laying clear groundwork for spatially structured workspaces and local credit assignment.

---

## References
* Baars, B. J. (1988). *A Cognitive Theory of Consciousness*. Cambridge University Press.
* Bengio, Y. (2017). "The Consciousness Prior." *arXiv:1709.08568*.
* Chazan, S. E., Goldberger, J., & Gannot, S. (2017). "Deep Recurrent Mixture of Experts for Speech Enhancement." *IEEE WASPAA*.
* Csordás, R., et al. (2024). "MoEUT: Mixture-of-Experts Universal Transformers." *NeurIPS*.
* Dehghani, M., et al. (2019). "Universal Transformers." *ICLR*.
* DeSieno, D. (1988). "Adding a Conscience to Competitive Learning." *IEEE ICNN*.
* Graves, A. (2016). "Adaptive Computation Time for Recurrent Neural Networks." *arXiv:1603.08983*.
* Hemmer, C. J., et al. (2025). "DynaMix: True Zero-Shot Inference of Dynamical Systems Preserving Long-Term Statistics." *NeurIPS*.
* Qiu, Z., et al. (2026). "Mixture of Reused Experts (MoRE): Parameter-Efficient Cross-Layer Expert Sharing." *arXiv preprint*.
* Saunshi, N., et al. (2025). "On the Expressive Power of Looped Transformers and Depth-Recurrent Networks." *ICLR*.
