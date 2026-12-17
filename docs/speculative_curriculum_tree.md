# Speculative Tree Training Corpus (Platonic Proxy Curriculum Tree Search)

> **Origin**: Research idea formulated during the Braid Toroid-500M Spiral Trivium→Quadrivium pretraining campaign (`2026-12-15`).

## Core Thesis
If **data introduction order, revisiting cadence, and recurrence depth** shift final model quality by `4–7%` PPL (as proven by our balanced `6 × 2` zero-confound `31.48M` matrix), and if the **Platonic Representation Hypothesis** implies that models across parameter scales converge toward the *same* underlying conceptual manifold, then **the optimal coarse-to-fine training trajectory discovered on small proxy models should transfer across scale** (`30M → 500M → 7B+`).

Because large flagship runs are too expensive to re-run, we should **never guess** corpus order or blindly fold in new datasets — we should **speculatively search the curriculum tree** on cheap parallel proxy models first, then execute the winning map once at flagship scale.

---

## How This Goes Beyond Existing Work (`DoReMi` / `RegMix`)
- **DoReMi (Xie et al., 2023)** & **RegMix (Liu et al., 2024)** use small proxy models to tune **static domain mixture weights** $w = (w_1, \dots, w_K)$ — flat proportions held constant across training.
- **Speculative Curriculum Tree Search** searches over **dynamic trajectories** $(w(t), N(t))$:
  1. **When** to introduce a new domain or dataset $D_{\text{new}}$,
  2. **When and how often** to revisit foundational domains (spiral consolidation),
  3. **When** to increase toroidal recurrence depth $N(t)$ (DepthCurr),
  4. **Whether** a newly scraped/synthesized corpus addition actually improves the Pareto frontier at a given developmental stage.

---

## Algorithm: Beam Search Over Representation Trajectories

1. **Shared Root & Forking**: Start from a proxy checkpoint $\theta_t$ (e.g., `31M` Toroid v2, where a full 500M-token stage takes ~10–25 min on a single consumer GPU). Fork $K$ parallel child workers across available GPUs/machines from the exact same $\theta_t$.
2. **Candidate Moves at Node $\theta_t$**:
   - Branch $b \in \{1..K\}$ tests a distinct next-stage move: introducing domain $X$, revisiting foundational domain $Y$, inserting candidate corpus $D_{\text{new}}$, shifting canon upsampling, or stepping `max_passes` $N \to N+1$.
3. **Geometry-Aware Branch Scoring (Avoiding the Greedy Crystallization Trap!)**:
   - *Key lesson from Braid Goal 4*: Scoring branches purely by short-horizon validation loss can fail, because hard/dense data injected too early can show decent immediate loss while **prematurely crystallizing** the hidden manifold (`high early Self-CKA`, lower final ceiling).
   - Therefore, score each branch $\theta_{t+\Delta t}^{(b)}$ using a composite of:
     - **Multi-bucket held-out BPB** (`easy`, `general`, `math`, `reasoning`) + **anti-forgetting check** on earlier stages,
     - **Representation Plasticity (`Self-CKA` across checkpoints & `RankMe` effective rank)** — penalizing premature geometric collapse in early/mid stages,
     - **Platonic Alignment & Concept Stability** (`S_concept` and CKA alignment toward an external high-token anchor model like `LFM3-1.7B` or a previous flagship Toroid).
4. **Prune & Advance (Beam Width $M$)**: Keep the top-$M$ branches, discard dominated branches, and expand the frontier until stage $T$.
5. **Corpus Admission Gate (Per-Dataset A/B Speculation)**:
   - Whenever a new dataset $D_{\text{new}}$ is created or collected, fork parallel proxy tests injecting $D_{\text{new}}$ at `{early, mid, late, tail}` vs control, and admit $D_{\text{new}}$ *only* at the stage(s) where it strictly improves the final Pareto frontier.
6. **Zero-Rework Flagship Transfer**:
   - Export the winning proxy trajectory $(w^*(t), N^*(t))$ as a standard Braid `curriculum.json` schedule and run the expensive `500M–70B` flagship model once along the pre-verified map.

---

## Compute Economics & Empirical Prior
- **Already partially validated**: Our `31.48M` 12-run matrix (`~5.5 hrs` total on local GPUs) discovered `Spiral (ABABCBCDCDEDEFG) + DepthCurr + Balanced Consolidation Tail`, which is currently transferring cleanly across a **`16.5×` parameter jump** to `toroid-500m-spiral` (`520.21M`, `5.24B` tokens).
- **Scale leverage**: Exploring a 64-branch `31M` speculative tree across 8 rented consumer GPUs costs **~$15–30**, whereas saving even `5–10%` effective tokens/FLOPs on a `7B–70B` flagship run saves **thousands to tens of thousands of dollars**.

---

## Future Engineering Hooks in Braid
- `braid_cli --fork-from <ckpt> --curriculum-file <branch_k.json> --stop-step <t+dt>` (already ~95% supported via `--resume` + `--stop-step` + `--probe-platonic`!).
- Lightweight Python orchestrator (`scripts/speculative_tree_search.py`) that dispatches branches across local/cloud GPU workers, collects `[SUITE]` + `--probe-platonic` JSON scores, prunes to beam width $M$, and emits the winning `best_curriculum.json`.

---

## Synergy: Mechanistic Intervention During Training (DoubleAI, Nov 2026)

Source: [*Can LLMs redesign themselves as they train?*](https://www.doubleai.com/research/can-llms-redesign-themselves-as-they-train)

Four direct intersections with Braid Toroid + Speculative Curriculum Tree Search:

1. **"Evolution is Mandatory" validates Developmental Timing across BOTH Data & Architecture**:
   - DoubleAI found that inserting a 3-gram exact-match lookup layer *halfway* through training jumped long-range recall from **`55% → 72%` (+17 pts)** compared to having the identical layer present from step 0 (which induced shortcut learning and starved core circuit formation).
   - This mirrors our own Braid findings: both **Epistemic Data Order (`Trivium→Quadrivium` / `Spiral`)** and **Toroidal Depth Curriculum (`2→3→4→6`)** win by forcing core circuits to form before higher-capacity / shortcut mechanisms unlock.
   - **Actionable rule for Braid v3 (Host-DRAM Engram)**: When adding a Yunagi/DeepSeek-style $n$-gram Engram table to Braid, **insert it mid-training behind a zero-initialized gate `g`** after the Toroid core has built its compositional circuits — NOT at step 0!
2. **Centered Phantom Gradients ($\partial L / \partial h_\ell - \mathbb{E}[\partial L/\partial h_\ell \mid y]$) as the Tree's Trigger Signal**:
   - Rather than branching blindly on fixed step schedules, tracking persistent target-centered phantom gradients at each **Toroid pass $p$** (`ws.dHF32` already computes $\partial L/\partial h$!) directly identifies *which* pass and *which* token clusters have unmet demand:
     - Persistent demand on a specific domain → trigger a **Speculative Curriculum branch** (new data / spiral revisit / `maxN` depth step).
     - Persistent demand that data reweighting cannot clear → trigger a **zero-gated architectural / code-layer / Muse intervention** at that exact pass/layer.
3. **Zero-Gated Continuous Insertion (`h + g * module(h)`, `g = 0`)**:
   - Matches our Phase-2 Nine Muses LoRA zero-init (`B=0`) and `torus.nat.phase_proj = 0`; makes mid-run topology mutations completely lossless.
4. **Twin & Sham Controls**:
   - Every speculative branch or mid-run architectural insertion should race against both a **Twin** (same checkpoint & batches, intervention OFF) and a **Sham** (same parameter budget, scrambled computation) to separate genuine circuit gains from parameter-count luck.

---

## Concrete Substrate: Marble `os-taxonomy` Prerequisite DAG

Source: [`withmarbleapp/os-taxonomy`](https://github.com/withmarbleapp/os-taxonomy) (`1,861` atomic micro-topics · `4,003` `hard`/`soft` prerequisite edges · `9` subjects · `30.5 MB` `teaching-research.json` · explicit `ageRange`, `centrality`, `evidence`, and `assessmentPrompt` per node).

### How It Upgrades Braid's 7-Art Spiral Into a True Developmental Graph
1. **7 Buckets → 1,861-Node Prerequisite Wavefront**:
   - Topological depth over `dependencies.json` replaces hand-crafted coarse buckets with exact prerequisite layers (`depth 0 → depth L`), using node `centrality` to weight high-leverage load-bearing concepts (generalizing our `canon_upsample`).
2. **Mastery-Gated Frontier + Targeted DAG Spiraling ("Zone of Proximal Development")**:
   - Instead of fixed clock schedules (`p = step / total_steps`) or blind `ABABCBCD...` revisits, maintain an active frontier of nodes whose `hard` prerequisites are mastered.
   - Probe active nodes via held-out micro-topic shards, `assessmentPrompt` probes, and centered **Phantom Gradients**:
     - **Mastered** → unlock downstream children in `dependencies.json`.
     - **Stalled** → trace backward along `hard` incoming edges and automatically trigger a **targeted Spiral revisit** of the exact weak prerequisite(s)!
3. **Corpus Alignment & High-Signal Lesson Synthesis**:
   - Embed the `1,861` node descriptions once to route existing web/math/textbook corpora (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`) directly onto DAG nodes, and optionally synthesize worked-example / misconception-targeted micro-lessons from `teaching-research.json`.
4. **Direct Geometric Test of the Platonic Representation Hypothesis**:
   - Measures whether child representations $h(X)$ lie in the compositional refinement neighborhood of their prerequisite parents $\{h(Y) : Y \to X\}$ — and whether DAG-ordered training aligns latent-space geodesics with human prerequisite distance far more cleanly than Flat or Reverse-DAG order.
5. **Scope Note**:
   - `os-taxonomy` v1 covers primary/elementary foundations (roughly ages 4–12 / Grades K–6/7) — ideal for the **coarse foundation ("Elementary School") phase** of pretraining, with secondary/university STEM & liberal arts grafted onto its leaf nodes as Phase 2.
   - **Built & Verified**: Unified K→22 Physics & Computer Science DAG (`1,914` micro-topics · `4,068` prerequisite edges · `39` topological wavefronts `d=0..38` · `0` cycles) at `data/taxonomy/braid_k22_physics_cs_dag.json` via `scripts/build_braid_curriculum_dag.py`.

---

## Falsifiable Geometry Experiment: "Progressive Greebling" in 3-Space

> **Hypothesis to Vindicate or Destroy**: Structured coarse-to-fine training constructs a **coarse semantic shape first** and then **progressively greebles it** in localized, prerequisite-respecting ways — whereas flat/anti-curriculum training either locks noisy fine structure prematurely or warps the macro skeleton late.

### Experimental Protocol
1. **Fixed Concept Bank ($C \approx 250\text{–}400$ concepts)**:
   - Sample representative prompts across all 7 Liberal Arts and all 5 tiers (`elementary → college_upper`) of `braid_k22_physics_cs_dag.json`, extracting mean final-layer (and per-pass `N=1,2,4,8`) hidden vectors $H(t) \in \mathbb{R}^{C \times D}$.
2. **Paired 20-Snapshot Trajectory Capture (`Spiral` vs `Flat` vs `Reverse`)**:
   - Run matched `31.48M` arms saving lightweight weight-only checkpoints every `5%` (`20` frames from step 0 → 100%) on identical seeds and integrated marginals, plus run **test-time `N=1→2→3→4→6→8` pass trajectories** on finished flagship `toroid-500m-spiral`.
3. **Orthogonal Procrustes Alignment & 3D Interactive Sculpture Viewer**:
   - Align every snapshot $H(t)$ onto the final converged cloud $H(T)$ via orthogonal Procrustes ($R_t = \arg\min_{R^\top R = I} \|H(t)R - H(T)\|_F$) to eliminate arbitrary rotation drift.
   - Project into the final checkpoint's top-3 PCA basis (plus optional aligned UMAP) and render an interactive 3D HTML scrubber with trajectory ribbons, domain convex hulls, and curriculum-knot markers.
4. **Hard Quantitative Falsification Criteria (Spectral Band Lock-In & Impulse Maps)**:
   - Compute SVD of final cloud $H(T) = U \Sigma V^\top$ and split into three spectral bands:
     - **Coarse shape (`PC 1–4`)**: macro domain skeleton,
     - **Mid structure (`PC 5–16`)**: intra-domain organization,
     - **Fine "greebles" (`PC 17–64`)**: specialist distinctions & compositional bindings.
   - Measure aligned subspace $R^2(t)$ (and Procrustes residual) per band over training time $t$, plus **Topic-Introduction Impulse Maps** ($\|\Delta H_c\|$ across curriculum transitions such as Stage D Arithmetic or `maxN` depth unlocks) correlated against shortest path distance on `braid_k22_physics_cs_dag.json`.
   - **Vindicated** iff: `PC 1–4` stabilizes significantly earlier than `PC 17–64` under `Spiral` without late macro warping, and topic introductions produce localized impulse refinements correlated with DAG proximity.
   - **Destroyed** iff: all spectral bands converge at identical rates or late topics globally scramble the early `PC 1–4` macro shape.




---

## Follow-Up Efficacy Test: Functional *Plato's Key* Cross-Model Factual Swap (`Braid → LFM3-1.7B`)

> **Deferred until after the External Platonic Middle-Space Geometry & Visualization study is complete (noted `2026-12-17`).**
> Source: Hazy Research, [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Nov 25, 2026).

- **Protocol:** Fit the closed-form *Plato's Key* transition map ($\hat{z}_B = \mu_B + s R (z_A - \mu_A)$) between **Braid Toroid-520M's mid-layer Toroid Core** (pre-Coda) and **frozen `LiquidAI/LFM3-1.7B`'s mid-layer residual stream** on a calibration set of factual subject-relation prompts.
- **Live Functional Swap Across Checkpoints (`Step 0 → 80,000`):** Extract Braid's mid-layer key at the subject token of prompt A (e.g., *"The capital of France is"*), map through $\Phi_t$, and directly inject it into frozen `LFM3-1.7B`'s middle layer while `LFM3-1.7B` processes prompt B (*"The capital of Germany is"*).
- **Goal:** Measure the exact training step at which our from-scratch 520M Toroid becomes **functionally interchangeable ("Neuralese"-readable)** by an independently trained 1.7B Liquid hybrid without a single gradient step — and compare swap emergence speed between `Spiral+DepthCurr` vs `Flat` vs `Reverse`!

---

## Platonic Residual Cartography (Geometric Active Pretraining via *Plato's Key* Deficit Fields)

> **Breakthrough formulated `2026-12-17`** after unwrapping the 360° equirectangular *Plato's Key* topographic map (`Braid Toroid-520M Mid-Layer Core` → Frozen 3-Family Alien Consensus `LFM3-1.7B + RoBERTa-Base + BGE-Small`).

### Core Mechanism
Every ~1,000 steps during pretraining, run a ~2-second closed-form *Plato's Key* alignment ($\Phi_t: z_{\text{student}}(t) \mapsto \mu_{\text{Plato}} + s_t R_t(z_{\text{student}}(t) - \mu_t)$) from the training model's **mid-layer residual core** (pre-Coda/pre-unembedding) into an independent external **Platonic Reference Space** ($Z_{\text{Plato}}$ — e.g., a multi-model consensus or frontier teacher) over the `1,914`-node K→22 Prerequisite DAG (`braid_k22_physics_cs_dag.json`).

Compute the zero-centered **Geometric Residual Field** $\Delta_{ij}(t) = \cos_{\text{student}}^{\text{centered}}(i, j) - \cos_{\text{Plato}}^{\text{centered}}(i, j)$ and per-concept **PRH Mutual $k$-NN** overlap, partitioning the entire knowledge graph into three actionable regimes:

1. **Emerald Zones (`|Δ| ≈ 0`, high Mutual $k$-NN):** Concept neighborhoods already crystallized onto the Platonic manifold → **throttle down sampling weight** to stop burning FLOPs on redundant data.
2. **Indigo Valleys (`z_Plato >> z_student` on prerequisite DAG edge $p \to c$):** Missing conceptual bridges where endpoints exist but the derivation linking them is absent → **retrieve or synthesize targeted bridging documents** connecting $p \to c$ (or trigger a targeted Spiral revisit of $p$ if $p$ itself is still Indigo).
3. **Coral Overshoots (`z_student >> z_Plato` on unrelated pairs):** Spurious conflations / shortcut smears → **inject contrastive disambiguation documents** carving the conflated concepts apart.

### Why This Advances Beyond Loss/Perplexity Data Selection (`DoReMi` / `RegMix` / `Rho-1`) & Distillation
- **Geometrically aware (unlike perplexity):** Perplexity conflates irreducible surface entropy (names, phrasing) with missing conceptual structure and misses spurious low-loss shortcuts.
- **Zero shared tokenizer, zero shared architecture, zero logit distillation:** Operates purely on mid-layer relational geometry across completely different model families (including multimodal Vision-Language anchors).
- **Clean frontier handoff:** Use the alien blueprint to sprint through established human knowledge (K→22) at maximum sample efficiency, then disable the teacher wireframe at the research frontier where verifiers / self-consistency / DoubleAI centered phantom gradients allow surpassing the anchor.

### Planned Decisive Causal Proof ("Indigo-Filling vs High-PPL vs Random" Zero-Leakage A/B)
Starting from an identical mid-training checkpoint, run three token-matched consolidation arms selecting **100% natural unseen documents** (zero teacher text distillation!):
- **Arm A (Random):** Uniform random documents from the candidate pool.
- **Arm B (High-PPL / Loss-Guided):** Top documents ranked by highest current student cross-entropy loss (`Rho-1`-style baseline).
- **Arm C (Platonic Residual Cartography):** Top documents matching the model's live **Indigo Valleys + Coral Disambiguation** deficit map (while downweighting Emerald zones).
- **Verify on disjoint held-out targets:** (1) Indigo Valley geometric closure (`RMSE` drop & `Mutual k-NN` jump into `Z_Plato`), (2) Disjoint `assessmentPrompt` unseen NLL on Indigo topics, and (3) Zero-leakage 4-bucket held-out validation suite (`easy`, `general`, `math`, `reasoning`).
