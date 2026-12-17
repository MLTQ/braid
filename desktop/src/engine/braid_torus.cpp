#include "braid_engine.h"
#include "pdf_reader.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_map>
#include <vector>

namespace braid {

namespace {

struct TParam {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype = "BF16"; // "BF16" or "F32"
    int numel = 0;
    float *masterF32 = nullptr;
    uint16_t *paramBF16 = nullptr; // null if F32-only
    float *gradF32 = nullptr;
    float *mState = nullptr;
    float *vState = nullptr;
    bool isGate = false;
    bool weightDecay = true;
};

static void allocTParam(TParam &tp, const std::string &name,
                        const std::vector<int64_t> &shape,
                        const std::vector<float> &initF32,
                        const std::string &dtype, bool isGate, bool wd, void *stream) {
    tp.name = name;
    tp.shape = shape;
    tp.dtype = dtype;
    tp.numel = int(initF32.size());
    tp.isGate = isGate;
    tp.weightDecay = wd;
    tp.masterF32 = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    tp.gradF32 = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    tp.mState = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    tp.vState = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    gpuMemcpyH2D(tp.masterF32, initF32.data(), size_t(tp.numel) * sizeof(float), stream);
    if (dtype == "BF16") {
        tp.paramBF16 = static_cast<uint16_t *>(gpuAlloc(size_t(tp.numel) * sizeof(uint16_t)));
        kF32ToBF16(stream, tp.masterF32, tp.paramBF16, tp.numel);
    }
    gpuMemsetZero(tp.gradF32, size_t(tp.numel) * sizeof(float), stream);
    gpuMemsetZero(tp.mState, size_t(tp.numel) * sizeof(float), stream);
    gpuMemsetZero(tp.vState, size_t(tp.numel) * sizeof(float), stream);
}

static void freeTParam(TParam &tp) {
    gpuFree(tp.masterF32); tp.masterF32 = nullptr;
    gpuFree(tp.paramBF16); tp.paramBF16 = nullptr;
    gpuFree(tp.gradF32); tp.gradF32 = nullptr;
    gpuFree(tp.mState); tp.mState = nullptr;
    gpuFree(tp.vState); tp.vState = nullptr;
}

static void computePhaseBasis(float tPhase, int phaseDim, std::vector<float> &phi) {
    phi.assign(phaseDim, 0.0f);
    const float kPi = 3.14159265358979323846f;
    for (int m = 0; m < phaseDim / 2; ++m) {
        float ang = kPi * float(m + 1) * tPhase;
        phi[2 * m]     = std::sin(ang);
        phi[2 * m + 1] = std::cos(ang);
    }
}

// Richer multi-domain built-in training corpus (strictly disjoint from OOD eval passages!)
static std::vector<std::string> builtinTrainDocs() {
    return {
        "In analytical mechanics, the principle of stationary action states that the trajectory of a physical system "
        "between two configurations makes the action integral S = integral(L dt) stationary. From this single variational "
        "statement, the Euler-Lagrange equations emerge automatically in any generalized coordinate system, revealing "
        "how continuous symmetries produce conserved currents by Noether's theorem: time translation yields energy "
        "conservation, spatial translation yields linear momentum, and rotational invariance yields angular momentum. "
        "Passing to the Hamiltonian formulation via a Legendre transformation replaces generalized velocities with "
        "conjugate momenta, turning second-order equations into coupled first-order flows on symplectic phase space "
        "whose volume is preserved by Liouville's theorem.",

        "In quantitative finance, no-arbitrage pricing relates derivative values to risk-neutral expectations. Under "
        "geometric Brownian motion, Ito's lemma adds a second-order convexity drift term proportional to half the variance "
        "times the second derivative of the payoff. Hedging a short option requires dynamically rebalancing delta while "
        "monitoring gamma exposure near expiry and vega sensitivity across shifts in implied volatility surfaces. "
        "Put-call parity binds European call and put values to the discounted forward price independently of the "
        "underlying volatility model, creating immediate arbitrage bounds whenever synthetic forwards diverge from spot.",

        "In systems programming and GPU kernel design, arithmetic intensity governs whether a workload is compute-bound "
        "or memory-bandwidth-bound. Autoregressive transformer decoding reads every weight matrix once per generated token, "
        "making single-batch decode strictly bandwidth-limited. Fusing elementwise RMSNorm, rotary position embeddings, "
        "and online Flash softmax eliminates intermediate DRAM round-trips and keeps activations resident in registers and L2. "
        "During backpropagation, activation checkpointing trades redundant forward compute for constant memory footprint, "
        "allowing deep recurrent networks to backpropagate exact gradients across many steps within fixed VRAM limits.",

        "When designing distributed consensus protocols, safety guarantees that no two honest nodes ever commit conflicting "
        "values, while liveness guarantees that a valid proposal eventually commits once network partitions heal. "
        "Quorum intersections ensure every pair of majority sets overlaps in at least one honest replica, preserving "
        "ordered state transitions across leader rotations and asynchronous message delays. Log compaction via periodic "
        "snapshots prevents unbounded state growth while allowing lagging followers to catch up without replaying history.",

        "In molecular biology, allosteric enzymes shift between tense and relaxed conformations when an effector binds "
        "at a regulatory site distant from the active cleft. This cooperative coupling creates sigmoidal response curves "
        "that allow metabolic pathways to maintain tight homeostasis despite sharp fluctuations in substrate supply. "
        "Feedback inhibition by the terminal product of a biosynthetic pathway conserves cellular ATP and prevents "
        "toxic accumulation of intermediate metabolites during rapid environmental shifts.",

        "In numerical analysis, explicit Euler integration approximates an ordinary differential equation by taking "
        "straight-line steps along the local vector field. When the underlying Jacobian has large negative eigenvalues, "
        "explicit steps overshoot and oscillate unless the step size stays below the stability threshold. Replacing pure "
        "additive updates with a contractive leaky integrator pulls the state toward a moving equilibrium, keeping "
        "trajectory norms bounded even when integrated over arbitrarily many test-time refinement steps.",

        "In statistical inference, minimizing cross-entropy loss over a sequence is equivalent to minimizing the "
        "Kullback-Leibler divergence from the empirical next-token distribution to the model distribution. Lower perplexity "
        "on held-out validation text indicates sharper calibrated probabilities, provided the model avoids repetitive loops "
        "and preserves high effective representation rank across hidden layers. Label smoothing and weight decay regularize "
        "overconfident logits when adapting a frozen foundation model with low-rank residual adapters.",

        "In classical optics, Fermat's principle states that light travels between two points along a path whose optical "
        "length is stationary with respect to small variations. Snell's law of refraction follows immediately from matching "
        "tangential wave-vector components across a dielectric interface, while total internal reflection occurs above "
        "the critical angle whenever light approaches a lower-index medium and couples into evanescent boundary waves.",

        "In relational database engines, write-ahead logging guarantees durability by flushing sequential redo records "
        "to non-volatile storage before dirty B-tree pages are written back to heap files. Multi-version concurrency "
        "control lets analytical readers scan consistent historical snapshots without blocking concurrent writers, "
        "while background vacuum workers reclaim dead tuple versions once no active transaction can observe them.",

        "In control theory, a proportional-integral-derivative controller combines instantaneous error feedback, "
        "accumulated steady-state offset correction, and derivative damping to stabilize a physical plant. Too much "
        "integral gain induces windup and sluggish overshoot after actuator saturation, whereas excessive derivative "
        "gain amplifies high-frequency sensor noise unless paired with a low-pass filter on the measured output.",

        "In geology and plate tectonics, oceanic lithosphere cools and thickens as it moves away from mid-ocean ridges "
        "until its density exceeds that of the underlying asthenosphere, driving slab pull at subduction trenches. "
        "Dehydration reactions inside the descending slab release water into the overlying mantle wedge, lowering the "
        "solidus temperature and generating calc-alkaline magmas that feed volcanic island arcs.",

        "In information theory, Shannon's source coding theorem establishes that the average code length per symbol "
        "cannot drop below the entropy of the memoryless source. Arithmetic coding approaches this bound arbitrarily "
        "closely by mapping entire message sequences into nested subintervals of the unit interval according to "
        "adaptive cumulative probability estimates updated after each observed symbol."
    };
}

// Strictly disjoint built-in validation docs (used only if user provides no external corpus)
static std::vector<std::string> builtinValDocs() {
    return {
        "In electrodynamics, Maxwell's displacement current term restores local charge conservation inside Ampere's law "
        "and predicts transverse electromagnetic waves propagating in vacuum at a speed determined solely by the electric "
        "permittivity and magnetic permeability of free space. Guided modes inside a rectangular metallic waveguide exhibit "
        "cutoff frequencies below which fields decay exponentially rather than transporting net energy down the axis.",

        "In compiler optimization, static single assignment form ensures every virtual register is defined at exactly one "
        "program point, inserting phi nodes wherever control-flow paths merge. This representation simplifies constant "
        "propagation, dead code elimination, and global value numbering because data-flow edges are explicit in the IR "
        "rather than requiring iterative bit-vector reaching-definition analysis across basic blocks.",

        "In marine ecology, upwelling currents along eastern ocean boundaries lift cold, nutrient-rich deep water into "
        "the sunlit euphotic zone when trade winds push surface layers offshore via Ekman transport. Dense phytoplankton "
        "blooms convert dissolved nitrate and phosphate into organic carbon, supporting productive coastal fisheries "
        "until El Nino anomalies deepen the thermocline and suppress vertical nutrient mixing."
    };
}

// Procedural multi-hop cross-strand memory episode generator!
// Gives Strand A fact 1 (tick 0), Strand B fact 2 linking fact 1 -> answer (tick 0),
// and Reader Strand R the query + target answer (tick 1) so multi-lap StrandLink deliberation
// gets direct exact gradients across all vertical passes!
struct MultiSelfEpisode {
    std::vector<int32_t> ids;     // [K * S]
    std::vector<int32_t> ticks;   // [K * S]
    std::vector<int32_t> valid;   // [K * S]
    std::vector<int32_t> targets; // [S] (-100 masked except answer tokens!)
    int readerStrand = 0;
};

static MultiSelfEpisode sampleMultiSelfEpisode(const BpeTokenizer &tok, int K, int S, std::mt19937 &rng) {
    static const char *kPeople[] = {
        "Elena", "Marcus", "Sora", "Devon", "Nadia", "Kieran", "Tessa", "Rowan", "Mina", "Julian", "Priya", "Owen"
    };
    static const char *kObjects[] = {
        "compass", "lantern", "ledger", "chronometer", "astrolabe", "cipher", "barometer", "sextant", "prism", "medallion"
    };
    static const char *kPlaces[] = {
        "harbor", "observatory", "conservatory", "lighthouse", "foundry", "library", "courtyard", "vault", "chapel", "tower"
    };
    static const char *kCodes[] = {
        "amber", "cobalt", "crimson", "emerald", "ivory", "obsidian", "saffron", "silver", "vermilion", "indigo"
    };
    static const char *kCities[] = {
        "Vienna", "Lisbon", "Kyoto", "Bergen", "Prague", "Zurich", "Genoa", "Antwerp", "Oslo", "Toledo"
    };

    auto pick = [&](int n, int avoid = -1) {
        int idx = int(rng() % n);
        if (idx == avoid) idx = (idx + 1) % n;
        return idx;
    };

    int p1 = pick(12), p2 = pick(12, p1);
    int o1 = pick(10), o2 = pick(10, o1);
    int pl1 = pick(10), pl2 = pick(10, pl1);
    int c1 = pick(10), c2 = pick(10, c1);
    int ct1 = pick(10), ct2 = pick(10, ct1);

    int reader = int(rng() % K);
    int srcA = (reader + 1 + int(rng() % std::max(1, K - 1))) % K;
    int srcB = (srcA + 1) % K;
    if (srcB == reader) srcB = (srcB + 1) % K;

    int pattern = int(rng() % 3);
    std::string factA, factB, distractor, qPrompt, qAns;
    if (pattern == 0) {
        // 2-hop relay: person -> object (Strand A), object -> code (Strand B), reader asks person -> code!
        factA = std::string("Archive note: ") + kPeople[p1] + " carries the " + kObjects[o1] + ". " +
                kPeople[p2] + " carries the " + kObjects[o2] + ".";
        factB = std::string("Cipher table: the ") + kObjects[o1] + " unlocks the " + kCodes[c1] + " gate. The " +
                kObjects[o2] + " unlocks the " + kCodes[c2] + " gate.";
        distractor = std::string("Weather log: fog settled over the ") + kPlaces[pl2] + " near " + kCities[ct2] + ".";
        qPrompt = std::string("Using all partner notes, which gate does ") + kPeople[p1] + "'s item unlock? The";
        qAns = std::string(" ") + kCodes[c1] + " gate.";
    } else if (pattern == 1) {
        // 2-hop relay: place -> city (Strand A), person -> place (Strand B), reader asks person -> city!
        factA = std::string("Registry: the ") + kPlaces[pl1] + " is located in " + kCities[ct1] + ". The " +
                kPlaces[pl2] + " is located in " + kCities[ct2] + ".";
        factB = std::string("Dispatch: ") + kPeople[p1] + " works at the " + kPlaces[pl1] + ". " +
                kPeople[p2] + " works at the " + kPlaces[pl2] + ".";
        distractor = std::string("Inventory: spare ") + kObjects[o2] + " tagged " + kCodes[c2] + ".";
        qPrompt = std::string("Combining partner records, which city does ") + kPeople[p1] + " work in? " + kPeople[p1] + " works in";
        qAns = std::string(" ") + kCities[ct1] + ".";
    } else {
        // Direct cross-strand lookup with distractor
        factA = std::string("Private memo: the backup key for the ") + kPlaces[pl1] + " is hidden inside the " + kObjects[o1] + ".";
        factB = std::string("Security update: the old ") + kPlaces[pl2] + " uses the " + kCodes[c2] + " seal.";
        distractor = std::string("Travel roster: ") + kPeople[p2] + " departed for " + kCities[ct2] + " at dawn.";
        qPrompt = std::string("Where is the backup key for the ") + kPlaces[pl1] + " hidden? Inside the";
        qAns = std::string(" ") + kObjects[o1] + ".";
    }

    MultiSelfEpisode ep;
    ep.readerStrand = reader;
    ep.ids.assign(size_t(K) * S, tok.eosId());
    ep.ticks.assign(size_t(K) * S, 0);
    ep.valid.assign(size_t(K) * S, 0);
    ep.targets.assign(S, -100);

    for (int k = 0; k < K; ++k) {
        if (k == reader) continue;
        std::string txt = (k == srcA) ? factA : ((k == srcB) ? factB : distractor);
        auto ids = tok.encode(txt);
        int n = std::min(int(ids.size()), S);
        for (int s = 0; s < n; ++s) {
            ep.ids[size_t(k) * S + s] = ids[s];
            ep.ticks[size_t(k) * S + s] = 0;
            ep.valid[size_t(k) * S + s] = 1;
        }
    }

    auto pIds = tok.encode(qPrompt);
    auto aIds = tok.encode(qAns);
    std::vector<int32_t> full = pIds;
    full.insert(full.end(), aIds.begin(), aIds.end());
    int totalLen = std::min(int(full.size()), S + 1);
    int inpLen = std::min(totalLen - 1, S);
    for (int s = 0; s < inpLen; ++s) {
        ep.ids[size_t(reader) * S + s] = full[s];
        ep.ticks[size_t(reader) * S + s] = 1; // tick 1 sees ALL tick-0 partner tokens!
        ep.valid[size_t(reader) * S + s] = 1;
    }
    int ansStart = std::max(0, int(pIds.size()) - 1);
    for (int s = ansStart; s < inpLen; ++s) {
        ep.targets[s] = full[s + 1];
    }
    return ep;
}

} // namespace

// ── Held-Out Perplexity Evaluator (exact CE loss over validation chunks) ──────

double BraidEngine::evalPerplexity(const std::vector<std::vector<int32_t>> &valChunks,
                                   int overridePasses, const std::string &overrideMode) {
    if (!m_loaded || valChunks.empty()) return 0.0;

    ControlState savedCtrl = controlState();
    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_ctrl.loopPasses = overridePasses;
        m_ctrl.loopMode = overrideMode;
    }

    const int K = std::max(1, m_cfg.strandK);
    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;
    const bool useStrands = (m_cfg.strandK > 0);

    double totalNll = 0.0;
    int64_t totalToks = 0;

    for (const auto &ck : valChunks) {
        if (ck.size() < 4) continue;
        int S = int(ck.size()) - 1;
        std::vector<int32_t> xIds;
        int B_in = useStrands ? K : 1;
        xIds.reserve(size_t(B_in) * S);
        for (int b = 0; b < B_in; ++b) xIds.insert(xIds.end(), ck.begin(), ck.begin() + S);

        ForwardOptions fo;
        fo.useStrands = useStrands;
        fo.mergeMid = useStrands;
        fo.useKvCache = false;
        ForwardOutput out;
        if (!forward(xIds, B_in, S, {}, {}, fo, out)) continue;

        // Compute logits for ALL S positions of the merged hidden output [S, D] -> [S, V]
        std::vector<uint16_t> hBf(size_t(S) * D);
        for (size_t i = 0; i < hBf.size(); ++i) hBf[i] = floatToBf16(out.hiddenLast[i]);
        uint16_t *dH = static_cast<uint16_t *>(gpuAlloc(hBf.size() * sizeof(uint16_t)));
        float *dLg = static_cast<float *>(gpuAlloc(size_t(S) * V * sizeof(float)));
        gpuMemcpyH2D(dH, hBf.data(), hBf.size() * sizeof(uint16_t), m_gpu.stream);
        gpuLinearBF16ToF32(m_gpu, dH, m_embedW, dLg, S, V, D);

        std::vector<float> lgHost(size_t(S) * V);
        gpuMemcpyD2H(lgHost.data(), dLg, lgHost.size() * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        gpuFree(dH);
        gpuFree(dLg);

        for (int t = 0; t < S; ++t) {
            int tgt = ck[t + 1];
            if (tgt < 0 || tgt >= V) continue;
            const float *row = lgHost.data() + size_t(t) * V;
            float mx = *std::max_element(row, row + V);
            double sumE = 0.0;
            for (int v = 0; v < V; ++v) sumE += std::exp(double(row[v] - mx));
            double nll = -(double(row[tgt] - mx) - std::log(sumE));
            totalNll += nll;
            totalToks++;
        }
    }

    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_ctrl = savedCtrl;
    }
    return (totalToks > 0) ? std::exp(totalNll / double(totalToks)) : 0.0;
}

// ── Exact Checkpointed Multi-Lap BPTT Engine (Shared by Trainer & GradCheck!) ─

struct TorusV2Workspace {
    int K = 0, S = 0, D = 0, FFN = 0, Hq = 0, Hkv = 0, Dh = 0, V = 0;
    int loopStart = 18, loopEnd = 30, numLayers = 40;
    int tRank = 16, linkRank = 16, outRank = 32, phaseDim = 16, mlpMergeDim = 256;
    int maxPasses = 4;

    // Saved boundary snapshots (O(1) per layer/pass — tiny VRAM!)
    std::vector<uint16_t *> lapHPrev;        // [maxPasses] each [KS, D] BF16 (used for p=1..maxPasses-1)
    std::vector<uint16_t *> lapBlock2Prev;   // [maxPasses] each [KS, D] BF16 (Mode B Block 2)
    std::vector<uint16_t *> bandLayerPartIn; // [numLayers] each [KS, D] BF16 (active lap)
    std::unordered_map<int, uint16_t *> bandLinkPartIn; // lyr -> [KS, D] BF16 (active lap)
    std::vector<uint16_t *> topLayerPartIn;  // [numLayers] each [S, D] BF16 (L30..39)
    uint16_t *topCommitted[8] = {};          // [S, D] BF16 (post-merge committed blocks for L30..39)
    uint16_t *preMergeCommitted[8] = {};     // [KS, D] BF16 (entering L30 StrandMerge)
    uint16_t *preMergePartial = nullptr;     // [KS, D] BF16
    uint16_t *preMergeStateSum = nullptr;    // [KS, D] BF16
    uint16_t *preMergeZ = nullptr;           // [S, K*D] BF16
    uint16_t *preMergeMidPre = nullptr;      // [S, mlpMergeDim] BF16
    uint16_t *finalPartial = nullptr;        // [S, D] BF16
    uint16_t *finalHIn = nullptr;            // [S, D] BF16
    uint16_t *lapBlock2Out = nullptr;        // [KS, D] BF16 (Mode B Block 2 output on active lap)
    uint16_t *lapDelta = nullptr;            // [KS, D] BF16 (Band output on active lap)
    uint16_t *lapDeltaNorm = nullptr;        // [KS, D] BF16
    uint16_t *lapOutMid = nullptr;           // [KS, outRank] BF16
    uint16_t *lapTarget = nullptr;           // [KS, D] BF16
    uint16_t *lapReentrySrc = nullptr;       // [KS, D] BF16
    uint16_t *lapReentryOut = nullptr;       // [KS, D] BF16
    uint16_t *modeBMerged = nullptr;         // [S, D] BF16
    uint16_t *modeBMergeState = nullptr;     // [KS, D] BF16
    uint16_t *modeBMergeZ = nullptr;         // [S, K*D] BF16
    uint16_t *modeBMergeMidPre = nullptr;    // [S, mlpMergeDim] BF16
    float    *modeBMergeW = nullptr;         // [S, K] F32

    // Single reusable layer recompute workspace (O(1) VRAM regardless of depth or N!)
    uint16_t *wHAttn = nullptr;         // [KS, D]
    uint16_t *wAttnNormOut = nullptr;   // [KS, D]
    uint16_t *wQPre = nullptr;          // [KS, Hq*Dh]
    uint16_t *wKPre = nullptr;          // [KS, Hkv*Dh]
    uint16_t *wQ = nullptr;             // [KS, Hq*Dh]
    uint16_t *wK = nullptr;             // [KS, Hkv*Dh]
    uint16_t *wV = nullptr;             // [KS, Hkv*Dh]
    uint16_t *wAttnOut = nullptr;       // [KS, Hq*Dh]
    uint16_t *wOTmp = nullptr;          // [KS, tRank]
    uint16_t *wPartAfterAttn = nullptr; // [KS, D]
    uint16_t *wHMlp = nullptr;          // [KS, D]
    uint16_t *wMlpNormOut = nullptr;    // [KS, D]
    uint16_t *wGatePre = nullptr;       // [KS, FFN]
    uint16_t *wUpPre = nullptr;         // [KS, FFN]
    uint16_t *wSiluOut = nullptr;       // [KS, FFN]
    uint16_t *wDownTmp = nullptr;       // [KS, tRank]
    uint16_t *wLinkState = nullptr;     // [KS, D]
    uint16_t *wLinkQNorm = nullptr;     // [KS, D]
    uint16_t *wLinkHk = nullptr;        // [KS, D]
    uint16_t *wLinkKin = nullptr;       // [KS, D]
    uint16_t *wLinkQTmp = nullptr;      // [KS, linkRank]
    uint16_t *wLinkQ = nullptr;         // [KS, Hq*Dh]
    uint16_t *wLinkK = nullptr;         // [KS, Hq*Dh]
    uint16_t *wLinkVPre = nullptr;      // [KS, Hq*Dh]
    uint16_t *wLinkV = nullptr;         // [KS, Hq*Dh]
    uint16_t *wLinkOut = nullptr;       // [KS, Hq*Dh]

    // FP32 gradient accumulators + backward temps
    float *dCommF32[8] = {};            // [KS, D] F32
    float *dPartF32 = nullptr;          // [KS, D] F32
    float *dPrevPartF32 = nullptr;      // [KS, D] F32
    float *dNextPrevPartF32 = nullptr;  // [KS, D] F32
    float *dPrevBlock2F32 = nullptr;    // [KS, D] F32
    float *dNextPrevBlock2F32 = nullptr;// [KS, D] F32
    float *dBandCommF32[8] = {};        // [KS, D] F32
    float *dBandPartF32 = nullptr;      // [KS, D] F32
    float *dStateF32 = nullptr;         // [KS, D] F32
    float *dMergeWF32 = nullptr;        // [S, K] F32
    float *dAlphaF32 = nullptr;         // [K] F32
    float *dPhaseVecF32 = nullptr;      // [D] F32
    float *wLse = nullptr;              // [KS * Hq] F32
    float *wDRow = nullptr;             // [KS * Hq] F32
    float *dTrainLogit = nullptr;       // [S, V] F32
    uint16_t *dDLogits = nullptr;       // [S, V] BF16
    int32_t  *dTargets = nullptr;       // [S] I32
    int32_t  *dValidKS = nullptr;       // [KS] I32
    float *dLossSum = nullptr;          // [1] F32
    int32_t *dValidCnt = nullptr;       // [1] I32
    float *dGradNormSq = nullptr;       // [1] F32
    uint16_t *dTmp1 = nullptr;          // [KS, max(D, FFN, Hq*Dh)] BF16
    uint16_t *dTmp2 = nullptr;          // [KS, max(D, FFN, Hq*Dh)] BF16
    uint16_t *dTmp3 = nullptr;          // [KS, max(D, FFN, Hq*Dh)] BF16
    uint16_t *dTmp4 = nullptr;          // [KS, max(D, FFN, Hq*Dh)] BF16
    uint16_t *dTmpR = nullptr;          // [KS, max(96, tRank, linkRank, outRank)] BF16
    uint16_t *dDQ = nullptr;            // [KS, Hq*Dh] BF16
    uint16_t *dDK = nullptr;            // [KS, Hq*Dh] BF16
    uint16_t *dDV = nullptr;            // [KS, Hq*Dh] BF16
    uint16_t *dMergeZGrad = nullptr;    // [S, K*D] BF16
    uint16_t *dMergeMidGrad = nullptr;  // [S, mlpMergeDim] BF16
    uint16_t *dMergeLogitGrad = nullptr;// [S, K] BF16

    void alloc(const ModelConfig &cfg, int seqLen, int passes, int lStart, int lEnd,
               int tr, int lr, int orank, int pdim, int mDim) {
        K = cfg.strandK; S = seqLen; D = cfg.hiddenSize; FFN = cfg.intermediateSize;
        Hq = cfg.numHeads; Hkv = cfg.numKvHeads; Dh = cfg.headDim; V = cfg.vocabSize;
        numLayers = cfg.numLayers; loopStart = lStart; loopEnd = lEnd;
        tRank = tr; linkRank = lr; outRank = orank; phaseDim = pdim; mlpMergeDim = mDim;
        maxPasses = passes;

        size_t KS = size_t(K) * S;
        size_t inner = size_t(Hq) * Dh;
        size_t kvInner = size_t(Hkv) * Dh;
        size_t maxW = std::max({size_t(D), size_t(FFN), inner});
        size_t maxR = std::max({size_t(96), size_t(cfg.strandDeltaRank), size_t(tRank), size_t(linkRank), size_t(outRank)});

        lapHPrev.resize(maxPasses, nullptr);
        lapBlock2Prev.resize(maxPasses, nullptr);
        for (int p = 1; p < maxPasses; ++p) {
            lapHPrev[p] = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
            lapBlock2Prev[p] = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        }
        bandLayerPartIn.resize(numLayers, nullptr);
        for (int i = loopStart; i < loopEnd; ++i) {
            bandLayerPartIn[i] = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        }
        for (int lyr : cfg.strandLinkLayers) {
            if (lyr >= loopStart && lyr < loopEnd) {
                bandLinkPartIn[lyr] = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
            }
        }
        topLayerPartIn.resize(numLayers, nullptr);
        for (int i = loopEnd; i < numLayers; ++i) {
            topLayerPartIn[i] = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        }
        for (int c = 0; c < 8; ++c) {
            topCommitted[c] = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
            preMergeCommitted[c] = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
            dCommF32[c] = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
            dBandCommF32[c] = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        }
        preMergePartial  = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        preMergeStateSum = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        preMergeZ        = static_cast<uint16_t *>(gpuAlloc(size_t(S) * K * D * sizeof(uint16_t)));
        preMergeMidPre   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * mlpMergeDim * sizeof(uint16_t)));
        finalPartial     = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        finalHIn         = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        lapBlock2Out     = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        lapDelta         = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        lapDeltaNorm     = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        lapOutMid        = static_cast<uint16_t *>(gpuAlloc(KS * outRank * sizeof(uint16_t)));
        lapTarget        = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        lapReentrySrc    = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        lapReentryOut    = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        modeBMerged      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        modeBMergeState  = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        modeBMergeZ      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * K * D * sizeof(uint16_t)));
        modeBMergeMidPre = static_cast<uint16_t *>(gpuAlloc(size_t(S) * mlpMergeDim * sizeof(uint16_t)));
        modeBMergeW      = static_cast<float *>(gpuAlloc(size_t(S) * K * sizeof(float)));

        wHAttn         = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wAttnNormOut   = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wQPre          = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wKPre          = static_cast<uint16_t *>(gpuAlloc(KS * kvInner * sizeof(uint16_t)));
        wQ             = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wK             = static_cast<uint16_t *>(gpuAlloc(KS * kvInner * sizeof(uint16_t)));
        wV             = static_cast<uint16_t *>(gpuAlloc(KS * kvInner * sizeof(uint16_t)));
        wAttnOut       = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wOTmp          = static_cast<uint16_t *>(gpuAlloc(KS * maxR * sizeof(uint16_t)));
        wPartAfterAttn = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wHMlp          = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wMlpNormOut    = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wGatePre       = static_cast<uint16_t *>(gpuAlloc(KS * FFN * sizeof(uint16_t)));
        wUpPre         = static_cast<uint16_t *>(gpuAlloc(KS * FFN * sizeof(uint16_t)));
        wSiluOut       = static_cast<uint16_t *>(gpuAlloc(KS * FFN * sizeof(uint16_t)));
        wDownTmp       = static_cast<uint16_t *>(gpuAlloc(KS * maxR * sizeof(uint16_t)));
        wLinkState     = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wLinkQNorm     = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wLinkHk        = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wLinkKin       = static_cast<uint16_t *>(gpuAlloc(KS * D * sizeof(uint16_t)));
        wLinkQTmp      = static_cast<uint16_t *>(gpuAlloc(KS * maxR * sizeof(uint16_t)));
        wLinkQ         = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wLinkK         = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wLinkVPre      = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wLinkV         = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        wLinkOut       = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));

        dPartF32           = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dPrevPartF32       = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dNextPrevPartF32   = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dPrevBlock2F32     = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dNextPrevBlock2F32 = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dBandPartF32       = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dStateF32          = static_cast<float *>(gpuAlloc(KS * D * sizeof(float)));
        dMergeWF32         = static_cast<float *>(gpuAlloc(size_t(S) * K * sizeof(float)));
        dAlphaF32          = static_cast<float *>(gpuAlloc(size_t(K) * sizeof(float)));
        dPhaseVecF32       = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        wLse               = static_cast<float *>(gpuAlloc(KS * Hq * sizeof(float)));
        wDRow              = static_cast<float *>(gpuAlloc(KS * Hq * sizeof(float)));
        dTrainLogit        = static_cast<float *>(gpuAlloc(size_t(S) * V * sizeof(float)));
        dDLogits           = static_cast<uint16_t *>(gpuAlloc(size_t(S) * V * sizeof(uint16_t)));
        dTargets           = static_cast<int32_t *>(gpuAlloc(size_t(S) * sizeof(int32_t)));
        dValidKS           = static_cast<int32_t *>(gpuAlloc(KS * sizeof(int32_t)));
        dLossSum           = static_cast<float *>(gpuAlloc(sizeof(float)));
        dValidCnt          = static_cast<int32_t *>(gpuAlloc(sizeof(int32_t)));
        dGradNormSq        = static_cast<float *>(gpuAlloc(sizeof(float)));
        dTmp1              = static_cast<uint16_t *>(gpuAlloc(KS * maxW * sizeof(uint16_t)));
        dTmp2              = static_cast<uint16_t *>(gpuAlloc(KS * maxW * sizeof(uint16_t)));
        dTmp3              = static_cast<uint16_t *>(gpuAlloc(KS * maxW * sizeof(uint16_t)));
        dTmp4              = static_cast<uint16_t *>(gpuAlloc(KS * maxW * sizeof(uint16_t)));
        dTmpR              = static_cast<uint16_t *>(gpuAlloc(KS * maxR * sizeof(uint16_t)));
        dDQ                = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        dDK                = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        dDV                = static_cast<uint16_t *>(gpuAlloc(KS * inner * sizeof(uint16_t)));
        dMergeZGrad        = static_cast<uint16_t *>(gpuAlloc(size_t(S) * K * D * sizeof(uint16_t)));
        dMergeMidGrad      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * mlpMergeDim * sizeof(uint16_t)));
        dMergeLogitGrad    = static_cast<uint16_t *>(gpuAlloc(size_t(S) * K * sizeof(uint16_t)));
    }

    void freeAll() {
        for (auto *p : lapHPrev) gpuFree(p);
        for (auto *p : lapBlock2Prev) gpuFree(p);
        for (auto *p : bandLayerPartIn) gpuFree(p);
        for (auto &kv : bandLinkPartIn) gpuFree(kv.second);
        for (auto *p : topLayerPartIn) gpuFree(p);
        for (int c = 0; c < 8; ++c) {
            gpuFree(topCommitted[c]); gpuFree(preMergeCommitted[c]);
            gpuFree(dCommF32[c]); gpuFree(dBandCommF32[c]);
        }
        gpuFree(preMergePartial); gpuFree(preMergeStateSum); gpuFree(preMergeZ); gpuFree(preMergeMidPre);
        gpuFree(finalPartial); gpuFree(finalHIn); gpuFree(lapBlock2Out);
        gpuFree(lapDelta); gpuFree(lapDeltaNorm); gpuFree(lapOutMid); gpuFree(lapTarget);
        gpuFree(lapReentrySrc); gpuFree(lapReentryOut);
        gpuFree(modeBMerged); gpuFree(modeBMergeState); gpuFree(modeBMergeZ); gpuFree(modeBMergeMidPre); gpuFree(modeBMergeW);
        gpuFree(wHAttn); gpuFree(wAttnNormOut); gpuFree(wQPre); gpuFree(wKPre);
        gpuFree(wQ); gpuFree(wK); gpuFree(wV); gpuFree(wAttnOut); gpuFree(wOTmp);
        gpuFree(wPartAfterAttn); gpuFree(wHMlp); gpuFree(wMlpNormOut);
        gpuFree(wGatePre); gpuFree(wUpPre); gpuFree(wSiluOut); gpuFree(wDownTmp);
        gpuFree(wLinkState); gpuFree(wLinkQNorm); gpuFree(wLinkHk); gpuFree(wLinkKin);
        gpuFree(wLinkQTmp); gpuFree(wLinkQ); gpuFree(wLinkK); gpuFree(wLinkVPre); gpuFree(wLinkV); gpuFree(wLinkOut);
        gpuFree(dPartF32); gpuFree(dPrevPartF32); gpuFree(dNextPrevPartF32);
        gpuFree(dPrevBlock2F32); gpuFree(dNextPrevBlock2F32);
        gpuFree(dBandPartF32); gpuFree(dStateF32); gpuFree(dMergeWF32);
        gpuFree(dAlphaF32); gpuFree(dPhaseVecF32);
        gpuFree(wLse); gpuFree(wDRow);
        gpuFree(dTrainLogit); gpuFree(dDLogits); gpuFree(dTargets); gpuFree(dValidKS);
        gpuFree(dLossSum); gpuFree(dValidCnt); gpuFree(dGradNormSq);
        gpuFree(dTmp1); gpuFree(dTmp2); gpuFree(dTmp3); gpuFree(dTmp4); gpuFree(dTmpR);
        gpuFree(dDQ); gpuFree(dDK); gpuFree(dDV);
        gpuFree(dMergeZGrad); gpuFree(dMergeMidGrad); gpuFree(dMergeLogitGrad);
    }
};

struct LayerTRefV2 { int oA, oB, downA, downB; };
struct LinkTRefV2  { int qA, qB; };

// ── Native CUDA Exact Multi-Lap BPTT Toroid v2 Trainer ────────────────────────

QJsonObject BraidEngine::trainToroidalModel(const TorusTrainConfig &tcfg,
                                            std::atomic<bool> &cancelFlag,
                                            std::function<void(const QJsonObject &)> progressCb) {
    QJsonObject result;
    auto emitProg = [&](const std::string &stage, int step, int total, double loss, const std::string &msg) {
        QJsonObject p;
        p["stage"] = QString::fromStdString(stage);
        p["step"] = step;
        p["total"] = total;
        if (loss >= 0.0) p["loss"] = std::round(loss * 10000.0) / 10000.0;
        p["message"] = QString::fromStdString(msg);
        emitLog("[torus-v2] " + msg);
        if (progressCb) progressCb(p);
    };

    // 1. Load base model
    std::string baseRef = tcfg.baseModel.empty() ? "main" : tcfg.baseModel;
    if (!m_loaded || m_revision != baseRef) {
        std::string err;
        if (!loadModel(baseRef, &err)) {
            result["ok"] = false;
            result["error"] = QString::fromStdString("Failed to load base: " + err);
            return result;
        }
    }

    // 2. Build strictly disjoint train & validation chunks (ZERO duplication before split!)
    const int S = std::clamp(tcfg.seqLen, 48, 512);
    std::string cacheDir = m_repoRoot + "/.corpus_cache";
    std::vector<std::string> userDocs;
    if (!tcfg.corpusPaths.empty() || !tcfg.inlineCorpus.empty()) {
        userDocs = loadCorpusNative(tcfg.corpusPaths, tcfg.inlineCorpus, cacheDir, nullptr,
                                    [&]() { return cancelFlag.load(); });
    }

    std::vector<std::vector<int32_t>> trainChunks;
    std::vector<std::vector<int32_t>> valChunks;

    auto encodeToChunks = [&](const std::vector<std::string> &ds, int stride, size_t maxC) {
        std::vector<int32_t> stream;
        for (const auto &doc : ds) {
            auto toks = m_tok.encode(doc);
            if (toks.size() < 8) continue;
            stream.insert(stream.end(), toks.begin(), toks.end());
            stream.push_back(m_tok.eosId());
        }
        std::vector<std::vector<int32_t>> out;
        for (size_t pos = 0; pos + size_t(S) + 1 <= stream.size(); pos += size_t(stride)) {
            out.emplace_back(stream.begin() + pos, stream.begin() + pos + S + 1);
            if (out.size() >= maxC) break;
        }
        return out;
    };

    if (!userDocs.empty()) {
        // Strict document/stream split BEFORE any tiling!
        std::vector<int32_t> fullStream;
        for (const auto &doc : userDocs) {
            auto toks = m_tok.encode(doc);
            if (toks.size() < 8) continue;
            fullStream.insert(fullStream.end(), toks.begin(), toks.end());
            fullStream.push_back(m_tok.eosId());
        }
        size_t totalToks = fullStream.size();
        size_t valToks = std::clamp(totalToks * 15 / 100, size_t(S + 1), std::min(totalToks / 2, size_t(S + 1) * 32));
        size_t trainToks = (totalToks > valToks + size_t(S) + 1) ? (totalToks - valToks) : 0;

        if (trainToks >= size_t(S) + 1) {
            int stride = std::max(32, S / 2);
            for (size_t pos = 0; pos + size_t(S) + 1 <= trainToks; pos += size_t(stride)) {
                trainChunks.emplace_back(fullStream.begin() + pos, fullStream.begin() + pos + S + 1);
                if (trainChunks.size() >= 3000) break;
            }
            for (size_t pos = trainToks; pos + size_t(S) + 1 <= totalToks; pos += size_t(S)) {
                valChunks.emplace_back(fullStream.begin() + pos, fullStream.begin() + pos + S + 1);
                if (valChunks.size() >= 32) break;
            }
        } else {
            // Short user corpus: keep user corpus strictly in train, evaluate on disjoint built-in val!
            while (fullStream.size() < size_t(S + 1) * 4 && !fullStream.empty()) {
                auto orig = fullStream;
                fullStream.insert(fullStream.end(), orig.begin(), orig.end());
            }
            for (size_t pos = 0; pos + size_t(S) + 1 <= fullStream.size(); pos += size_t(std::max(32, S / 2))) {
                trainChunks.emplace_back(fullStream.begin() + pos, fullStream.begin() + pos + S + 1);
            }
            valChunks = encodeToChunks(builtinValDocs(), S, 16);
        }
    } else {
        trainChunks = encodeToChunks(builtinTrainDocs(), std::max(32, S / 2), 1500);
        valChunks = encodeToChunks(builtinValDocs(), S, 16);
    }
    if (trainChunks.empty()) {
        result["ok"] = false;
        result["error"] = QString::fromStdString("Corpus too short to form a single training chunk of length " + std::to_string(S + 1));
        return result;
    }

    // Baseline 1-pass held-out validation PPL BEFORE training
    double ppl1Base = evalPerplexity(valChunks, 1, "none");
    emitProg("eval_base", 0, 1, std::log(std::max(1.0, ppl1Base)),
             "Baseline 1-pass held-out val PPL = " + std::to_string(ppl1Base) +
             " (" + std::to_string(trainChunks.size()) + " train / " + std::to_string(valChunks.size()) + " disjoint val chunks)");

    // 3. Configure Toroid v2 parameters (weight-tied, per-strand individuated, zero dead slot 0!)
    const int K = m_cfg.strandK;
    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int inner = Hq * Dh;
    const int V = m_cfg.vocabSize;
    const int rEnergy = m_cfg.energyRank;
    const int eSteps = m_cfg.energySteps;
    const float eps = m_cfg.normEps;

    const bool isAblation1P = tcfg.ablationOnePass;
    const std::string mode = (tcfg.mode == "torus") ? "torus" : "strand";
    const int maxPasses = isAblation1P ? 1 : std::clamp(tcfg.maxPasses, 2, 12);
    const int loopStart = (mode == "torus") ? m_cfg.strandBandStart : std::clamp(tcfg.loopStart, m_cfg.strandBandStart, 29);
    const int loopEnd = (m_cfg.strandMergeLayer > 0) ? m_cfg.strandMergeLayer : 30;
    const int tRank = std::clamp(tcfg.deltaRank, 4, 96);
    const int linkRank = std::clamp(tcfg.linkRank, 4, 64);
    const int outRank = std::clamp(tcfg.outRank, 8, 96);
    const int phaseDim = std::clamp(tcfg.phaseDim, 4, 32);
    const int gradAccum = std::clamp(tcfg.gradAccum, 1, 16);
    const float multiSelfMix = std::clamp(tcfg.multiSelfMix, 0.0f, 1.0f);

    std::lock_guard<std::mutex> lk(m_mutex);
    ensureScratch(K, S);
    ensureKvCache(K, std::max(S + 32, 256), std::max(1, maxPasses), loopStart, loopEnd);

    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd0(0.0f, 1.0f);
    auto mkRand = [&](int n, float stdv) {
        std::vector<float> v(n);
        for (int j = 0; j < n; ++j) v[j] = nd0(rng) * stdv;
        return v;
    };

    std::vector<TParam> params;
    std::unordered_map<std::string, int> pIdx;

    // 3a. torus.v2.gate_base [K] F32 — init -2.5 (sigmoid ~= 0.076: gentle step-0 + strong step-1 gradients!)
    {
        TParam tp;
        allocTParam(tp, "torus.v2.gate_base", {K}, std::vector<float>(K, -2.5f), "F32", true, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size()); params.push_back(tp);
    }
    // 3b. torus.v2.gate_phase [K, phaseDim] F32 — init 0.0
    {
        TParam tp;
        allocTParam(tp, "torus.v2.gate_phase", {K, phaseDim}, std::vector<float>(size_t(K) * phaseDim, 0.0f), "F32", true, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size()); params.push_back(tp);
    }
    // 3c. torus.v2.bridge_norm [D] BF16 — init 1.0
    {
        TParam tp;
        allocTParam(tp, "torus.v2.bridge_norm", {D}, std::vector<float>(D, 1.0f), "BF16", false, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size()); params.push_back(tp);
    }
    // 3d. torus.v2.pass_embed [K, D] BF16 — zero-init
    {
        TParam tp;
        allocTParam(tp, "torus.v2.pass_embed", {K, D}, std::vector<float>(size_t(K) * D, 0.0f), "BF16", false, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size()); params.push_back(tp);
    }
    // 3e. torus.v2.phase_proj [D, phaseDim] BF16 — zero-init
    {
        TParam tp;
        allocTParam(tp, "torus.v2.phase_proj", {D, phaseDim}, std::vector<float>(size_t(D) * phaseDim, 0.0f), "BF16", false, true, m_gpu.stream);
        pIdx[tp.name] = int(params.size()); params.push_back(tp);
    }
    // 3f. torus.v2.out_A [K, outRank, D] & torus.v2.out_B [K, D, outRank] (zero-init!)
    {
        TParam oa, ob;
        allocTParam(oa, "torus.v2.out_A", {K, outRank, D}, mkRand(K * outRank * D, 1.0f / std::sqrt(float(D))), "BF16", false, true, m_gpu.stream);
        allocTParam(ob, "torus.v2.out_B", {K, D, outRank}, std::vector<float>(size_t(K) * D * outRank, 0.0f), "BF16", false, true, m_gpu.stream);
        pIdx[oa.name] = int(params.size()); params.push_back(oa);
        pIdx[ob.name] = int(params.size()); params.push_back(ob);
    }
    // 3g. Per-layer per-strand LoopDeltas on [loopStart..loopEnd)
    std::unordered_map<int, LayerTRefV2> lRefs;
    for (int i = loopStart; i < loopEnd; ++i) {
        std::string pre = "layers." + std::to_string(i) + ".torus.v2.";
        LayerTRefV2 ref{};
        TParam oa, ob, da, db;
        allocTParam(oa, pre + "o_A", {K, tRank, inner}, mkRand(K * tRank * inner, 1.0f / std::sqrt(float(inner))), "BF16", false, true, m_gpu.stream);
        allocTParam(ob, pre + "o_B", {K, D, tRank}, std::vector<float>(size_t(K) * D * tRank, 0.0f), "BF16", false, true, m_gpu.stream);
        allocTParam(da, pre + "down_A", {K, tRank, FFN}, mkRand(K * tRank * FFN, 1.0f / std::sqrt(float(FFN))), "BF16", false, true, m_gpu.stream);
        allocTParam(db, pre + "down_B", {K, D, tRank}, std::vector<float>(size_t(K) * D * tRank, 0.0f), "BF16", false, true, m_gpu.stream);
        ref.oA = int(params.size()); params.push_back(oa);
        ref.oB = int(params.size()); params.push_back(ob);
        ref.downA = int(params.size()); params.push_back(da);
        ref.downB = int(params.size()); params.push_back(db);
        lRefs[i] = ref;
    }
    // 3h. Per-link per-strand Query LoopDeltas on links inside [loopStart..loopEnd)
    std::unordered_map<int, LinkTRefV2> linkRefs;
    for (int lyr : m_cfg.strandLinkLayers) {
        if (lyr < loopStart || lyr >= loopEnd || !m_links.count(lyr)) continue;
        std::string pre = "strand_links." + std::to_string(lyr) + ".torus.v2.";
        LinkTRefV2 lref{};
        TParam qa, qb;
        allocTParam(qa, pre + "q_A", {K, linkRank, D}, mkRand(K * linkRank * D, 1.0f / std::sqrt(float(D))), "BF16", false, true, m_gpu.stream);
        allocTParam(qb, pre + "q_B", {K, inner, linkRank}, std::vector<float>(size_t(K) * inner * linkRank, 0.0f), "BF16", false, true, m_gpu.stream);
        lref.qA = int(params.size()); params.push_back(qa);
        lref.qB = int(params.size()); params.push_back(qb);
        linkRefs[lyr] = lref;
    }

    int64_t totalTrainParams = 0;
    for (const auto &tp : params) totalTrainParams += tp.numel;

    // 4. Allocate O(1)-depth Checkpointed BPTT Workspace
    TorusV2Workspace ws;
    ws.alloc(m_cfg, S, std::max(2, maxPasses), loopStart, loopEnd, tRank, linkRank, outRank, phaseDim, m_merge.mlpDim);

    std::vector<std::pair<int, int>> blockRanges;
    for (size_t bi = 0; bi < m_cfg.attnResBoundaries.size(); ++bi) {
        int bs = m_cfg.attnResBoundaries[bi];
        int be = (bi + 1 < m_cfg.attnResBoundaries.size()) ? m_cfg.attnResBoundaries[bi + 1] : m_cfg.numLayers;
        blockRanges.push_back({bs, be});
    }

    // ── Exact Per-Strand LoRA Forward & Backward Helpers ──────────────────────
    auto loraFwd = [&](const uint16_t *A, const uint16_t *B, int r, int inD, int outD,
                       const uint16_t *xIn, uint16_t *midOut, uint16_t *yOut, float betaY = 1.0f) {
        gpuStridedBatchedLinearBF16(m_gpu, xIn, (long long)S * inD, A, (long long)r * inD,
                                    midOut, (long long)S * r, S, r, inD, K, 1.0f, 0.0f);
        gpuStridedBatchedLinearBF16(m_gpu, midOut, (long long)S * r, B, (long long)outD * r,
                                    yOut, (long long)S * outD, S, outD, r, K, 1.0f, betaY);
    };

    auto loraBwdInputOnly = [&](const uint16_t *A, const uint16_t *B, int r, int inD, int outD,
                                const uint16_t *dY, uint16_t *dXOut, float betaX = 1.0f) {
        // y += x @ A^T @ B^T  =>  dMid = dY @ B, dX += dMid @ A
        gpuStridedBatchedGemmBF16(m_gpu, false, false,
                                  dY, (long long)S * outD,
                                  B, (long long)outD * r,
                                  ws.dTmpR, (long long)S * r,
                                  S, r, outD, K, 1.0f, 0.0f);
        gpuStridedBatchedGemmBF16(m_gpu, false, false,
                                  ws.dTmpR, (long long)S * r,
                                  A, (long long)r * inD,
                                  dXOut, (long long)S * inD,
                                  S, inD, r, K, 1.0f, betaX);
    };

    auto loraBwdFull = [&](const uint16_t *A, const uint16_t *B, float *gA, float *gB,
                           int r, int inD, int outD,
                           const uint16_t *xIn, const uint16_t *midIn, const uint16_t *dY,
                           uint16_t *dXOut, float betaX = 1.0f) {
        // gB[k, outD, r] += dY[k]^T @ midIn[k]
        gpuStridedBatchedGemmBF16ToF32(m_gpu, true, false,
                                       dY, (long long)S * outD,
                                       midIn, (long long)S * r,
                                       gB, (long long)outD * r,
                                       outD, r, S, K, 1.0f, 1.0f);
        // dMid[k, S, r] = dY[k] @ B[k]
        gpuStridedBatchedGemmBF16(m_gpu, false, false,
                                  dY, (long long)S * outD,
                                  B, (long long)outD * r,
                                  ws.dTmpR, (long long)S * r,
                                  S, r, outD, K, 1.0f, 0.0f);
        // gA[k, r, inD] += dMid[k]^T @ xIn[k]
        gpuStridedBatchedGemmBF16ToF32(m_gpu, true, false,
                                       ws.dTmpR, (long long)S * r,
                                       xIn, (long long)S * inD,
                                       gA, (long long)r * inD,
                                       r, inD, S, K, 1.0f, 1.0f);
        // dX[k, S, inD] += dMid[k] @ A[k]
        if (dXOut) {
            gpuStridedBatchedGemmBF16(m_gpu, false, false,
                                      ws.dTmpR, (long long)S * r,
                                      A, (long long)r * inD,
                                      dXOut, (long long)S * inD,
                                      S, inD, r, K, 1.0f, betaX);
        }
    };

    // Host mirrors of gate/phase params updated each AdamW step
    std::vector<float> hGateBase(K), hGatePhase(size_t(K) * phaseDim), hPhaseProj(size_t(D) * phaseDim);
    auto syncPhaseHost = [&]() {
        gpuMemcpyD2H(hGateBase.data(), params[pIdx["torus.v2.gate_base"]].masterF32, hGateBase.size() * sizeof(float), m_gpu.stream);
        gpuMemcpyD2H(hGatePhase.data(), params[pIdx["torus.v2.gate_phase"]].masterF32, hGatePhase.size() * sizeof(float), m_gpu.stream);
        gpuMemcpyD2H(hPhaseProj.data(), params[pIdx["torus.v2.phase_proj"]].masterF32, hPhaseProj.size() * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
    };

    auto prepLapPhase = [&](int p, int activePasses,
                            std::vector<float> &phiOut, std::vector<float> &sigOut, std::vector<float> &alphaOut) {
        float stepDt = (activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
        float tPhase = std::clamp(float(p) * stepDt, 0.0f, 1.0f);
        computePhaseBasis(tPhase, phaseDim, phiOut);
        sigOut.resize(K);
        alphaOut.resize(K);
        for (int k = 0; k < K; ++k) {
            float logit = hGateBase[k];
            for (int m = 0; m < phaseDim; ++m) logit += hGatePhase[size_t(k) * phaseDim + m] * phiOut[m];
            sigOut[k] = 1.0f / (1.0f + std::exp(-logit));
            alphaOut[k] = stepDt * sigOut[k];
        }
        gpuMemcpyH2D(m_dTorusAlpha, alphaOut.data(), size_t(K) * sizeof(float), m_gpu.stream);
        std::vector<float> pVec(D, 0.0f);
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            const float *row = hPhaseProj.data() + size_t(d) * phaseDim;
            for (int m = 0; m < phaseDim; ++m) acc += row[m] * phiOut[m];
            pVec[d] = acc;
        }
        gpuMemcpyH2D(m_dTorusPhaseVec, pVec.data(), size_t(D) * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
    };

    // ── Exact Single-Layer Forward (with optional full workspace save for exact bwd) ─
    auto runSingleLayer = [&](int i, int B_cur, bool inStrands, bool applyTorusAdapters,
                              uint16_t *const *commPtrs, int nComm,
                              uint16_t *partialBuf, bool preRouted, const uint16_t *preRoutedH,
                              bool saveWS) {
        const auto &L = m_layers[i];
        int N_tok = B_cur * S;
        size_t nBytes = size_t(N_tok) * D * sizeof(uint16_t);
        uint16_t *kvK = m_kvK[i]; // slot 0 scratch KV (overwritten cleanly at posOffset=0!)
        uint16_t *kvV = m_kvV[i];

        uint16_t *hAttnBuf = saveWS ? ws.wHAttn : m_dH;
        if (preRouted) {
            if (preRoutedH != hAttnBuf) gpuMemcpyD2D(hAttnBuf, preRoutedH, nBytes, m_gpu.stream);
        } else {
            kEnergyRouteBF16(m_gpu.stream, commPtrs, nComm, partialBuf,
                             L.attnResQw, L.attnResWU, L.attnResSigma,
                             hAttnBuf, N_tok, D, rEnergy, eSteps, eps);
        }

        uint16_t *anBuf = saveWS ? ws.wAttnNormOut : m_dNorm;
        uint16_t *qBuf  = saveWS ? ws.wQ : m_dQ;
        uint16_t *kBuf  = saveWS ? ws.wK : m_dK;
        uint16_t *vBuf  = saveWS ? ws.wV : m_dV;
        uint16_t *aoBuf = saveWS ? ws.wAttnOut : m_dAttnOut;

        kRmsNormBF16(m_gpu.stream, hAttnBuf, L.attnNorm, anBuf, N_tok, D, eps);
        gpuLinearBF16(m_gpu, anBuf, L.qProj, qBuf, N_tok, inner, D);
        gpuLinearBF16(m_gpu, anBuf, L.kProj, kBuf, N_tok, Hkv * Dh, D);
        gpuLinearBF16(m_gpu, anBuf, L.vProj, vBuf, N_tok, Hkv * Dh, D);
        if (saveWS) {
            gpuMemcpyD2D(ws.wQPre, qBuf, size_t(N_tok) * inner * sizeof(uint16_t), m_gpu.stream);
            gpuMemcpyD2D(ws.wKPre, kBuf, size_t(N_tok) * Hkv * Dh * sizeof(uint16_t), m_gpu.stream);
        }
        kQkNormRopeBF16(m_gpu.stream, qBuf, kBuf, L.qNorm, L.kNorm, nullptr, 0, B_cur, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
        kAppendKvCacheBF16(m_gpu.stream, kBuf, vBuf, kvK, kvV, 0, B_cur, S, Hkv, m_kvMaxSeq, Dh);
        kGqaAttentionBF16(m_gpu.stream, qBuf, kvK, kvV, aoBuf, B_cur, S, 0, Hq, Hkv, m_kvMaxSeq, Dh);

        gpuLinearBF16(m_gpu, aoBuf, L.oProj, m_dProjOut, N_tok, D, inner);
        if (inStrands && L.hasDelta) {
            loraFwd(L.dO.A, L.dO.B, L.dO.rank, L.dO.inDim, L.dO.outDim, aoBuf, m_dDeltaTmp, m_dProjOut, 1.0f);
        }
        if (applyTorusAdapters && inStrands && lRefs.count(i)) {
            const auto &ref = lRefs[i];
            loraFwd(params[ref.oA].paramBF16, params[ref.oB].paramBF16, tRank, inner, D,
                    aoBuf, saveWS ? ws.wOTmp : m_dTorusDeltaTmp, m_dProjOut, 1.0f);
        }
        kAddInplaceBF16(m_gpu.stream, partialBuf, m_dProjOut, N_tok * D);
        if (saveWS) gpuMemcpyD2D(ws.wPartAfterAttn, partialBuf, nBytes, m_gpu.stream);

        uint16_t *hMlpBuf = saveWS ? ws.wHMlp : m_dH;
        uint16_t *mnBuf   = saveWS ? ws.wMlpNormOut : m_dNorm;
        uint16_t *gBuf    = saveWS ? ws.wGatePre : m_dGate;
        uint16_t *uBuf    = saveWS ? ws.wUpPre : m_dUp;
        uint16_t *sBuf    = saveWS ? ws.wSiluOut : m_dGate;

        kEnergyRouteBF16(m_gpu.stream, commPtrs, nComm, partialBuf,
                         L.mlpResQw, L.mlpResWU, L.mlpResSigma,
                         hMlpBuf, N_tok, D, rEnergy, eSteps, eps);
        kRmsNormBF16(m_gpu.stream, hMlpBuf, L.ffnNorm, mnBuf, N_tok, D, eps);
        gpuLinearBF16(m_gpu, mnBuf, L.gateProj, gBuf, N_tok, FFN, D);
        gpuLinearBF16(m_gpu, mnBuf, L.upProj, uBuf, N_tok, FFN, D);
        if (inStrands && L.hasDelta) {
            loraFwd(L.dGate.A, L.dGate.B, L.dGate.rank, D, FFN, mnBuf, m_dDeltaTmp, gBuf, 1.0f);
            loraFwd(L.dUp.A, L.dUp.B, L.dUp.rank, D, FFN, mnBuf, m_dDeltaTmp, uBuf, 1.0f);
        }
        kSiluMulBF16(m_gpu.stream, gBuf, uBuf, sBuf, N_tok * FFN);
        gpuLinearBF16(m_gpu, sBuf, L.downProj, m_dProjOut, N_tok, D, FFN);
        if (inStrands && L.hasDelta) {
            loraFwd(L.dDown.A, L.dDown.B, L.dDown.rank, FFN, D, sBuf, m_dDeltaTmp, m_dProjOut, 1.0f);
        }
        if (applyTorusAdapters && inStrands && lRefs.count(i)) {
            const auto &ref = lRefs[i];
            loraFwd(params[ref.downA].paramBF16, params[ref.downB].paramBF16, tRank, FFN, D,
                    sBuf, saveWS ? ws.wDownTmp : m_dTorusDeltaTmp, m_dProjOut, 1.0f);
        }
        kAddInplaceBF16(m_gpu.stream, partialBuf, m_dProjOut, N_tok * D);
    };

    // ── Exact Single-Layer Backward (Attention + QK-Norm+RoPE + MLP + StrandDelta + AttnRes + Torus LoRA) ─
    auto backwardSingleLayer = [&](int i, int B_cur, bool inStrands, bool applyTorusAdapters,
                                   uint16_t *const *commPtrs, int nComm,
                                   const uint16_t *partBeforeLayer,
                                   float *const *dCommPtrs, float *dPartBuf,
                                   bool isBoundaryLayer,
                                   uint16_t *const *bndCommPtrs, int bndNComm, const uint16_t *bndPartIn,
                                   float *const *dBndCommPtrs, float *dBndPartOut) {
        const auto &L = m_layers[i];
        int N_tok = B_cur * S;

        // 1. MLP sublayer backward
        kF32ToBF16(m_gpu.stream, dPartBuf, ws.dTmp4, N_tok * D); // dProjOut [N_tok, D]
        gpuGemmBF16(m_gpu, false, false, ws.dTmp4, L.downProj, ws.dTmp1, N_tok, FFN, D, 1.0f, 0.0f);
        if (inStrands && L.hasDelta) {
            loraBwdInputOnly(L.dDown.A, L.dDown.B, L.dDown.rank, FFN, D, ws.dTmp4, ws.dTmp1, 1.0f);
        }
        if (applyTorusAdapters && inStrands && lRefs.count(i)) {
            const auto &ref = lRefs[i];
            loraBwdFull(params[ref.downA].paramBF16, params[ref.downB].paramBF16,
                        params[ref.downA].gradF32, params[ref.downB].gradF32,
                        tRank, FFN, D, ws.wSiluOut, ws.wDownTmp, ws.dTmp4, ws.dTmp1, 1.0f);
        }
        kSiluMulBwdBF16(m_gpu.stream, ws.wGatePre, ws.wUpPre, ws.dTmp1, ws.dTmp2, ws.dTmp3, N_tok * FFN);
        gpuGemmBF16(m_gpu, false, false, ws.dTmp2, L.gateProj, ws.dTmp1, N_tok, D, FFN, 1.0f, 0.0f);
        gpuGemmBF16(m_gpu, false, false, ws.dTmp3, L.upProj,   ws.dTmp1, N_tok, D, FFN, 1.0f, 1.0f);
        if (inStrands && L.hasDelta) {
            loraBwdInputOnly(L.dGate.A, L.dGate.B, L.dGate.rank, D, FFN, ws.dTmp2, ws.dTmp1, 1.0f);
            loraBwdInputOnly(L.dUp.A,   L.dUp.B,   L.dUp.rank,   D, FFN, ws.dTmp3, ws.dTmp1, 1.0f);
        }
        kRmsNormBwdBF16(m_gpu.stream, ws.wHMlp, L.ffnNorm, ws.dTmp1, ws.dTmp2, nullptr, N_tok, D, eps);
        kEnergyRouteBwdBF16(m_gpu.stream, commPtrs, nComm, ws.wPartAfterAttn,
                            L.mlpResQw, L.mlpResWU, L.mlpResSigma, ws.dTmp2,
                            dCommPtrs, dPartBuf, N_tok, D, rEnergy, eSteps, eps);

        // 2. Attention sublayer backward (exact O + Torus/StrandDelta + GQA + QK-Norm+RoPE + QKV + AttnNorm + AttnRes!)
        kF32ToBF16(m_gpu.stream, dPartBuf, ws.dTmp4, N_tok * D); // dOOut [N_tok, D]
        gpuGemmBF16(m_gpu, false, false, ws.dTmp4, L.oProj, ws.dTmp1, N_tok, inner, D, 1.0f, 0.0f);
        if (inStrands && L.hasDelta) {
            loraBwdInputOnly(L.dO.A, L.dO.B, L.dO.rank, inner, D, ws.dTmp4, ws.dTmp1, 1.0f);
        }
        if (applyTorusAdapters && inStrands && lRefs.count(i)) {
            const auto &ref = lRefs[i];
            loraBwdFull(params[ref.oA].paramBF16, params[ref.oB].paramBF16,
                        params[ref.oA].gradF32, params[ref.oB].gradF32,
                        tRank, inner, D, ws.wAttnOut, ws.wOTmp, ws.dTmp4, ws.dTmp1, 1.0f);
        }
        kGqaAttentionBwdBF16(m_gpu.stream, ws.wQ, ws.wK, ws.wV, ws.wAttnOut, ws.dTmp1,
                             ws.dDQ, ws.dDK, ws.dDV, ws.wLse, ws.wDRow, B_cur, S, Hq, Hkv, Dh);
        kQkNormRopeBwdBF16(m_gpu.stream, ws.wQPre, ws.wKPre, L.qNorm, L.kNorm,
                           ws.dDQ, ws.dDK, nullptr, 0, B_cur, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
        gpuGemmBF16(m_gpu, false, false, ws.dDQ, L.qProj, ws.dTmp1, N_tok, D, inner, 1.0f, 0.0f);
        gpuGemmBF16(m_gpu, false, false, ws.dDK, L.kProj, ws.dTmp1, N_tok, D, Hkv * Dh, 1.0f, 1.0f);
        gpuGemmBF16(m_gpu, false, false, ws.dDV, L.vProj, ws.dTmp1, N_tok, D, Hkv * Dh, 1.0f, 1.0f);
        kRmsNormBwdBF16(m_gpu.stream, ws.wHAttn, L.attnNorm, ws.dTmp1, ws.dTmp2, nullptr, N_tok, D, eps);

        if (isBoundaryLayer) {
            kEnergyRouteBwdBF16(m_gpu.stream, bndCommPtrs, bndNComm, bndPartIn,
                                L.attnResQw, L.attnResWU, L.attnResSigma, ws.dTmp2,
                                dBndCommPtrs, dBndPartOut, N_tok, D, rEnergy, eSteps, eps);
        } else {
            kEnergyRouteBwdBF16(m_gpu.stream, commPtrs, nComm, partBeforeLayer,
                                L.attnResQw, L.attnResWU, L.attnResSigma, ws.dTmp2,
                                dCommPtrs, dPartBuf, N_tok, D, rEnergy, eSteps, eps);
        }
    };

    // ── Exact StrandLink Forward & Backward ───────────────────────────────────
    auto runSingleLink = [&](int lyrIdx, bool applyTorusLinkQ,
                             uint16_t *const *commPtrs, int nComm,
                             uint16_t *partialBuf, bool saveWS) {
        auto it = m_links.find(lyrIdx);
        if (it == m_links.end()) return;
        const auto &lw = it->second;
        int N_tok = K * S;
        uint16_t *stBuf  = saveWS ? ws.wLinkState : m_dStateSum;
        uint16_t *qnBuf  = saveWS ? ws.wLinkQNorm : m_dNorm;
        uint16_t *hkBuf  = saveWS ? ws.wLinkHk    : m_dLinkHk;
        uint16_t *kinBuf = saveWS ? ws.wLinkKin   : m_dLinkKin;
        uint16_t *qBuf   = saveWS ? ws.wLinkQ     : m_dLinkQ;
        uint16_t *kBuf   = saveWS ? ws.wLinkK     : m_dLinkK;
        uint16_t *vBuf   = saveWS ? ws.wLinkV     : m_dLinkV;
        uint16_t *oBuf   = saveWS ? ws.wLinkOut   : m_dLinkOut;

        kSumStackBF16(m_gpu.stream, commPtrs, nComm, partialBuf, stBuf, N_tok * D);
        kRmsNormBF16(m_gpu.stream, stBuf, lw.qNorm, qnBuf, N_tok, D, 1e-6f);
        gpuLinearBF16(m_gpu, qnBuf, lw.qProj, qBuf, N_tok, inner, D);
        if (applyTorusLinkQ && linkRefs.count(lyrIdx)) {
            const auto &lr = linkRefs[lyrIdx];
            loraFwd(params[lr.qA].paramBF16, params[lr.qB].paramBF16, linkRank, D, inner,
                    qnBuf, saveWS ? ws.wLinkQTmp : m_dTorusDeltaTmp, qBuf, 1.0f);
        }
        kTickRopeBF16(m_gpu.stream, qBuf, m_dTicks, K, S, Hq, Dh, 10000.0f);

        kRmsNormBF16(m_gpu.stream, stBuf, lw.kvNorm, hkBuf, N_tok, D, 1e-6f);
        kLinkPrepKeyInBF16(m_gpu.stream, hkBuf, lw.srcK, lw.trunkK, m_dTicks, kinBuf, K, K, S, D);
        gpuLinearBF16(m_gpu, kinBuf, lw.kProj, kBuf, N_tok, inner, D);
        kTickRopeBF16(m_gpu.stream, kBuf, m_dTicks, K, S, Hq, Dh, 10000.0f);

        gpuLinearBF16(m_gpu, hkBuf, lw.vProj, vBuf, N_tok, inner, D);
        if (saveWS) gpuMemcpyD2D(ws.wLinkVPre, vBuf, size_t(N_tok) * inner * sizeof(uint16_t), m_gpu.stream);
        kLinkGateValuesBF16(m_gpu.stream, stBuf, lw.gateW, lw.gateB, vBuf, K, S, D, inner, 1e-6f);

        uint16_t *lkK = m_linkKvK[0][lyrIdx];
        uint16_t *lkV = m_linkKvV[0][lyrIdx];
        kAppendKvCacheBF16(m_gpu.stream, kBuf, vBuf, lkK, lkV, 0, K, S, Hq, m_kvMaxSeq, Dh);
        kStrandLinkAttendBF16(m_gpu.stream, qBuf, lkK, lkV, lw.nullK, m_dLinkTicksCache, m_dLinkValidCache,
                              nullptr, nullptr, oBuf, nullptr, 1, K, S, 0, S, Hq, m_kvMaxSeq, Dh);
        gpuLinearBF16(m_gpu, oBuf, lw.oProj, m_dProjOut, N_tok, D, inner);
        kAddScaledInplaceBF16(m_gpu.stream, partialBuf, m_dProjOut, std::tanh(lw.alpha) * std::max(0.0f, lw.rEma), N_tok * D);
    };

    auto backwardSingleLink = [&](int lyrIdx, bool applyTorusLinkQ,
                                  uint16_t *const *commPtrs, int nComm,
                                  const uint16_t *partBeforeLink,
                                  float *const *dCommPtrs, float *dPartBuf) {
        auto it = m_links.find(lyrIdx);
        if (it == m_links.end()) return;
        const auto &lw = it->second;
        int N_tok = K * S;

        // Recompute this single link's forward intermediates cleanly into ws.wLink*
        gpuMemcpyD2D(ws.dTmp4, partBeforeLink, size_t(N_tok) * D * sizeof(uint16_t), m_gpu.stream);
        runSingleLink(lyrIdx, applyTorusLinkQ, commPtrs, nComm, ws.dTmp4, true);

        float wScale = std::tanh(lw.alpha) * std::max(0.0f, lw.rEma);
        kF32ToBF16(m_gpu.stream, dPartBuf, ws.dTmp4, N_tok * D);
        gpuGemmBF16(m_gpu, false, false, ws.dTmp4, lw.oProj, ws.dTmp1, N_tok, inner, D, wScale, 0.0f);

        kStrandLinkAttendBwdBF16(m_gpu.stream, ws.wLinkQ, ws.wLinkK, ws.wLinkV, lw.nullK,
                                 ws.wLinkOut, ws.dTmp1, m_dTicks, ws.dValidKS,
                                 nullptr, nullptr, ws.dDQ, ws.dDK, ws.dDV, ws.wLse, ws.wDRow,
                                 1, K, S, Hq, Dh);

        kTickRopeBwdBF16(m_gpu.stream, ws.dDQ, m_dTicks, K, S, Hq, Dh, 10000.0f);
        kTickRopeBwdBF16(m_gpu.stream, ws.dDK, m_dTicks, K, S, Hq, Dh, 10000.0f);

        gpuMemsetZero(ws.dStateF32, size_t(N_tok) * D * sizeof(float), m_gpu.stream);

        // Q branch + per-strand link Q LoRA backward
        gpuGemmBF16(m_gpu, false, false, ws.dDQ, lw.qProj, ws.dTmp1, N_tok, D, inner, 1.0f, 0.0f);
        if (applyTorusLinkQ && linkRefs.count(lyrIdx)) {
            const auto &lr = linkRefs[lyrIdx];
            loraBwdFull(params[lr.qA].paramBF16, params[lr.qB].paramBF16,
                        params[lr.qA].gradF32, params[lr.qB].gradF32,
                        linkRank, D, inner, ws.wLinkQNorm, ws.wLinkQTmp, ws.dDQ, ws.dTmp1, 1.0f);
        }
        kRmsNormBwdBF16(m_gpu.stream, ws.wLinkState, lw.qNorm, ws.dTmp1, ws.dTmp2, nullptr, N_tok, D, 1e-6f);
        kAddBF16ToF32(m_gpu.stream, ws.dStateF32, ws.dTmp2, N_tok * D, 1.0f);

        // V gate + K + V branches -> dHk -> kvNorm Bwd -> dStateF32
        kLinkGateValuesBwdBF16(m_gpu.stream, ws.wLinkState, lw.gateW, lw.gateB,
                               ws.wLinkVPre, ws.dDV, ws.dTmp3, ws.dStateF32, K, S, D, inner, 1e-6f);
        gpuGemmBF16(m_gpu, false, false, ws.dDK,   lw.kProj, ws.dTmp1, N_tok, D, inner, 1.0f, 0.0f);
        gpuGemmBF16(m_gpu, false, false, ws.dTmp3, lw.vProj, ws.dTmp1, N_tok, D, inner, 1.0f, 1.0f);
        kRmsNormBwdBF16(m_gpu.stream, ws.wLinkState, lw.kvNorm, ws.dTmp1, ws.dTmp2, nullptr, N_tok, D, 1e-6f);
        kAddBF16ToF32(m_gpu.stream, ws.dStateF32, ws.dTmp2, N_tok * D, 1.0f);

        // state = sum(committed) + partial => add dStateF32 to every committed slot + partial!
        for (int c = 0; c < nComm; ++c) {
            if (dCommPtrs[c]) kAddF32Inplace(m_gpu.stream, dCommPtrs[c], ws.dStateF32, N_tok * D, 1.0f);
        }
        kAddF32Inplace(m_gpu.stream, dPartBuf, ws.dStateF32, N_tok * D, 1.0f);
    };

    auto runMergeMLP = [&](const uint16_t *stateBuf, uint16_t *zOut, uint16_t *midPreOut, float *wOut) {
        kMergePackNormBF16(m_gpu.stream, stateBuf, nullptr, zOut, 1, K, K, S, D, 1e-6f);
        gpuLinearBF16(m_gpu, zOut, m_merge.upW, midPreOut, S, m_merge.mlpDim, K * D);
        gpuMemcpyD2D(m_dMergeMid, midPreOut, size_t(S) * m_merge.mlpDim * sizeof(uint16_t), m_gpu.stream);
        kSiluInplaceBF16(m_gpu.stream, m_dMergeMid, S * m_merge.mlpDim);
        gpuLinearBF16(m_gpu, m_dMergeMid, m_merge.downW, m_dMergeLogits, S, K, m_merge.mlpDim);
        kMergeSoftmaxBF16ToF32(m_gpu.stream, m_dMergeLogits, nullptr, wOut, 1, S, K, K, m_merge.smooth);
    };

    // ── Exact Forward + Full Checkpointed Multi-Lap BPTT Microstep ────────────
    auto runMicrostep = [&](const std::vector<int32_t> &xIds,
                            const std::vector<int32_t> &ticksVec,
                            const std::vector<int32_t> &validVec,
                            const std::vector<int32_t> &yIds,
                            int activePasses,
                            int soloReaderStrand, // -1 = learned StrandMerge; >=0 = fixed one-hot solo merge for multi-self!
                            bool runBackward,
                            double &outLoss,
                            float lossScale = 1.0f) {
        size_t ksBytes = size_t(K) * S * D * sizeof(uint16_t);
        size_t sBytes  = size_t(S) * D * sizeof(uint16_t);

        gpuMemcpyH2D(m_dIds, xIds.data(), size_t(K) * S * sizeof(int32_t), m_gpu.stream);
        gpuMemcpyH2D(m_dTicks, ticksVec.data(), size_t(K) * S * sizeof(int32_t), m_gpu.stream);
        gpuMemcpyH2D(ws.dValidKS, validVec.data(), size_t(K) * S * sizeof(int32_t), m_gpu.stream);
        for (int r = 0; r < K; ++r) {
            gpuMemcpyH2D(m_dLinkTicksCache + size_t(r) * m_kvMaxSeq, ticksVec.data() + size_t(r) * S, S * sizeof(int32_t), m_gpu.stream);
            gpuMemcpyH2D(m_dLinkValidCache + size_t(r) * m_kvMaxSeq, validVec.data() + size_t(r) * S, S * sizeof(int32_t), m_gpu.stream);
        }
        gpuMemcpyH2D(ws.dTargets, yIds.data(), size_t(S) * sizeof(int32_t), m_gpu.stream);

        const uint16_t *bridgeW = params[pIdx["torus.v2.bridge_norm"]].paramBF16;
        const uint16_t *passEmb = params[pIdx["torus.v2.pass_embed"]].paramBF16;
        const uint16_t *outA    = params[pIdx["torus.v2.out_A"]].paramBF16;
        const uint16_t *outB    = params[pIdx["torus.v2.out_B"]].paramBF16;

        // ── 1. Forward Pass (recording lightweight boundary checkpoints ONLY!) ──
        kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, K * S, D);
        int nCommitted = 0;
        int B_cur = K;
        bool inStrands = true;
        int nCommBandEntry = 0;
        int cSlotModeA = 3;
        int savedNCommModeB = 4;
        bool hasBlock2ModeB = false;

        for (const auto &br : blockRanges) {
            int bStart = br.first, bEnd = br.second;

            // Mode B ("torus") v2 vertical looping right before L30!
            if (!isAblation1P && mode == "torus" && activePasses >= 2 && inStrands && bStart == loopEnd) {
                for (int c = nCommBandEntry; c < nCommitted; ++c) gpuMemcpyD2D(m_dSavedCommitted[c], m_dCommitted[c], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, ksBytes, m_gpu.stream);
                savedNCommModeB = nCommitted;
                hasBlock2ModeB = (savedNCommModeB > nCommBandEntry + 1);
                if (hasBlock2ModeB) gpuMemcpyD2D(m_dTorusPrevBlock2, m_dCommitted[savedNCommModeB - 1], ksBytes, m_gpu.stream);

                for (int p = 1; p < activePasses; ++p) {
                    gpuMemcpyD2D(ws.lapHPrev[p], m_dTorusPrevPartial, ksBytes, m_gpu.stream);
                    if (hasBlock2ModeB) gpuMemcpyD2D(ws.lapBlock2Prev[p], m_dTorusPrevBlock2, ksBytes, m_gpu.stream);

                    std::vector<float> phi, sig, alpha;
                    prepLapPhase(p, activePasses, phi, sig, alpha);

                    if (hasBlock2ModeB) gpuMemcpyD2D(m_dCommitted[savedNCommModeB - 1], m_dTorusPrevBlock2, ksBytes, m_gpu.stream);
                    kSumStackBF16(m_gpu.stream, m_dCommitted, savedNCommModeB, m_dTorusPrevPartial, m_dStateSum, K * S * D);
                    runMergeMLP(m_dStateSum, m_dMergeZ, m_dMergeMid, m_dMergeW);
                    kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dStateSum, m_dTorusMerged, 1, K, S, D);
                    kBroadcastMergedToStrandsBF16(m_gpu.stream, m_dTorusMerged, m_dPartial2, 1, K, S, D);
                    kRmsScaleMatchV2BF16(m_gpu.stream, m_dPartial2, m_dTorusEntry, bridgeW, passEmb, m_dTorusPhaseVec,
                                         m_dPartial, 1, K, S, D, eps);

                    nCommitted = nCommBandEntry;
                    for (const auto &tbr : blockRanges) {
                        int tbS = tbr.first, tbE = tbr.second;
                        if (tbS < loopStart || tbS >= loopEnd) continue;
                        if (tbS == m_cfg.strandBandStart && m_strandEmbed) {
                            kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, 1, K, S, D, 1.0f);
                        }
                        const auto &Lb = m_layers[tbS];
                        kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                         Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, m_dH, K * S, D, rEnergy, eSteps, eps);
                        gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, ksBytes, m_gpu.stream);
                        nCommitted++;
                        gpuMemsetZero(m_dPartial, ksBytes, m_gpu.stream);
                        for (int i = tbS; i < tbE; ++i) {
                            if (i != tbS && m_links.count(i - 1)) runSingleLink(i - 1, true, m_dCommitted, nCommitted, m_dPartial, false);
                            runSingleLayer(i, K, true, true, m_dCommitted, nCommitted, m_dPartial, i == tbS, m_dH, false);
                        }
                        if (m_links.count(tbE - 1)) runSingleLink(tbE - 1, true, m_dCommitted, nCommitted, m_dPartial, false);
                    }
                    if (hasBlock2ModeB) {
                        kLeakyBlendBF16(m_gpu.stream, m_dTorusPrevBlock2, m_dCommitted[savedNCommModeB - 1],
                                        m_dTorusAlpha, m_dTorusPrevBlock2, 1, K, S, D);
                    }
                    for (int c = nCommBandEntry; c < savedNCommModeB; ++c) {
                        gpuMemcpyD2D(m_dCommitted[c], m_dSavedCommitted[c], ksBytes, m_gpu.stream);
                    }
                    if (hasBlock2ModeB) gpuMemcpyD2D(m_dCommitted[savedNCommModeB - 1], m_dTorusPrevBlock2, ksBytes, m_gpu.stream);
                    nCommitted = savedNCommModeB;
                    gpuMemcpyD2D(m_dTorusTarget, m_dPartial, ksBytes, m_gpu.stream);
                    loraFwd(outA, outB, outRank, D, D, m_dPartial, m_dTorusDeltaTmp, m_dTorusTarget, 1.0f);
                    kLeakyBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dTorusTarget, m_dTorusAlpha, m_dTorusPrevPartial, 1, K, S, D);
                }
                gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, ksBytes, m_gpu.stream);
            }

            // L30 StrandMerge (learned or solo one-hot for multi-self episodes!)
            if (bStart == loopEnd && inStrands) {
                for (int c = 0; c < nCommitted; ++c) gpuMemcpyD2D(ws.preMergeCommitted[c], m_dCommitted[c], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(ws.preMergePartial, m_dPartial, ksBytes, m_gpu.stream);
                kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, ws.preMergeStateSum, K * S * D);

                if (soloReaderStrand >= 0) {
                    std::vector<float> wSolo(size_t(S) * K, 0.0f);
                    for (int s = 0; s < S; ++s) wSolo[size_t(s) * K + soloReaderStrand] = 1.0f;
                    gpuMemcpyH2D(m_dMergeW, wSolo.data(), wSolo.size() * sizeof(float), m_gpu.stream);
                } else {
                    runMergeMLP(ws.preMergeStateSum, ws.preMergeZ, ws.preMergeMidPre, m_dMergeW);
                }

                for (int c = 0; c < nCommitted; ++c) {
                    kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dCommitted[c], m_dPartial2, 1, K, S, D);
                    gpuMemcpyD2D(m_dCommitted[c], m_dPartial2, sBytes, m_gpu.stream);
                    gpuMemcpyD2D(ws.topCommitted[c], m_dPartial2, sBytes, m_gpu.stream);
                }
                kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dPartial, m_dPartial2, 1, K, S, D);
                gpuMemcpyD2D(m_dPartial, m_dPartial2, sBytes, m_gpu.stream);
                B_cur = 1;
                inStrands = false;
            }

            if (bStart == m_cfg.strandBandStart && inStrands) {
                if (mode == "torus") {
                    gpuMemcpyD2D(m_dTorusEntry, m_dPartial, ksBytes, m_gpu.stream);
                    nCommBandEntry = nCommitted;
                }
                if (m_strandEmbed) kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, 1, K, S, D, 1.0f);
            }

            if (nCommitted == 0) {
                gpuMemcpyD2D(m_dH, m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
            } else {
                const auto &Lb = m_layers[bStart];
                kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                 Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, m_dH, B_cur * S, D, rEnergy, eSteps, eps);
            }
            gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
            if (!inStrands) gpuMemcpyD2D(ws.topCommitted[nCommitted], m_dPartial, sBytes, m_gpu.stream);
            nCommitted++;
            gpuMemsetZero(m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);

            bool saveAblBand = (isAblation1P && inStrands && bStart == loopStart && bEnd == loopEnd);
            for (int i = bStart; i < bEnd; ++i) {
                if (inStrands && i != bStart && m_links.count(i - 1)) {
                    if (saveAblBand && ws.bandLinkPartIn.count(i - 1)) {
                        gpuMemcpyD2D(ws.bandLinkPartIn[i - 1], m_dPartial, ksBytes, m_gpu.stream);
                    }
                    runSingleLink(i - 1, saveAblBand, m_dCommitted, nCommitted, m_dPartial, false);
                }
                if (!inStrands && i >= loopEnd) {
                    gpuMemcpyD2D(ws.topLayerPartIn[i], m_dPartial, sBytes, m_gpu.stream);
                }
                if (saveAblBand) {
                    gpuMemcpyD2D(ws.bandLayerPartIn[i], m_dPartial, ksBytes, m_gpu.stream);
                }
                runSingleLayer(i, B_cur, inStrands, saveAblBand, m_dCommitted, nCommitted, m_dPartial, i == bStart, m_dH, false);
            }
            if (inStrands && m_links.count(bEnd - 1)) {
                if (saveAblBand && ws.bandLinkPartIn.count(bEnd - 1)) {
                    gpuMemcpyD2D(ws.bandLinkPartIn[bEnd - 1], m_dPartial, ksBytes, m_gpu.stream);
                }
                runSingleLink(bEnd - 1, saveAblBand, m_dCommitted, nCommitted, m_dPartial, false);
            }

            if (saveAblBand) {
                gpuMemcpyD2D(ws.lapDelta, m_dPartial, ksBytes, m_gpu.stream);
                loraFwd(outA, outB, outRank, D, D, ws.lapDelta, ws.lapOutMid, m_dPartial, 1.0f);
            }

            // Mode A ("strand") v2 vertical looping right after Block 3 (L18..29)!
            if (!isAblation1P && mode == "strand" && activePasses >= 2 && inStrands && bStart == loopStart && bEnd == loopEnd) {
                cSlotModeA = nCommitted - 1;
                gpuMemcpyD2D(m_dSavedCommitted[cSlotModeA], m_dCommitted[cSlotModeA], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, ksBytes, m_gpu.stream);

                for (int p = 1; p < activePasses; ++p) {
                    gpuMemcpyD2D(ws.lapHPrev[p], m_dTorusPrevPartial, ksBytes, m_gpu.stream);
                    std::vector<float> phi, sig, alpha;
                    prepLapPhase(p, activePasses, phi, sig, alpha);

                    // Clean AttnRes re-entry (band delta ONLY: L10..17 + h^(p-1))
                    kAddTwoBF16(m_gpu.stream, m_dSavedCommitted[cSlotModeA], m_dTorusPrevPartial, m_dStateSum, K * S * D);
                    kRmsScaleMatchV2BF16(m_gpu.stream, m_dStateSum, m_dSavedCommitted[cSlotModeA],
                                         bridgeW, passEmb, m_dTorusPhaseVec, m_dTorusReentry, 1, K, S, D, eps);

                    // Clean L18 boundary route BEFORE commit/zero (NO phantom zero source!)
                    const auto &Lb = m_layers[bStart];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, cSlotModeA, m_dTorusReentry,
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, m_dH, K * S, D, rEnergy, eSteps, eps);
                    gpuMemcpyD2D(m_dCommitted[cSlotModeA], m_dTorusReentry, ksBytes, m_gpu.stream);
                    gpuMemsetZero(m_dPartial, ksBytes, m_gpu.stream);

                    for (int i = bStart; i < bEnd; ++i) {
                        if (i != bStart && m_links.count(i - 1)) runSingleLink(i - 1, true, m_dCommitted, nCommitted, m_dPartial, false);
                        runSingleLayer(i, K, true, true, m_dCommitted, nCommitted, m_dPartial, i == bStart, m_dH, false);
                    }
                    if (m_links.count(bEnd - 1)) runSingleLink(bEnd - 1, true, m_dCommitted, nCommitted, m_dPartial, false);

                    gpuMemcpyD2D(m_dCommitted[cSlotModeA], m_dSavedCommitted[cSlotModeA], ksBytes, m_gpu.stream);
                    gpuMemcpyD2D(m_dTorusTarget, m_dPartial, ksBytes, m_gpu.stream);
                    loraFwd(outA, outB, outRank, D, D, m_dPartial, m_dTorusDeltaTmp, m_dTorusTarget, 1.0f);
                    kLeakyBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dTorusTarget, m_dTorusAlpha, m_dTorusPrevPartial, 1, K, S, D);
                }
                gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, ksBytes, m_gpu.stream);
            }
        }

        // Final route + RMSNorm + LM Head + Cross-Entropy Fwd/Bwd
        gpuMemcpyD2D(ws.finalPartial, m_dPartial, sBytes, m_gpu.stream);
        kEnergyRouteBF16(m_gpu.stream, ws.topCommitted, nCommitted, ws.finalPartial,
                         m_finalResQw, m_finalResWU, m_finalResSigma, ws.finalHIn, S, D, rEnergy, eSteps, eps);
        kRmsNormBF16(m_gpu.stream, ws.finalHIn, m_finalNormW, m_dNorm, S, D, eps);
        gpuLinearBF16ToF32(m_gpu, m_dNorm, m_embedW, ws.dTrainLogit, S, V, D);
        kCrossEntropyFwdBwd(m_gpu.stream, ws.dTrainLogit, ws.dTargets, ws.dDLogits, ws.dLossSum, ws.dValidCnt, S, V);

        float lossHost = 0.0f;
        int32_t vcHost = 1;
        gpuMemcpyD2H(&lossHost, ws.dLossSum, sizeof(float), m_gpu.stream);
        gpuMemcpyD2H(&vcHost, ws.dValidCnt, sizeof(int32_t), m_gpu.stream);
        gpuSync(m_gpu.stream);
        outLoss = (vcHost > 0) ? (double(lossHost) / double(vcHost)) : 0.0;
        if (!runBackward) return;

        // ── 2. Exact Backward: LM Head -> Final Norm -> Final AttnRes -> L39..L30 ──
        for (int c = 0; c < 8; ++c) gpuMemsetZero(ws.dCommF32[c], size_t(K) * S * D * sizeof(float), m_gpu.stream);
        gpuMemsetZero(ws.dPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);

        gpuGemmBF16(m_gpu, false, false, ws.dDLogits, m_embedW, ws.dTmp1, S, D, V, lossScale, 0.0f);
        kRmsNormBwdBF16(m_gpu.stream, ws.finalHIn, m_finalNormW, ws.dTmp1, ws.dTmp2, nullptr, S, D, eps);
        kEnergyRouteBwdBF16(m_gpu.stream, ws.topCommitted, nCommitted, ws.finalPartial,
                            m_finalResQw, m_finalResWU, m_finalResSigma, ws.dTmp2,
                            ws.dCommF32, ws.dPartF32, S, D, rEnergy, eSteps, eps);

        // Walk backward over top blocks (Block 5: L36..39, Block 4: L30..35)
        int curTopComm = nCommitted;
        for (int bi = int(blockRanges.size()) - 1; bi >= 0; --bi) {
            int bStart = blockRanges[bi].first, bEnd = blockRanges[bi].second;
            if (bStart < loopEnd) break;
            for (int i = bEnd - 1; i >= bStart; --i) {
                bool isBnd = (i == bStart);
                // Recompute single layer i into workspace
                gpuMemcpyD2D(m_dPartial, ws.topLayerPartIn[i], sBytes, m_gpu.stream);
                if (isBnd) {
                    const auto &Lb = m_layers[i];
                    kEnergyRouteBF16(m_gpu.stream, ws.topCommitted, curTopComm - 1, ws.topCommitted[curTopComm - 1],
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, ws.wHAttn, S, D, rEnergy, eSteps, eps);
                }
                runSingleLayer(i, 1, false, false, ws.topCommitted, curTopComm, m_dPartial, isBnd, ws.wHAttn, true);

                if (isBnd) {
                    // Boundary: L36/L30 MLP + Attn route BOTH accumulate into ws.dCommF32[curTopComm - 1],
                    // which is then handed off to become the previous block's ws.dPartF32!
                    backwardSingleLayer(i, 1, false, false, ws.topCommitted, curTopComm, ws.topLayerPartIn[i],
                                        ws.dCommF32, ws.dPartF32, true,
                                        ws.topCommitted, curTopComm - 1, ws.topCommitted[curTopComm - 1],
                                        ws.dCommF32, ws.dCommF32[curTopComm - 1]);
                    gpuMemcpyD2D(ws.dPartF32, ws.dCommF32[curTopComm - 1], size_t(S) * D * sizeof(float), m_gpu.stream);
                    gpuMemsetZero(ws.dCommF32[curTopComm - 1], size_t(S) * D * sizeof(float), m_gpu.stream);
                    curTopComm--;
                } else {
                    backwardSingleLayer(i, 1, false, false, ws.topCommitted, curTopComm, ws.topLayerPartIn[i],
                                        ws.dCommF32, ws.dPartF32, false,
                                        nullptr, 0, nullptr, nullptr, nullptr);
                }
            }
        }
        // Now curTopComm == pre-merge nCommitted (= 4), ws.dCommF32[0..3] and ws.dPartF32 hold exact [S, D] grads post-StrandMerge!

        // ── 3. Exact Backward Through L30 StrandMerge (including Merge MLP!) ──
        for (int c = 0; c < curTopComm; ++c) gpuMemsetZero(ws.dBandCommF32[c], size_t(K) * S * D * sizeof(float), m_gpu.stream);
        gpuMemsetZero(ws.dPrevPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
        gpuMemsetZero(ws.dMergeWF32, size_t(S) * K * sizeof(float), m_gpu.stream);

        for (int c = 0; c < curTopComm; ++c) {
            kStrandCombineBwdInputF32(m_gpu.stream, m_dMergeW, ws.dCommF32[c], ws.dBandCommF32[c], 1, K, S, D);
            if (soloReaderStrand < 0) kStrandCombineBwdWF32(m_gpu.stream, ws.dCommF32[c], ws.preMergeCommitted[c], ws.dMergeWF32, 1, K, S, D);
        }
        kStrandCombineBwdInputF32(m_gpu.stream, m_dMergeW, ws.dPartF32, ws.dPrevPartF32, 1, K, S, D);
        if (soloReaderStrand < 0) {
            kStrandCombineBwdWF32(m_gpu.stream, ws.dPartF32, ws.preMergePartial, ws.dMergeWF32, 1, K, S, D);
            kMergeSoftmaxBwd(m_gpu.stream, m_dMergeW, ws.dMergeWF32, ws.dMergeLogitGrad, 1, S, K, m_merge.smooth);
            gpuGemmBF16(m_gpu, false, false, ws.dMergeLogitGrad, m_merge.downW, ws.dMergeMidGrad, S, m_merge.mlpDim, K, 1.0f, 0.0f);
            kSiluBwdBF16(m_gpu.stream, ws.preMergeMidPre, ws.dMergeMidGrad, ws.dMergeMidGrad, S * m_merge.mlpDim);
            gpuGemmBF16(m_gpu, false, false, ws.dMergeMidGrad, m_merge.upW, ws.dMergeZGrad, S, K * D, m_merge.mlpDim, 1.0f, 0.0f);
            gpuMemsetZero(ws.dStateF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
            kMergePackNormBwdBF16(m_gpu.stream, ws.preMergeStateSum, ws.dMergeZGrad, ws.dStateF32, 1, K, S, D, 1e-6f);
            for (int c = 0; c < curTopComm; ++c) kAddF32Inplace(m_gpu.stream, ws.dBandCommF32[c], ws.dStateF32, K * S * D, 1.0f);
            kAddF32Inplace(m_gpu.stream, ws.dPrevPartF32, ws.dStateF32, K * S * D, 1.0f);
        }
        // ws.dPrevPartF32 = exact dL/dh^(N-1); ws.dBandCommF32[3] = exact dL/d(committed[3])!

        // ── 4A. Matched-Parameter 1-Pass Ablation Exact Backward ──────────────
        if (isAblation1P) {
            // Restore pre-merge committed[0..3]
            for (int c = 0; c < curTopComm; ++c) gpuMemcpyD2D(m_dCommitted[c], ws.preMergeCommitted[c], ksBytes, m_gpu.stream);
            gpuMemcpyD2D(ws.dBandPartF32, ws.dPrevPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
            kF32ToBF16(m_gpu.stream, ws.dPrevPartF32, ws.dTmp4, K * S * D);
            loraBwdFull(outA, outB, params[pIdx["torus.v2.out_A"]].gradF32, params[pIdx["torus.v2.out_B"]].gradF32,
                        outRank, D, D, ws.lapDelta, ws.lapOutMid, ws.dTmp4, ws.dTmp1, 0.0f);
            kAddBF16ToF32(m_gpu.stream, ws.dBandPartF32, ws.dTmp1, K * S * D, 1.0f);

            for (int i = loopEnd - 1; i >= loopStart; --i) {
                if (m_links.count(i)) {
                    backwardSingleLink(i, true, m_dCommitted, curTopComm, ws.bandLinkPartIn[i], ws.dBandCommF32, ws.dBandPartF32);
                }
                bool isBnd = (i == loopStart);
                gpuMemcpyD2D(m_dPartial, ws.bandLayerPartIn[i], ksBytes, m_gpu.stream);
                if (isBnd) {
                    const auto &Lb = m_layers[i];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, curTopComm - 1, m_dCommitted[curTopComm - 1],
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, ws.wHAttn, K * S, D, rEnergy, eSteps, eps);
                }
                runSingleLayer(i, K, true, true, m_dCommitted, curTopComm, m_dPartial, isBnd, ws.wHAttn, true);
                backwardSingleLayer(i, K, true, true, m_dCommitted, curTopComm, ws.bandLayerPartIn[i],
                                    ws.dBandCommF32, ws.dBandPartF32, isBnd,
                                    m_dCommitted, curTopComm - 1, m_dCommitted[curTopComm - 1],
                                    ws.dBandCommF32, ws.dBandCommF32[curTopComm - 1]);
            }
            return;
        }

        // ── 4B. Mode A ("strand") Exact Checkpointed Multi-Lap BPTT (p = N-1 .. 1) ─
        if (mode == "strand" && activePasses >= 2) {
            // Restore committed[0..cSlotModeA] from pre-merge snapshot (committed[cSlotModeA] == savedC!)
            for (int c = 0; c <= cSlotModeA; ++c) {
                gpuMemcpyD2D(m_dCommitted[c], ws.preMergeCommitted[c], ksBytes, m_gpu.stream);
            }
            gpuMemcpyD2D(m_dSavedCommitted[cSlotModeA], ws.preMergeCommitted[cSlotModeA], ksBytes, m_gpu.stream);

            for (int p = activePasses - 1; p >= 1; --p) {
                std::vector<float> phi, sig, alpha;
                prepLapPhase(p, activePasses, phi, sig, alpha);

                // Recompute forward of lap p recording ONLY per-layer entry snapshots
                kAddTwoBF16(m_gpu.stream, m_dSavedCommitted[cSlotModeA], ws.lapHPrev[p], ws.lapReentrySrc, K * S * D);
                kRmsScaleMatchV2BF16(m_gpu.stream, ws.lapReentrySrc, m_dSavedCommitted[cSlotModeA],
                                     bridgeW, passEmb, m_dTorusPhaseVec, ws.lapReentryOut, 1, K, S, D, eps);

                const auto &Lb = m_layers[loopStart];
                kEnergyRouteBF16(m_gpu.stream, m_dCommitted, cSlotModeA, ws.lapReentryOut,
                                 Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, m_dH, K * S, D, rEnergy, eSteps, eps);
                gpuMemcpyD2D(m_dCommitted[cSlotModeA], ws.lapReentryOut, ksBytes, m_gpu.stream);
                gpuMemsetZero(m_dPartial, ksBytes, m_gpu.stream);

                for (int i = loopStart; i < loopEnd; ++i) {
                    if (i != loopStart && m_links.count(i - 1)) {
                        gpuMemcpyD2D(ws.bandLinkPartIn[i - 1], m_dPartial, ksBytes, m_gpu.stream);
                        runSingleLink(i - 1, true, m_dCommitted, cSlotModeA + 1, m_dPartial, false);
                    }
                    gpuMemcpyD2D(ws.bandLayerPartIn[i], m_dPartial, ksBytes, m_gpu.stream);
                    runSingleLayer(i, K, true, true, m_dCommitted, cSlotModeA + 1, m_dPartial, i == loopStart, m_dH, false);
                }
                if (m_links.count(loopEnd - 1)) {
                    gpuMemcpyD2D(ws.bandLinkPartIn[loopEnd - 1], m_dPartial, ksBytes, m_gpu.stream);
                    runSingleLink(loopEnd - 1, true, m_dCommitted, cSlotModeA + 1, m_dPartial, false);
                }

                // Output bridge intermediates for lap p
                gpuMemcpyD2D(ws.lapDelta, m_dPartial, ksBytes, m_gpu.stream);
                gpuMemcpyD2D(ws.lapTarget, m_dPartial, ksBytes, m_gpu.stream);
                loraFwd(outA, outB, outRank, D, D, ws.lapDelta, ws.lapOutMid, ws.lapTarget, 1.0f);

                // Backward of Contractive Leaky Integrator
                gpuMemsetZero(ws.dNextPrevPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
                gpuMemsetZero(ws.dAlphaF32, size_t(K) * sizeof(float), m_gpu.stream);
                kLeakyBlendBwdBF16(m_gpu.stream, ws.lapHPrev[p], ws.lapTarget, ws.dPrevPartF32, m_dTorusAlpha,
                                   ws.dNextPrevPartF32, ws.dTmp4, ws.dAlphaF32, 1, K, S, D);

                // Chain rule dAlpha -> gate_base & gate_phase (exact!)
                std::vector<float> dAlphaHost(K);
                gpuMemcpyD2H(dAlphaHost.data(), ws.dAlphaF32, size_t(K) * sizeof(float), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> dGateBaseAdd(K, 0.0f), dGatePhaseAdd(size_t(K) * phaseDim, 0.0f);
                for (int k = 0; k < K; ++k) {
                    float dLogit = dAlphaHost[k] * alpha[k] * (1.0f - sig[k]);
                    dGateBaseAdd[k] = dLogit;
                    for (int m = 0; m < phaseDim; ++m) dGatePhaseAdd[size_t(k) * phaseDim + m] = dLogit * phi[m];
                }
                gpuMemcpyH2D(ws.dAlphaF32, dGateBaseAdd.data(), size_t(K) * sizeof(float), m_gpu.stream);
                kAddF32Inplace(m_gpu.stream, params[pIdx["torus.v2.gate_base"]].gradF32, ws.dAlphaF32, K, 1.0f);
                gpuMemcpyH2D(ws.dMergeWF32, dGatePhaseAdd.data(), size_t(K) * phaseDim * sizeof(float), m_gpu.stream);
                kAddF32Inplace(m_gpu.stream, params[pIdx["torus.v2.gate_phase"]].gradF32, ws.dMergeWF32, K * phaseDim, 1.0f);
                gpuSync(m_gpu.stream);

                // Backward of Per-Strand Output Bridge (ws.dTmp4 = dTargetBF16!)
                kBF16ToF32(m_gpu.stream, ws.dTmp4, ws.dBandPartF32, K * S * D);
                loraBwdFull(outA, outB, params[pIdx["torus.v2.out_A"]].gradF32, params[pIdx["torus.v2.out_B"]].gradF32,
                            outRank, D, D, ws.lapDelta, ws.lapOutMid, ws.dTmp4, ws.dTmp1, 0.0f);
                kAddBF16ToF32(m_gpu.stream, ws.dBandPartF32, ws.dTmp1, K * S * D, 1.0f);

                // Exact backward through L29..L18 + 4 StrandLinks (committed[cSlotModeA] == lapReentryOut!)
                for (int c = 0; c <= cSlotModeA; ++c) gpuMemsetZero(ws.dBandCommF32[c], size_t(K) * S * D * sizeof(float), m_gpu.stream);
                for (int i = loopEnd - 1; i >= loopStart; --i) {
                    if (m_links.count(i)) {
                        backwardSingleLink(i, true, m_dCommitted, cSlotModeA + 1, ws.bandLinkPartIn[i], ws.dBandCommF32, ws.dBandPartF32);
                    }
                    bool isBnd = (i == loopStart);
                    gpuMemcpyD2D(m_dPartial, ws.bandLayerPartIn[i], ksBytes, m_gpu.stream);
                    if (isBnd) {
                        kEnergyRouteBF16(m_gpu.stream, m_dCommitted, cSlotModeA, ws.lapReentryOut,
                                         Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, ws.wHAttn, K * S, D, rEnergy, eSteps, eps);
                    }
                    runSingleLayer(i, K, true, true, m_dCommitted, cSlotModeA + 1, m_dPartial, isBnd, ws.wHAttn, true);
                    backwardSingleLayer(i, K, true, true, m_dCommitted, cSlotModeA + 1, ws.bandLayerPartIn[i],
                                        ws.dBandCommF32, ws.dBandPartF32, isBnd,
                                        m_dCommitted, cSlotModeA, ws.lapReentryOut,
                                        ws.dBandCommF32, ws.dBandCommF32[cSlotModeA]);
                }

                // Exact backward through Re-entry Bridge -> accumulates directly into dNextPrevPartF32!
                gpuMemsetZero(ws.dPhaseVecF32, size_t(D) * sizeof(float), m_gpu.stream);
                kRmsScaleMatchV2BwdBF16(m_gpu.stream, ws.lapReentrySrc, m_dSavedCommitted[cSlotModeA], bridgeW,
                                        ws.dBandCommF32[cSlotModeA],
                                        ws.dNextPrevPartF32,
                                        params[pIdx["torus.v2.bridge_norm"]].gradF32,
                                        params[pIdx["torus.v2.pass_embed"]].gradF32,
                                        ws.dPhaseVecF32,
                                        1, K, S, D, eps);

                // Project dPhaseVecF32[D] -> phase_proj.gradF32[D, phaseDim] += dPhaseVec[d] * phi[m]
                std::vector<float> dPVHost(D);
                gpuMemcpyD2H(dPVHost.data(), ws.dPhaseVecF32, size_t(D) * sizeof(float), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> dPPAdd(size_t(D) * phaseDim);
                for (int d = 0; d < D; ++d) {
                    for (int m = 0; m < phaseDim; ++m) dPPAdd[size_t(d) * phaseDim + m] = dPVHost[d] * phi[m];
                }
                gpuMemcpyH2D(ws.dStateF32, dPPAdd.data(), dPPAdd.size() * sizeof(float), m_gpu.stream);
                kAddF32Inplace(m_gpu.stream, params[pIdx["torus.v2.phase_proj"]].gradF32, ws.dStateF32, D * phaseDim, 1.0f);
                gpuSync(m_gpu.stream);

                // Restore committed[cSlotModeA] and hand off exact BPTT gradient to lap p-1!
                gpuMemcpyD2D(m_dCommitted[cSlotModeA], m_dSavedCommitted[cSlotModeA], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(ws.dPrevPartF32, ws.dNextPrevPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
            }
        }

        // ── 4C. Mode B ("torus") Exact Checkpointed Multi-Lap BPTT (p = N-1 .. 1) ─
        if (mode == "torus" && activePasses >= 2) {
            for (int c = 0; c < savedNCommModeB; ++c) {
                gpuMemcpyD2D(m_dCommitted[c], ws.preMergeCommitted[c], ksBytes, m_gpu.stream);
            }
            if (hasBlock2ModeB) {
                gpuMemcpyD2D(ws.dPrevBlock2F32, ws.dBandCommF32[savedNCommModeB - 1], size_t(K) * S * D * sizeof(float), m_gpu.stream);
            }

            for (int p = activePasses - 1; p >= 1; --p) {
                std::vector<float> phi, sig, alpha;
                prepLapPhase(p, activePasses, phi, sig, alpha);

                // Recompute consensus re-entry of lap p
                for (int c = nCommBandEntry; c < savedNCommModeB; ++c) gpuMemcpyD2D(m_dCommitted[c], m_dSavedCommitted[c], ksBytes, m_gpu.stream);
                if (hasBlock2ModeB) gpuMemcpyD2D(m_dCommitted[savedNCommModeB - 1], ws.lapBlock2Prev[p], ksBytes, m_gpu.stream);
                kSumStackBF16(m_gpu.stream, m_dCommitted, savedNCommModeB, ws.lapHPrev[p], ws.modeBMergeState, K * S * D);
                runMergeMLP(ws.modeBMergeState, ws.modeBMergeZ, ws.modeBMergeMidPre, ws.modeBMergeW);
                kStrandCombineBF16(m_gpu.stream, ws.modeBMergeW, ws.modeBMergeState, ws.modeBMerged, 1, K, S, D);
                kBroadcastMergedToStrandsBF16(m_gpu.stream, ws.modeBMerged, ws.lapReentrySrc, 1, K, S, D);
                kRmsScaleMatchV2BF16(m_gpu.stream, ws.lapReentrySrc, m_dTorusEntry, bridgeW, passEmb, m_dTorusPhaseVec,
                                     ws.lapReentryOut, 1, K, S, D, eps);

                // Recompute forward of Block 2 (L10..17) & Block 3 (L18..29) saving per-layer entry snapshots
                gpuMemcpyD2D(m_dPartial, ws.lapReentryOut, ksBytes, m_gpu.stream);
                int nCommLap = nCommBandEntry;
                for (const auto &tbr : blockRanges) {
                    int tbS = tbr.first, tbE = tbr.second;
                    if (tbS < loopStart || tbS >= loopEnd) continue;
                    if (tbS == m_cfg.strandBandStart && m_strandEmbed) {
                        kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, 1, K, S, D, 1.0f);
                    }
                    const auto &Lb = m_layers[tbS];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommLap, m_dPartial,
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, m_dH, K * S, D, rEnergy, eSteps, eps);
                    gpuMemcpyD2D(m_dCommitted[nCommLap], m_dPartial, ksBytes, m_gpu.stream);
                    nCommLap++;
                    gpuMemsetZero(m_dPartial, ksBytes, m_gpu.stream);
                    for (int i = tbS; i < tbE; ++i) {
                        if (i != tbS && m_links.count(i - 1)) {
                            gpuMemcpyD2D(ws.bandLinkPartIn[i - 1], m_dPartial, ksBytes, m_gpu.stream);
                            runSingleLink(i - 1, true, m_dCommitted, nCommLap, m_dPartial, false);
                        }
                        gpuMemcpyD2D(ws.bandLayerPartIn[i], m_dPartial, ksBytes, m_gpu.stream);
                        runSingleLayer(i, K, true, true, m_dCommitted, nCommLap, m_dPartial, i == tbS, m_dH, false);
                    }
                    if (m_links.count(tbE - 1)) {
                        gpuMemcpyD2D(ws.bandLinkPartIn[tbE - 1], m_dPartial, ksBytes, m_gpu.stream);
                        runSingleLink(tbE - 1, true, m_dCommitted, nCommLap, m_dPartial, false);
                    }
                }
                if (hasBlock2ModeB) gpuMemcpyD2D(ws.lapBlock2Out, m_dCommitted[savedNCommModeB - 1], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(ws.lapDelta, m_dPartial, ksBytes, m_gpu.stream);
                gpuMemcpyD2D(ws.lapTarget, m_dPartial, ksBytes, m_gpu.stream);
                loraFwd(outA, outB, outRank, D, D, ws.lapDelta, ws.lapOutMid, ws.lapTarget, 1.0f);

                // Backward of BOTH leaky integrators (Block 3 + Block 2!)
                gpuMemsetZero(ws.dNextPrevPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
                gpuMemsetZero(ws.dNextPrevBlock2F32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
                gpuMemsetZero(ws.dAlphaF32, size_t(K) * sizeof(float), m_gpu.stream);
                kLeakyBlendBwdBF16(m_gpu.stream, ws.lapHPrev[p], ws.lapTarget, ws.dPrevPartF32, m_dTorusAlpha,
                                   ws.dNextPrevPartF32, ws.dTmp4, ws.dAlphaF32, 1, K, S, D);

                // Output bridge backward -> ws.dBandPartF32
                kBF16ToF32(m_gpu.stream, ws.dTmp4, ws.dBandPartF32, K * S * D);
                loraBwdFull(outA, outB, params[pIdx["torus.v2.out_A"]].gradF32, params[pIdx["torus.v2.out_B"]].gradF32,
                            outRank, D, D, ws.lapDelta, ws.lapOutMid, ws.dTmp4, ws.dTmp1, 0.0f);
                kAddBF16ToF32(m_gpu.stream, ws.dBandPartF32, ws.dTmp1, K * S * D, 1.0f);

                for (int c = 0; c < savedNCommModeB; ++c) gpuMemsetZero(ws.dBandCommF32[c], size_t(K) * S * D * sizeof(float), m_gpu.stream);
                if (hasBlock2ModeB) {
                    kLeakyBlendBwdBF16(m_gpu.stream, ws.lapBlock2Prev[p], ws.lapBlock2Out, ws.dPrevBlock2F32, m_dTorusAlpha,
                                       ws.dNextPrevBlock2F32, ws.dTmp4, ws.dAlphaF32, 1, K, S, D);
                    kAddBF16ToF32(m_gpu.stream, ws.dBandCommF32[savedNCommModeB - 1], ws.dTmp4, K * S * D, 1.0f);
                }

                // Chain rule dAlpha -> gate_base & gate_phase
                std::vector<float> dAlphaHost(K);
                gpuMemcpyD2H(dAlphaHost.data(), ws.dAlphaF32, size_t(K) * sizeof(float), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> dGateBaseAdd(K, 0.0f), dGatePhaseAdd(size_t(K) * phaseDim, 0.0f);
                for (int k = 0; k < K; ++k) {
                    float dLogit = dAlphaHost[k] * alpha[k] * (1.0f - sig[k]);
                    dGateBaseAdd[k] = dLogit;
                    for (int m = 0; m < phaseDim; ++m) dGatePhaseAdd[size_t(k) * phaseDim + m] = dLogit * phi[m];
                }
                gpuMemcpyH2D(ws.dAlphaF32, dGateBaseAdd.data(), size_t(K) * sizeof(float), m_gpu.stream);
                kAddF32Inplace(m_gpu.stream, params[pIdx["torus.v2.gate_base"]].gradF32, ws.dAlphaF32, K, 1.0f);
                gpuMemcpyH2D(ws.dMergeWF32, dGatePhaseAdd.data(), size_t(K) * phaseDim * sizeof(float), m_gpu.stream);
                kAddF32Inplace(m_gpu.stream, params[pIdx["torus.v2.gate_phase"]].gradF32, ws.dMergeWF32, K * phaseDim, 1.0f);
                gpuSync(m_gpu.stream);

                // Walk backward across Block 3 (L29..18) then Block 2 (L17..10)
                int curBandComm = savedNCommModeB;
                for (int bi = int(blockRanges.size()) - 1; bi >= 0; --bi) {
                    int tbS = blockRanges[bi].first, tbE = blockRanges[bi].second;
                    if (tbS < loopStart || tbS >= loopEnd) continue;
                    for (int i = tbE - 1; i >= tbS; --i) {
                        if (m_links.count(i)) {
                            backwardSingleLink(i, true, m_dCommitted, curBandComm, ws.bandLinkPartIn[i], ws.dBandCommF32, ws.dBandPartF32);
                        }
                        bool isBnd = (i == tbS);
                        gpuMemcpyD2D(m_dPartial, ws.bandLayerPartIn[i], ksBytes, m_gpu.stream);
                        if (isBnd) {
                            const auto &Lb = m_layers[i];
                            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, curBandComm - 1, m_dCommitted[curBandComm - 1],
                                             Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma, ws.wHAttn, K * S, D, rEnergy, eSteps, eps);
                        }
                        runSingleLayer(i, K, true, true, m_dCommitted, curBandComm, m_dPartial, isBnd, ws.wHAttn, true);
                        if (isBnd) {
                            backwardSingleLayer(i, K, true, true, m_dCommitted, curBandComm, ws.bandLayerPartIn[i],
                                                ws.dBandCommF32, ws.dBandPartF32, true,
                                                m_dCommitted, curBandComm - 1, m_dCommitted[curBandComm - 1],
                                                ws.dBandCommF32, ws.dBandCommF32[curBandComm - 1]);
                            gpuMemcpyD2D(ws.dBandPartF32, ws.dBandCommF32[curBandComm - 1], size_t(K) * S * D * sizeof(float), m_gpu.stream);
                            gpuMemsetZero(ws.dBandCommF32[curBandComm - 1], size_t(K) * S * D * sizeof(float), m_gpu.stream);
                            curBandComm--;
                        } else {
                            backwardSingleLayer(i, K, true, true, m_dCommitted, curBandComm, ws.bandLayerPartIn[i],
                                                ws.dBandCommF32, ws.dBandPartF32, false,
                                                nullptr, 0, nullptr, nullptr, nullptr);
                        }
                    }
                }
                // ws.dBandPartF32 is now exact dL/d(lapReentryOut) at L10!
                gpuMemsetZero(ws.dPhaseVecF32, size_t(D) * sizeof(float), m_gpu.stream);
                gpuMemsetZero(ws.dStateF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
                kRmsScaleMatchV2BwdBF16(m_gpu.stream, ws.lapReentrySrc, m_dTorusEntry, bridgeW,
                                        ws.dBandPartF32, ws.dStateF32,
                                        params[pIdx["torus.v2.bridge_norm"]].gradF32,
                                        params[pIdx["torus.v2.pass_embed"]].gradF32,
                                        ws.dPhaseVecF32, 1, K, S, D, eps);

                std::vector<float> dPVHost(D);
                gpuMemcpyD2H(dPVHost.data(), ws.dPhaseVecF32, size_t(D) * sizeof(float), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> dPPAdd(size_t(D) * phaseDim);
                for (int d = 0; d < D; ++d)
                    for (int m = 0; m < phaseDim; ++m) dPPAdd[size_t(d) * phaseDim + m] = dPVHost[d] * phi[m];
                gpuMemcpyH2D(ws.dBandPartF32, dPPAdd.data(), dPPAdd.size() * sizeof(float), m_gpu.stream);
                kAddF32Inplace(m_gpu.stream, params[pIdx["torus.v2.phase_proj"]].gradF32, ws.dBandPartF32, D * phaseDim, 1.0f);
                gpuSync(m_gpu.stream);

                // Backward of broadcast 1->K (sum over k=0..K-1) + consensus StrandMerge into lap p-1!
                std::vector<float> hDS(size_t(K) * S * D);
                gpuMemcpyD2H(hDS.data(), ws.dStateF32, hDS.size() * sizeof(float), m_gpu.stream);
                gpuSync(m_gpu.stream);
                std::vector<float> hDM(size_t(S) * D, 0.0f);
                for (int k = 0; k < K; ++k)
                    for (size_t i = 0; i < size_t(S) * D; ++i) hDM[i] += hDS[size_t(k) * S * D + i];
                gpuMemcpyH2D(ws.dCommF32[0], hDM.data(), hDM.size() * sizeof(float), m_gpu.stream);
                gpuSync(m_gpu.stream);

                // Combine + Merge MLP backward -> d(modeBMergeState) -> adds to dNextPrevPartF32 and dNextPrevBlock2F32!
                gpuMemsetZero(ws.dStateF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
                gpuMemsetZero(ws.dMergeWF32, size_t(S) * K * sizeof(float), m_gpu.stream);
                kStrandCombineBwdInputF32(m_gpu.stream, ws.modeBMergeW, ws.dCommF32[0], ws.dStateF32, 1, K, S, D);
                kStrandCombineBwdWF32(m_gpu.stream, ws.dCommF32[0], ws.modeBMergeState, ws.dMergeWF32, 1, K, S, D);
                kMergeSoftmaxBwd(m_gpu.stream, ws.modeBMergeW, ws.dMergeWF32, ws.dMergeLogitGrad, 1, S, K, m_merge.smooth);
                gpuGemmBF16(m_gpu, false, false, ws.dMergeLogitGrad, m_merge.downW, ws.dMergeMidGrad, S, m_merge.mlpDim, K, 1.0f, 0.0f);
                kSiluBwdBF16(m_gpu.stream, ws.modeBMergeMidPre, ws.dMergeMidGrad, ws.dMergeMidGrad, S * m_merge.mlpDim);
                gpuGemmBF16(m_gpu, false, false, ws.dMergeMidGrad, m_merge.upW, ws.dMergeZGrad, S, K * D, m_merge.mlpDim, 1.0f, 0.0f);
                kMergePackNormBwdBF16(m_gpu.stream, ws.modeBMergeState, ws.dMergeZGrad, ws.dStateF32, 1, K, S, D, 1e-6f);

                kAddF32Inplace(m_gpu.stream, ws.dNextPrevPartF32, ws.dStateF32, K * S * D, 1.0f);
                if (hasBlock2ModeB) kAddF32Inplace(m_gpu.stream, ws.dNextPrevBlock2F32, ws.dStateF32, K * S * D, 1.0f);

                gpuMemcpyD2D(ws.dPrevPartF32, ws.dNextPrevPartF32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
                if (hasBlock2ModeB) gpuMemcpyD2D(ws.dPrevBlock2F32, ws.dNextPrevBlock2F32, size_t(K) * S * D * sizeof(float), m_gpu.stream);
            }
        }
    };

    // ── Built-In End-to-End 40L Multi-Lap BPTT Finite-Difference GradCheck ────
    if (tcfg.outputName == "__gradcheck__" || tcfg.outputName == "__gradcheck_ms__" || tcfg.outputName == "__gradcheck_1p__") {
        bool isMultiSelfGC = (tcfg.outputName == "__gradcheck_ms__");
        // Give non-zero random init to ALL B/phase/embed/gate_phase tensors so EVERY backward path is live!
        for (auto &tp : params) {
            if (tp.name == "torus.v2.gate_base") {
                std::vector<float> v(K);
                for (int k = 0; k < K; ++k) v[k] = -0.8f - 0.15f * float(k);
                gpuMemcpyH2D(tp.masterF32, v.data(), size_t(tp.numel) * 4, m_gpu.stream);
            } else if (tp.name == "torus.v2.gate_phase") {
                auto v = mkRand(tp.numel, 0.2f);
                gpuMemcpyH2D(tp.masterF32, v.data(), size_t(tp.numel) * 4, m_gpu.stream);
            } else if (tp.name != "torus.v2.bridge_norm" && tp.name.find("_A") == std::string::npos) {
                auto v = mkRand(tp.numel, 0.02f);
                gpuMemcpyH2D(tp.masterF32, v.data(), size_t(tp.numel) * 4, m_gpu.stream);
                if (tp.paramBF16) kF32ToBF16(m_gpu.stream, tp.masterF32, tp.paramBF16, tp.numel);
            }
            gpuMemsetZero(tp.gradF32, size_t(tp.numel) * 4, m_gpu.stream);
        }
        syncPhaseHost();

        std::vector<int32_t> xIds, tks, vld, yIds;
        int soloR = -1;
        if (isMultiSelfGC) {
            auto ep = sampleMultiSelfEpisode(m_tok, K, S, rng);
            xIds = ep.ids; tks = ep.ticks; vld = ep.valid; yIds = ep.targets; soloR = ep.readerStrand;
        } else {
            const auto &ck = trainChunks[0];
            for (int k = 0; k < K; ++k) xIds.insert(xIds.end(), ck.begin(), ck.begin() + S);
            tks.assign(size_t(K) * S, 0);
            vld.assign(size_t(K) * S, 1);
            yIds.assign(ck.begin() + 1, ck.begin() + S + 1);
        }

        double loss0 = 0.0, loss0b = 0.0;
        runMicrostep(xIds, tks, vld, yIds, maxPasses, soloR, true, loss0);
        runMicrostep(xIds, tks, vld, yIds, maxPasses, soloR, false, loss0b);

        std::vector<std::string> checkNames;
        if (isAblation1P) {
            checkNames = {
                "torus.v2.out_A",
                "torus.v2.out_B",
                "layers." + std::to_string(loopStart) + ".torus.v2.o_B",
                "layers." + std::to_string(loopStart) + ".torus.v2.down_B",
                "layers." + std::to_string(loopEnd - 1) + ".torus.v2.o_B",
                "layers." + std::to_string(loopEnd - 1) + ".torus.v2.down_B"
            };
        } else {
            checkNames = {
                "torus.v2.gate_base",
                "torus.v2.gate_phase",
                "torus.v2.phase_proj",
                "torus.v2.pass_embed",
                "torus.v2.bridge_norm",
                "torus.v2.out_A",
                "torus.v2.out_B",
                "layers." + std::to_string(loopStart) + ".torus.v2.o_B",
                "layers." + std::to_string(loopStart) + ".torus.v2.down_B",
                "layers." + std::to_string(loopEnd - 1) + ".torus.v2.o_B",
                "layers." + std::to_string(loopEnd - 1) + ".torus.v2.down_B"
            };
        }
        if (!linkRefs.empty()) {
            int firstLink = linkRefs.begin()->first;
            checkNames.push_back("strand_links." + std::to_string(firstLink) + ".torus.v2.q_A");
            checkNames.push_back("strand_links." + std::to_string(firstLink) + ".torus.v2.q_B");
        }

        bool gcOk = true;
        fprintf(stdout, "  --- End-to-End 40L BPTT [%s%s%s N=%d S=%d loss=%.5f detDiff=%.2e] ---\n",
                mode.c_str(), isMultiSelfGC ? "+multiself" : "", isAblation1P ? "+1p" : "",
                maxPasses, S, loss0, std::fabs(loss0 - loss0b));
        for (const auto &nm : checkNames) {
            int idx = -1;
            for (int j = 0; j < int(params.size()); ++j) if (params[j].name == nm) { idx = j; break; }
            if (idx < 0) continue;
            auto &tp = params[idx];
            std::vector<float> orig(tp.numel), grad(tp.numel);
            gpuMemcpyD2H(orig.data(), tp.masterF32, size_t(tp.numel) * 4, m_gpu.stream);
            gpuMemcpyD2H(grad.data(), tp.gradF32, size_t(tp.numel) * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);

            // Full dense gradient-aligned unit direction maximizes SNR = ||grad|| for a fixed L2 step!
            std::vector<float> dir(tp.numel, 0.0f);
            double gNormSq = 0.0;
            for (int j = 0; j < tp.numel; ++j) gNormSq += double(grad[j]) * double(grad[j]);
            double gNorm = std::sqrt(gNormSq);
            double dotA = 0.0;
            if (gNorm > 1e-12) {
                for (int j = 0; j < tp.numel; ++j) {
                    dir[j] = float(double(grad[j]) / gNorm);
                    dotA += double(grad[j]) * double(dir[j]);
                }
            }
            // Adaptive L2 step targeting |dL| ~= 0.05 (cleanly above 40L BF16 rounding floor, yet linear!)
            float maxEps = (tp.dtype == "F32") ? 0.45f : 0.75f;
            float fdEps = (dotA > 1e-5) ? std::clamp(float(0.025 / dotA), 0.08f, maxEps) : 0.25f;

            auto evalPert = [&](float sgn, float epsStep) {
                std::vector<float> pert(tp.numel);
                for (int j = 0; j < tp.numel; ++j) pert[j] = orig[j] + sgn * epsStep * dir[j];
                gpuMemcpyH2D(tp.masterF32, pert.data(), size_t(tp.numel) * 4, m_gpu.stream);
                if (tp.paramBF16) kF32ToBF16(m_gpu.stream, tp.masterF32, tp.paramBF16, tp.numel);
                syncPhaseHost();
                double lv = 0.0;
                runMicrostep(xIds, tks, vld, yIds, maxPasses, soloR, false, lv);
                return lv;
            };
            double lPlus = evalPert(+1.0f, fdEps);
            double lMinus = evalPert(-1.0f, fdEps);
            // Restore original param
            gpuMemcpyH2D(tp.masterF32, orig.data(), size_t(tp.numel) * 4, m_gpu.stream);
            if (tp.paramBF16) kF32ToBF16(m_gpu.stream, tp.masterF32, tp.paramBF16, tp.numel);
            syncPhaseHost();

            double num = (lPlus - lMinus) / (2.0 * double(fdEps));
            double denom = std::max({1e-5, std::fabs(dotA), std::fabs(num)});
            double rel = std::fabs(dotA - num) / denom;
            bool ok = (rel <= 0.12) && (dotA * num > 0.0 || std::fabs(dotA) < 1e-5);
            if (!ok) gcOk = false;
            fprintf(stdout, "  [%s] %-36s analytic=%+10.5f  numeric=%+10.5f  eps=%.2f dL=%+.5f  relErr=%.4f\n",
                    ok ? "PASS" : "FAIL", nm.c_str(), dotA, num, fdEps, lPlus - lMinus, rel);
            fflush(stdout);
        }

        ws.freeAll();
        for (auto &tp : params) freeTParam(tp);
        result["ok"] = gcOk;
        return result;
    }

    // 5. Native CUDA Exact BPTT Training Loop
    const int nSteps = std::max(1, tcfg.steps);
    double lastLoss = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> zerosKS(size_t(K) * S, 0);
    std::vector<int32_t> onesKS(size_t(K) * S, 1);

    emitProg("train", 0, nSteps, -1.0,
             "Training Toroid v2 '" + mode + (isAblation1P ? " [1-PASS ABLATION]" : ("' N=" + std::to_string(maxPasses))) +
             " (exact BPTT, L" + std::to_string(loopStart) + "..L" + std::to_string(loopEnd - 1) +
             ", " + std::to_string(double(totalTrainParams) / 1e6).substr(0, 4) + "M params, " +
             std::to_string(nSteps) + " steps × accum " + std::to_string(gradAccum) + ")...");

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    for (int step = 1; step <= nSteps; ++step) {
        if (cancelFlag.load()) break;

        for (auto &tp : params) gpuMemsetZero(tp.gradF32, size_t(tp.numel) * sizeof(float), m_gpu.stream);
        syncPhaseHost();

        double stepLossSum = 0.0;
        for (int acc = 0; acc < gradAccum; ++acc) {
            int activePasses = isAblation1P ? 1
                             : (tcfg.fixedPasses ? maxPasses
                                                 : ((maxPasses == 2) ? 2 : (2 + int(rng() % (maxPasses - 1)))));
            bool doMultiSelf = (multiSelfMix > 0.0f && u01(rng) < multiSelfMix);
            double mLoss = 0.0;
            if (doMultiSelf) {
                auto ep = sampleMultiSelfEpisode(m_tok, K, S, rng);
                runMicrostep(ep.ids, ep.ticks, ep.valid, ep.targets, activePasses, ep.readerStrand, true, mLoss, 0.20f);
            } else {
                const auto &ck = trainChunks[rng() % trainChunks.size()];
                std::vector<int32_t> xIds;
                xIds.reserve(size_t(K) * S);
                for (int k = 0; k < K; ++k) xIds.insert(xIds.end(), ck.begin(), ck.begin() + S);
                std::vector<int32_t> yIds(ck.begin() + 1, ck.begin() + S + 1);
                runMicrostep(xIds, zerosKS, onesKS, yIds, activePasses, -1, true, mLoss);
            }
            stepLossSum += mLoss;
        }

        // Average accumulated gradients & clip global grad norm
        if (gradAccum > 1) {
            float invAcc = 1.0f / float(gradAccum);
            for (auto &tp : params) kScaleInplaceF32(m_gpu.stream, tp.gradF32, invAcc, tp.numel);
        }

        gpuMemsetZero(ws.dGradNormSq, sizeof(float), m_gpu.stream);
        for (const auto &tp : params) kGradNormSqF32(m_gpu.stream, tp.gradF32, ws.dGradNormSq, tp.numel);
        float normSqHost = 0.0f;
        gpuMemcpyD2H(&normSqHost, ws.dGradNormSq, sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);

        float gNorm = std::sqrt(std::max(0.0f, normSqHost));
        float clipScale = (gNorm > 1.0f) ? (1.0f / gNorm) : 1.0f;
        int warmup = std::max(6, nSteps / 10);
        float lrMult = (step <= warmup)
            ? (float(step) / float(warmup))
            : (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * float(step - warmup) / float(std::max(1, nSteps - warmup)))));
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));

        for (auto &tp : params) {
            float lr = (tp.isGate ? tcfg.gateLr : tcfg.lr) * lrMult;
            kAdamWStepF32(m_gpu.stream, tp.masterF32, tp.paramBF16, tp.gradF32, tp.mState, tp.vState,
                          tp.numel, lr, 0.9f, 0.999f, 1e-8f, tp.weightDecay ? 0.05f : 0.0f, bc1, bc2, clipScale);
        }

        lastLoss = stepLossSum / double(gradAccum);
        if (step == 1 || step % 15 == 0 || step == nSteps) {
            std::vector<float> gHost(K);
            gpuMemcpyD2H(gHost.data(), params[pIdx["torus.v2.gate_base"]].masterF32, size_t(K) * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::string gStr;
            for (int k = 0; k < K; ++k) {
                if (k) gStr += ",";
                char buf[16];
                snprintf(buf, sizeof(buf), "%.3f", 1.0f / (1.0f + std::exp(-gHost[k])));
                gStr += buf;
            }
            emitProg("train", step, nSteps, lastLoss,
                     "[v2 " + mode + (isAblation1P ? " 1P-ABL" : (" N=" + std::to_string(maxPasses))) + "] step " +
                     std::to_string(step) + "/" + std::to_string(nSteps) +
                     " · loss=" + std::to_string(lastLoss).substr(0, 6) +
                     " · gnorm=" + std::to_string(gNorm).substr(0, 5) +
                     " · sig(g)=[" + gStr + "]");
        }
    }

    ws.freeAll();

    if (cancelFlag.load()) {
        for (auto &tp : params) freeTParam(tp);
        result["ok"] = false;
        result["error"] = "Cancelled";
        return result;
    }

    // 6. Save lean overlay.safetensors (~13 MB!) or full checkpoint
    std::string outDir = m_repoRoot + "/checkpoints/" + tcfg.outputName;
    QDir().mkpath(QString::fromStdString(outDir));

    std::vector<std::vector<uint16_t>> ownedBf;
    std::vector<std::vector<float>> ownedF32;
    std::vector<WriteTensor> writeList;
    std::unordered_map<std::string, bool> written;

    QJsonArray gatesJson;
    for (auto &tp : params) {
        if (tp.dtype == "F32") {
            std::vector<float> buf(tp.numel);
            gpuMemcpyD2H(buf.data(), tp.masterF32, size_t(tp.numel) * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
            if (tp.name == "torus.v2.gate_base") {
                for (float v : buf) gatesJson.append(std::round((1.0 / (1.0 + std::exp(-double(v)))) * 10000.0) / 10000.0);
            }
            ownedF32.push_back(std::move(buf));
            const auto &ref = ownedF32.back();
            writeList.push_back({tp.name, "F32", tp.shape, ref.data(), ref.size() * sizeof(float)});
        } else {
            std::vector<uint16_t> buf(tp.numel);
            gpuMemcpyD2H(buf.data(), tp.paramBF16, size_t(tp.numel) * sizeof(uint16_t), m_gpu.stream);
            gpuSync(m_gpu.stream);
            ownedBf.push_back(std::move(buf));
            const auto &ref = ownedBf.back();
            writeList.push_back({tp.name, "BF16", tp.shape, ref.data(), ref.size() * sizeof(uint16_t)});
        }
        written[tp.name] = true;
        freeTParam(tp);
    }

    std::string savePath;
    if (tcfg.saveOverlayOnly) {
        savePath = outDir + "/overlay.safetensors";
        QFile::remove(QString::fromStdString(outDir + "/model.safetensors"));
    } else {
        SafeTensorsFile baseSt;
        std::string stErr;
        if (!baseSt.open(m_modelPath + "/model.safetensors", &stErr)) {
            result["ok"] = false;
            result["error"] = QString::fromStdString("Cannot reopen base safetensors: " + stErr);
            return result;
        }
        for (const auto &k : baseSt.keys()) {
            if (written.count(k)) continue;
            const TensorMeta *m = baseSt.meta(k);
            writeList.push_back({k, m->dtype, m->shape, baseSt.dataPtr(k), m->nbytes});
        }
        savePath = outDir + "/model.safetensors";
    }

    std::string wErr;
    if (!writeSafeTensors(savePath, writeList, &wErr)) {
        result["ok"] = false;
        result["error"] = QString::fromStdString("Save failed: " + wErr);
        return result;
    }

    QJsonObject newCfg = m_cfg.rawJson;
    newCfg["torus_version"] = 2;
    newCfg["torus_mode"] = QString::fromStdString(mode);
    newCfg["torus_passes"] = maxPasses;
    newCfg["torus_start"] = loopStart;
    newCfg["torus_end"] = loopEnd;
    newCfg["torus_delta_rank"] = tRank;
    newCfg["torus_link_rank"] = linkRank;
    newCfg["torus_out_rank"] = outRank;
    newCfg["torus_phase_dim"] = phaseDim;
    newCfg["torus_euler_scale"] = true;
    newCfg["torus_ablation_1pass"] = isAblation1P;
    if (tcfg.saveOverlayOnly) newCfg["base_model"] = QString::fromStdString(baseRef);
    {
        QFile f(QString::fromStdString(outDir + "/config.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(newCfg).toJson(QJsonDocument::Indented));
    }
    {
        QJsonArray al;
        for (const auto &a : m_aliases) al.append(QString::fromStdString(a));
        QFile f(QString::fromStdString(outDir + "/aliases.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(al).toJson(QJsonDocument::Indented));
    }
    {
        QJsonObject meta;
        meta["name"] = QString::fromStdString(tcfg.outputName);
        meta["base_model"] = QString::fromStdString(baseRef);
        meta["torus_version"] = 2;
        meta["torus_mode"] = QString::fromStdString(mode);
        meta["torus_passes"] = maxPasses;
        meta["ablation_1pass"] = isAblation1P;
        meta["role"] = QString::fromStdString(isAblation1P ? "ablation-1p" : ("torus-v2-" + mode));
        meta["memory_policy"] = QString::fromStdString("shared");
        QFile f(QString::fromStdString(outDir + "/braid_meta.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(meta).toJson(QJsonDocument::Indented));
    }

    double trainSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    qint64 fileMB = QFileInfo(QString::fromStdString(savePath)).size() / (1024 * 1024);

    // Reload and measure exact held-out validation PPL!
    m_mutex.unlock();
    std::string reloadErr;
    loadModel("local:" + tcfg.outputName, &reloadErr);
    double ppl1 = evalPerplexity(valChunks, 1, mode);
    double pplN = evalPerplexity(valChunks, maxPasses, mode);
    m_mutex.lock();

    emitProg("done", nSteps, nSteps, lastLoss,
             "Saved '" + tcfg.outputName + "' (" + std::to_string(fileMB) + " MB overlay, v2 " + mode +
             " N=" + std::to_string(maxPasses) + ") in " + std::to_string(int(trainSec)) +
             "s | Disjoint Val PPL: base=" + std::to_string(ppl1Base) +
             ", 1-pass=" + std::to_string(ppl1) + ", matched=" + std::to_string(pplN));

    result["ok"] = true;
    result["output_name"] = QString::fromStdString(tcfg.outputName);
    result["torus_version"] = 2;
    result["mode"] = QString::fromStdString(mode);
    result["passes"] = maxPasses;
    result["ablation_1pass"] = isAblation1P;
    result["overlay_mb"] = double(fileMB);
    result["train_s"] = std::round(trainSec * 10.0) / 10.0;
    result["final_loss"] = std::round(lastLoss * 10000.0) / 10000.0;
    result["val_ppl_base"] = std::round(ppl1Base * 1000.0) / 1000.0;
    result["val_ppl_1pass"] = std::round(ppl1 * 1000.0) / 1000.0;
    result["val_ppl_matched"] = std::round(pplN * 1000.0) / 1000.0;
    result["gates"] = gatesJson;
    return result;
}

// ── Numerical Finite-Difference Gradient Verifier (--verify-torus-grads) ──────

bool BraidEngine::verifyTorusGradients() {
    if (!m_loaded) {
        fprintf(stderr, "[gradcheck] No model loaded!\n");
        return false;
    }
    std::lock_guard<std::mutex> lk(m_mutex);

    fprintf(stdout, "\n=== BRAID TOROID v2 EXACT CUDA BACKWARD VERIFICATION ===\n");
    bool allPass = true;

    // ── Part 1: Standalone Unit GradChecks on Custom CUDA Backward Kernels ───
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto randBF16 = [&](int n) {
        std::vector<uint16_t> v(n);
        for (int i = 0; i < n; ++i) v[i] = floatToBf16(nd(rng));
        return v;
    };
    auto randF32 = [&](int n, float scale = 0.5f) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) v[i] = nd(rng) * (scale / 0.5f);
        return v;
    };

    auto reportCheck = [&](const char *name, double analytic, double numeric, double tol) {
        double denom = std::max({1e-6, std::fabs(analytic), std::fabs(numeric)});
        double rel = std::fabs(analytic - numeric) / denom;
        bool ok = (rel <= tol);
        if (!ok) allPass = false;
        fprintf(stdout, "  [%s] %-26s analytic=%+11.6f  numeric=%+11.6f  relErr=%.4f\n",
                ok ? "PASS" : "FAIL", name, analytic, numeric, rel);
        fflush(stdout);
    };

    // 1A. EnergyRoute (2-step Simplex Energy Routing) directional finite difference
    {
        const int N = 4, D = 64, R = 16, nC = 3, steps = 2;
        const float eps = 1e-5f;
        std::vector<std::vector<uint16_t>> hSrc(nC + 1);
        std::vector<uint16_t *> dSrc(nC + 1);
        std::vector<float *> dGrad(nC + 1);
        for (int s = 0; s <= nC; ++s) {
            hSrc[s] = randBF16(N * D);
            dSrc[s] = static_cast<uint16_t *>(gpuAlloc(size_t(N) * D * sizeof(uint16_t)));
            dGrad[s] = static_cast<float *>(gpuAlloc(size_t(N) * D * sizeof(float)));
            gpuMemcpyH2D(dSrc[s], hSrc[s].data(), size_t(N) * D * sizeof(uint16_t), m_gpu.stream);
            gpuMemsetZero(dGrad[s], size_t(N) * D * sizeof(float), m_gpu.stream);
        }
        auto randBF16Scaled = [&](int n, float stdv) {
            std::vector<uint16_t> v(n);
            for (int i = 0; i < n; ++i) v[i] = floatToBf16(nd(rng) * (stdv / 0.5f));
            return v;
        };
        auto hQw = randBF16Scaled(D, 0.15f), hWU = randBF16Scaled(D * R, 0.10f), hSig = randBF16Scaled(R, 0.15f), hW = randBF16(N * D);
        uint16_t *dQw = static_cast<uint16_t *>(gpuAlloc(D * 2));
        uint16_t *dWU = static_cast<uint16_t *>(gpuAlloc(D * R * 2));
        uint16_t *dSig = static_cast<uint16_t *>(gpuAlloc(R * 2));
        uint16_t *dOut = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        uint16_t *dW = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        gpuMemcpyH2D(dQw, hQw.data(), D * 2, m_gpu.stream);
        gpuMemcpyH2D(dWU, hWU.data(), D * R * 2, m_gpu.stream);
        gpuMemcpyH2D(dSig, hSig.data(), R * 2, m_gpu.stream);
        gpuMemcpyH2D(dW, hW.data(), N * D * 2, m_gpu.stream);

        kEnergyRouteBwdBF16(m_gpu.stream, dSrc.data(), nC, dSrc[nC], dQw, dWU, dSig, dW,
                            dGrad.data(), dGrad[nC], N, D, R, steps, eps);

        // Directional derivative across all 4 sources
        std::vector<std::vector<float>> dir(nC + 1);
        double dotAnalytic = 0.0;
        for (int s = 0; s <= nC; ++s) {
            dir[s] = randF32(N * D, 1.0f);
            std::vector<float> g(N * D);
            gpuMemcpyD2H(g.data(), dGrad[s], N * D * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);
            for (int i = 0; i < N * D; ++i) dotAnalytic += double(g[i]) * dir[s][i];
        }
        auto evalF = [&](float hStep) {
            for (int s = 0; s <= nC; ++s) {
                std::vector<uint16_t> pert(N * D);
                for (int i = 0; i < N * D; ++i) pert[i] = floatToBf16(bf16ToFloat(hSrc[s][i]) + hStep * dir[s][i]);
                gpuMemcpyH2D(dSrc[s], pert.data(), N * D * 2, m_gpu.stream);
            }
            kEnergyRouteBF16(m_gpu.stream, dSrc.data(), nC, dSrc[nC], dQw, dWU, dSig, dOut, N, D, R, steps, eps);
            std::vector<uint16_t> ho(N * D);
            gpuMemcpyD2H(ho.data(), dOut, N * D * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double loss = 0.0;
            for (int i = 0; i < N * D; ++i) loss += double(bf16ToFloat(ho[i])) * double(bf16ToFloat(hW[i]));
            return loss;
        };
        float fdEps = 2e-2f;
        double num = (evalF(+fdEps) - evalF(-fdEps)) / (2.0 * fdEps);
        reportCheck("kEnergyRouteBwdBF16", dotAnalytic, num, 0.05);

        for (int s = 0; s <= nC; ++s) { gpuFree(dSrc[s]); gpuFree(dGrad[s]); }
        gpuFree(dQw); gpuFree(dWU); gpuFree(dSig); gpuFree(dOut); gpuFree(dW);
    }

    // 1B. Causal GQA Attention Backward
    {
        const int B = 2, S = 8, Hq = 4, Hkv = 2, Dh = 128;
        auto hQ = randBF16(B * S * Hq * Dh), hK = randBF16(B * S * Hkv * Dh), hV = randBF16(B * S * Hkv * Dh);
        auto hW = randBF16(B * S * Hq * Dh);
        uint16_t *dQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dV = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        uint16_t *dKC = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dVC = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        uint16_t *dO = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dW = static_cast<uint16_t *>(gpuAlloc(hW.size() * 2));
        uint16_t *dGQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dGK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dGV = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        float *dLse = static_cast<float *>(gpuAlloc(B * S * Hq * 4));
        float *dDr = static_cast<float *>(gpuAlloc(B * S * Hq * 4));

        gpuMemcpyH2D(dQ, hQ.data(), hQ.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dK, hK.data(), hK.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dV, hV.data(), hV.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dW, hW.data(), hW.size() * 2, m_gpu.stream);
        kAppendKvCacheBF16(m_gpu.stream, dK, dV, dKC, dVC, 0, B, S, Hkv, S, Dh);
        kGqaAttentionBF16(m_gpu.stream, dQ, dKC, dVC, dO, B, S, 0, Hq, Hkv, S, Dh);
        kGqaAttentionBwdBF16(m_gpu.stream, dQ, dK, dV, dO, dW, dGQ, dGK, dGV, dLse, dDr, B, S, Hq, Hkv, Dh);

        std::vector<uint16_t> hGQ(hQ.size()), hGK(hK.size()), hGV(hV.size());
        gpuMemcpyD2H(hGQ.data(), dGQ, hQ.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(hGK.data(), dGK, hK.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(hGV.data(), dGV, hV.size() * 2, m_gpu.stream);
        gpuSync(m_gpu.stream);

        auto checkGqaPart = [&](const char *label, int which) {
            auto alignDir = [&](const std::vector<uint16_t> &g) {
                std::vector<float> d(g.size());
                double n2 = 0.0;
                for (size_t i = 0; i < g.size(); ++i) { float v = bf16ToFloat(g[i]); n2 += double(v) * v; }
                double inv = (n2 > 1e-12) ? (1.0 / std::sqrt(n2)) : 0.0;
                for (size_t i = 0; i < g.size(); ++i) d[i] = float(double(bf16ToFloat(g[i])) * inv);
                return d;
            };
            std::vector<float> dirQ(hQ.size(), 0.0f), dirK(hK.size(), 0.0f), dirV(hV.size(), 0.0f);
            if (which == 0) dirQ = alignDir(hGQ);
            else if (which == 1) dirK = alignDir(hGK);
            else dirV = alignDir(hGV);
            float fdEps = (which == 0) ? 1.0f : 0.7f;
            auto evalGqa = [&](float hStep) {
                std::vector<uint16_t> pQ(hQ.size()), pK(hK.size()), pV(hV.size()), ho(hQ.size());
                for (size_t i = 0; i < hQ.size(); ++i) pQ[i] = floatToBf16(bf16ToFloat(hQ[i]) + hStep * dirQ[i]);
                for (size_t i = 0; i < hK.size(); ++i) {
                    pK[i] = floatToBf16(bf16ToFloat(hK[i]) + hStep * dirK[i]);
                    pV[i] = floatToBf16(bf16ToFloat(hV[i]) + hStep * dirV[i]);
                }
                gpuMemcpyH2D(dQ, pQ.data(), pQ.size() * 2, m_gpu.stream);
                gpuMemcpyH2D(dK, pK.data(), pK.size() * 2, m_gpu.stream);
                gpuMemcpyH2D(dV, pV.data(), pV.size() * 2, m_gpu.stream);
                kAppendKvCacheBF16(m_gpu.stream, dK, dV, dKC, dVC, 0, B, S, Hkv, S, Dh);
                kGqaAttentionBF16(m_gpu.stream, dQ, dKC, dVC, dO, B, S, 0, Hq, Hkv, S, Dh);
                gpuMemcpyD2H(ho.data(), dO, ho.size() * 2, m_gpu.stream);
                gpuSync(m_gpu.stream);
                double loss = 0.0;
                for (size_t i = 0; i < ho.size(); ++i) loss += double(bf16ToFloat(ho[i])) * double(bf16ToFloat(hW[i]));
                return loss;
            };
            double dotA = 0.0;
            if (which == 0) for (size_t i = 0; i < hQ.size(); ++i) dotA += double(bf16ToFloat(hGQ[i])) * dirQ[i];
            else if (which == 1) for (size_t i = 0; i < hK.size(); ++i) dotA += double(bf16ToFloat(hGK[i])) * dirK[i];
            else for (size_t i = 0; i < hV.size(); ++i) dotA += double(bf16ToFloat(hGV[i])) * dirV[i];
            reportCheck(label, dotA, (evalGqa(+fdEps) - evalGqa(-fdEps)) / (2.0 * fdEps), 0.05);
        };
        checkGqaPart("kGqaAttentionBwd(dQ)", 0);
        checkGqaPart("kGqaAttentionBwd(dK)", 1);
        checkGqaPart("kGqaAttentionBwd(dV)", 2);

        gpuFree(dQ); gpuFree(dK); gpuFree(dV); gpuFree(dKC); gpuFree(dVC);
        gpuFree(dO); gpuFree(dW); gpuFree(dGQ); gpuFree(dGK); gpuFree(dGV); gpuFree(dLse); gpuFree(dDr);
    }

    // 1C. Joint StrandLink Cross-Attention Backward (with mixed ticks & nullK!)
    {
        const int K = 3, S = 6, H = 4, Dh = 128;
        auto hQ = randBF16(K * S * H * Dh), hK = randBF16(K * S * H * Dh), hV = randBF16(K * S * H * Dh);
        auto hNull = randBF16(H * Dh), hW = randBF16(K * S * H * Dh);
        std::vector<int32_t> hTicks(K * S), hValid(K * S, 1);
        for (int k = 0; k < K; ++k)
            for (int s = 0; s < S; ++s) hTicks[k * S + s] = (k == 2) ? 1 : 0;
        hValid[0 * S + 5] = 0; // test masked invalid key too!

        uint16_t *dQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dV = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        uint16_t *dKC = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dVC = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        uint16_t *dNull = static_cast<uint16_t *>(gpuAlloc(hNull.size() * 2));
        uint16_t *dO = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dW = static_cast<uint16_t *>(gpuAlloc(hW.size() * 2));
        uint16_t *dGQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dGK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dGV = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        int32_t *dTk = static_cast<int32_t *>(gpuAlloc(K * S * 4));
        int32_t *dVl = static_cast<int32_t *>(gpuAlloc(K * S * 4));
        float *dLse = static_cast<float *>(gpuAlloc(K * S * H * 4));
        float *dDr = static_cast<float *>(gpuAlloc(K * S * H * 4));

        gpuMemcpyH2D(dQ, hQ.data(), hQ.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dK, hK.data(), hK.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dV, hV.data(), hV.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dNull, hNull.data(), hNull.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dW, hW.data(), hW.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dTk, hTicks.data(), K * S * 4, m_gpu.stream);
        gpuMemcpyH2D(dVl, hValid.data(), K * S * 4, m_gpu.stream);

        kAppendKvCacheBF16(m_gpu.stream, dK, dV, dKC, dVC, 0, K, S, H, S, Dh);
        kStrandLinkAttendBF16(m_gpu.stream, dQ, dKC, dVC, dNull, dTk, dVl, nullptr, nullptr, dO, nullptr, 1, K, S, 0, S, H, S, Dh);
        kStrandLinkAttendBwdBF16(m_gpu.stream, dQ, dK, dV, dNull, dO, dW, dTk, dVl, nullptr, nullptr,
                                 dGQ, dGK, dGV, dLse, dDr, 1, K, S, H, Dh);

        std::vector<uint16_t> hGQ(hQ.size()), hGK(hK.size()), hGV(hV.size());
        gpuMemcpyD2H(hGQ.data(), dGQ, hQ.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(hGK.data(), dGK, hK.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(hGV.data(), dGV, hV.size() * 2, m_gpu.stream);
        gpuSync(m_gpu.stream);

        auto dirQ = randF32(int(hQ.size()), 1.0f), dirK = randF32(int(hK.size()), 1.0f), dirV = randF32(int(hV.size()), 1.0f);
        double dotA = 0.0;
        for (size_t i = 0; i < hQ.size(); ++i)
            dotA += double(bf16ToFloat(hGQ[i])) * dirQ[i] + double(bf16ToFloat(hGK[i])) * dirK[i] + double(bf16ToFloat(hGV[i])) * dirV[i];

        auto evalLink = [&](float hStep) {
            std::vector<uint16_t> pQ(hQ.size()), pK(hK.size()), pV(hV.size()), ho(hQ.size());
            for (size_t i = 0; i < hQ.size(); ++i) {
                pQ[i] = floatToBf16(bf16ToFloat(hQ[i]) + hStep * dirQ[i]);
                pK[i] = floatToBf16(bf16ToFloat(hK[i]) + hStep * dirK[i]);
                pV[i] = floatToBf16(bf16ToFloat(hV[i]) + hStep * dirV[i]);
            }
            gpuMemcpyH2D(dQ, pQ.data(), pQ.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dK, pK.data(), pK.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dV, pV.data(), pV.size() * 2, m_gpu.stream);
            kAppendKvCacheBF16(m_gpu.stream, dK, dV, dKC, dVC, 0, K, S, H, S, Dh);
            kStrandLinkAttendBF16(m_gpu.stream, dQ, dKC, dVC, dNull, dTk, dVl, nullptr, nullptr, dO, nullptr, 1, K, S, 0, S, H, S, Dh);
            gpuMemcpyD2H(ho.data(), dO, ho.size() * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double loss = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) loss += double(bf16ToFloat(ho[i])) * double(bf16ToFloat(hW[i]));
            return loss;
        };
        float fdEps = 2e-2f;
        reportCheck("kStrandLinkAttendBwdBF16", dotA, (evalLink(+fdEps) - evalLink(-fdEps)) / (2.0 * fdEps), 0.05);

        gpuFree(dQ); gpuFree(dK); gpuFree(dV); gpuFree(dKC); gpuFree(dVC); gpuFree(dNull);
        gpuFree(dO); gpuFree(dW); gpuFree(dGQ); gpuFree(dGK); gpuFree(dGV);
        gpuFree(dTk); gpuFree(dVl); gpuFree(dLse); gpuFree(dDr);
    }

    // 1D. QK-Norm+RoPE Backward, RmsScaleMatchV2 Backward, LeakyBlend Backward
    {
        const int B = 2, S = 5, Hq = 4, Hkv = 2, Dh = 128;
        auto hQ = randBF16(B * S * Hq * Dh), hK = randBF16(B * S * Hkv * Dh);
        auto hQN = randBF16(Dh), hKN = randBF16(Dh);
        auto hWQ = randBF16(B * S * Hq * Dh), hWK = randBF16(B * S * Hkv * Dh);
        uint16_t *dQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dQN = static_cast<uint16_t *>(gpuAlloc(Dh * 2));
        uint16_t *dKN = static_cast<uint16_t *>(gpuAlloc(Dh * 2));
        uint16_t *dGQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dGK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        gpuMemcpyH2D(dQ, hQ.data(), hQ.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dK, hK.data(), hK.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dQN, hQN.data(), Dh * 2, m_gpu.stream);
        gpuMemcpyH2D(dKN, hKN.data(), Dh * 2, m_gpu.stream);
        gpuMemcpyH2D(dGQ, hWQ.data(), hWQ.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dGK, hWK.data(), hWK.size() * 2, m_gpu.stream);
        kQkNormRopeBwdBF16(m_gpu.stream, dQ, dK, dQN, dKN, dGQ, dGK, nullptr, 0, B, S, Hq, Hkv, Dh, 1e-5f, 500000.0f);
        std::vector<uint16_t> gq(hQ.size()), gk(hK.size());
        gpuMemcpyD2H(gq.data(), dGQ, gq.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(gk.data(), dGK, gk.size() * 2, m_gpu.stream);
        gpuSync(m_gpu.stream);
        auto dirQ = randF32(int(hQ.size()), 1.0f), dirK = randF32(int(hK.size()), 1.0f);
        double dotA = 0.0;
        for (size_t i = 0; i < hQ.size(); ++i) dotA += double(bf16ToFloat(gq[i])) * dirQ[i];
        for (size_t i = 0; i < hK.size(); ++i) dotA += double(bf16ToFloat(gk[i])) * dirK[i];
        auto evalQR = [&](float hStep) {
            std::vector<uint16_t> pQ(hQ.size()), pK(hK.size());
            for (size_t i = 0; i < hQ.size(); ++i) pQ[i] = floatToBf16(bf16ToFloat(hQ[i]) + hStep * dirQ[i]);
            for (size_t i = 0; i < hK.size(); ++i) pK[i] = floatToBf16(bf16ToFloat(hK[i]) + hStep * dirK[i]);
            gpuMemcpyH2D(dQ, pQ.data(), pQ.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dK, pK.data(), pK.size() * 2, m_gpu.stream);
            kQkNormRopeBF16(m_gpu.stream, dQ, dK, dQN, dKN, nullptr, 0, B, S, Hq, Hkv, Dh, 1e-5f, 500000.0f);
            gpuMemcpyD2H(pQ.data(), dQ, pQ.size() * 2, m_gpu.stream);
            gpuMemcpyD2H(pK.data(), dK, pK.size() * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double loss = 0.0;
            for (size_t i = 0; i < pQ.size(); ++i) loss += double(bf16ToFloat(pQ[i])) * double(bf16ToFloat(hWQ[i]));
            for (size_t i = 0; i < pK.size(); ++i) loss += double(bf16ToFloat(pK[i])) * double(bf16ToFloat(hWK[i]));
            return loss;
        };
        float fdEps = 2e-2f;
        reportCheck("kQkNormRopeBwdBF16", dotA, (evalQR(+fdEps) - evalQR(-fdEps)) / (2.0 * fdEps), 0.05);
        gpuFree(dQ); gpuFree(dK); gpuFree(dQN); gpuFree(dKN); gpuFree(dGQ); gpuFree(dGK);
    }

    {
        const int K = 3, S = 4, D = 64;
        auto hSrc = randBF16(K * S * D), hRef = randBF16(K * S * D), hBW = randBF16(D), hPE = randBF16(K * D);
        auto hPV = randF32(D, 0.2f), hDY = randF32(K * S * D, 0.5f);
        uint16_t *dSrc = static_cast<uint16_t *>(gpuAlloc(hSrc.size() * 2));
        uint16_t *dRef = static_cast<uint16_t *>(gpuAlloc(hRef.size() * 2));
        uint16_t *dBW  = static_cast<uint16_t *>(gpuAlloc(D * 2));
        uint16_t *dPE  = static_cast<uint16_t *>(gpuAlloc(K * D * 2));
        float *dPV     = static_cast<float *>(gpuAlloc(D * 4));
        uint16_t *dOut = static_cast<uint16_t *>(gpuAlloc(hSrc.size() * 2));
        float *dDY     = static_cast<float *>(gpuAlloc(hDY.size() * 4));
        float *dGSrc   = static_cast<float *>(gpuAlloc(hSrc.size() * 4));
        float *dGBW    = static_cast<float *>(gpuAlloc(D * 4));
        float *dGPE    = static_cast<float *>(gpuAlloc(K * D * 4));
        float *dGPV    = static_cast<float *>(gpuAlloc(D * 4));
        gpuMemcpyH2D(dSrc, hSrc.data(), hSrc.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dRef, hRef.data(), hRef.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dBW,  hBW.data(),  D * 2, m_gpu.stream);
        gpuMemcpyH2D(dPE,  hPE.data(),  K * D * 2, m_gpu.stream);
        gpuMemcpyH2D(dPV,  hPV.data(),  D * 4, m_gpu.stream);
        gpuMemcpyH2D(dDY,  hDY.data(),  hDY.size() * 4, m_gpu.stream);
        gpuMemsetZero(dGSrc, hSrc.size() * 4, m_gpu.stream);
        gpuMemsetZero(dGBW, D * 4, m_gpu.stream);
        gpuMemsetZero(dGPE, K * D * 4, m_gpu.stream);
        gpuMemsetZero(dGPV, D * 4, m_gpu.stream);

        kRmsScaleMatchV2BwdBF16(m_gpu.stream, dSrc, dRef, dBW, dDY, dGSrc, dGBW, dGPE, dGPV, 1, K, S, D, 1e-5f);
        std::vector<float> gSrc(hSrc.size()), gBW(D), gPE(K * D), gPV(D);
        gpuMemcpyD2H(gSrc.data(), dGSrc, gSrc.size() * 4, m_gpu.stream);
        gpuMemcpyD2H(gBW.data(), dGBW, D * 4, m_gpu.stream);
        gpuMemcpyD2H(gPE.data(), dGPE, K * D * 4, m_gpu.stream);
        gpuMemcpyD2H(gPV.data(), dGPV, D * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);

        std::vector<float> dirS(gSrc.size()), dirBW(D), dirPE(K * D), dirPV(D);
        double n2 = 0.0;
        for (float v : gSrc) n2 += double(v) * v;
        for (float v : gBW)  n2 += double(v) * v;
        for (float v : gPE)  n2 += double(v) * v;
        for (float v : gPV)  n2 += double(v) * v;
        double invN = 1.0 / std::sqrt(std::max(1e-12, n2));
        double dotA = 0.0;
        for (size_t i = 0; i < gSrc.size(); ++i) { dirS[i] = float(double(gSrc[i]) * invN); dotA += double(gSrc[i]) * dirS[i]; }
        for (int i = 0; i < D; ++i) {
            dirBW[i] = float(double(gBW[i]) * invN); dotA += double(gBW[i]) * dirBW[i];
            dirPV[i] = float(double(gPV[i]) * invN); dotA += double(gPV[i]) * dirPV[i];
        }
        for (int i = 0; i < K * D; ++i) { dirPE[i] = float(double(gPE[i]) * invN); dotA += double(gPE[i]) * dirPE[i]; }

        auto evalRM = [&](float hStep) {
            std::vector<uint16_t> pS(hSrc.size()), pBW(D), pPE(K * D), ho(hSrc.size());
            std::vector<float> pPV(D);
            for (size_t i = 0; i < pS.size(); ++i) pS[i] = floatToBf16(bf16ToFloat(hSrc[i]) + hStep * dirS[i]);
            for (int i = 0; i < D; ++i) { pBW[i] = floatToBf16(bf16ToFloat(hBW[i]) + hStep * dirBW[i]); pPV[i] = hPV[i] + hStep * dirPV[i]; }
            for (int i = 0; i < K * D; ++i) pPE[i] = floatToBf16(bf16ToFloat(hPE[i]) + hStep * dirPE[i]);
            gpuMemcpyH2D(dSrc, pS.data(), pS.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dBW, pBW.data(), D * 2, m_gpu.stream);
            gpuMemcpyH2D(dPE, pPE.data(), K * D * 2, m_gpu.stream);
            gpuMemcpyH2D(dPV, pPV.data(), D * 4, m_gpu.stream);
            kRmsScaleMatchV2BF16(m_gpu.stream, dSrc, dRef, dBW, dPE, dPV, dOut, 1, K, S, D, 1e-5f);
            gpuMemcpyD2H(ho.data(), dOut, ho.size() * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double loss = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) loss += double(bf16ToFloat(ho[i])) * double(hDY[i]);
            return loss;
        };
        float fdEps = 0.3f;
        reportCheck("kRmsScaleMatchV2BwdBF16", dotA, (evalRM(+fdEps) - evalRM(-fdEps)) / (2.0 * fdEps), 0.05);
        gpuFree(dSrc); gpuFree(dRef); gpuFree(dBW); gpuFree(dPE); gpuFree(dPV); gpuFree(dOut);
        gpuFree(dDY); gpuFree(dGSrc); gpuFree(dGBW); gpuFree(dGPE); gpuFree(dGPV);
    }

    // 1E. LeakyBlend Backward & LinkGateValues Backward
    {
        const int K = 3, S = 4, D = 64;
        auto hP = randBF16(K * S * D), hT = randBF16(K * S * D);
        std::vector<float> hA = {0.15f, 0.35f, 0.6f};
        auto hDY = randF32(K * S * D, 0.5f);
        uint16_t *dP = static_cast<uint16_t *>(gpuAlloc(hP.size() * 2));
        uint16_t *dT = static_cast<uint16_t *>(gpuAlloc(hT.size() * 2));
        uint16_t *dO = static_cast<uint16_t *>(gpuAlloc(hP.size() * 2));
        uint16_t *dGT = static_cast<uint16_t *>(gpuAlloc(hT.size() * 2));
        float *dA = static_cast<float *>(gpuAlloc(K * 4));
        float *dDY = static_cast<float *>(gpuAlloc(hDY.size() * 4));
        float *dGP = static_cast<float *>(gpuAlloc(hP.size() * 4));
        float *dGA = static_cast<float *>(gpuAlloc(K * 4));
        gpuMemcpyH2D(dP, hP.data(), hP.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dT, hT.data(), hT.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dA, hA.data(), K * 4, m_gpu.stream);
        gpuMemcpyH2D(dDY, hDY.data(), hDY.size() * 4, m_gpu.stream);
        gpuMemsetZero(dGP, hP.size() * 4, m_gpu.stream);
        gpuMemsetZero(dGA, K * 4, m_gpu.stream);
        kLeakyBlendBwdBF16(m_gpu.stream, dP, dT, dDY, dA, dGP, dGT, dGA, 1, K, S, D);
        std::vector<float> gP(hP.size()), gA(K);
        std::vector<uint16_t> gT(hT.size());
        gpuMemcpyD2H(gP.data(), dGP, gP.size() * 4, m_gpu.stream);
        gpuMemcpyD2H(gT.data(), dGT, gT.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(gA.data(), dGA, K * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);
        auto dirP = randF32(int(hP.size()), 1.0f), dirT = randF32(int(hT.size()), 1.0f), dirA = randF32(K, 0.2f);
        double dotA = 0.0;
        for (size_t i = 0; i < gP.size(); ++i) dotA += double(gP[i]) * dirP[i] + double(bf16ToFloat(gT[i])) * dirT[i];
        for (int k = 0; k < K; ++k) dotA += double(gA[k]) * dirA[k];
        auto evalLB = [&](float hStep) {
            std::vector<uint16_t> pP(hP.size()), pT(hT.size()), ho(hP.size());
            std::vector<float> pA(K);
            for (size_t i = 0; i < pP.size(); ++i) {
                pP[i] = floatToBf16(bf16ToFloat(hP[i]) + hStep * dirP[i]);
                pT[i] = floatToBf16(bf16ToFloat(hT[i]) + hStep * dirT[i]);
            }
            for (int k = 0; k < K; ++k) pA[k] = hA[k] + hStep * dirA[k];
            gpuMemcpyH2D(dP, pP.data(), pP.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dT, pT.data(), pT.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dA, pA.data(), K * 4, m_gpu.stream);
            kLeakyBlendBF16(m_gpu.stream, dP, dT, dA, dO, 1, K, S, D);
            gpuMemcpyD2H(ho.data(), dO, ho.size() * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double loss = 0.0;
            for (size_t i = 0; i < ho.size(); ++i) loss += double(bf16ToFloat(ho[i])) * double(hDY[i]);
            return loss;
        };
        float fdEps = 2e-2f;
        reportCheck("kLeakyBlendBwdBF16", dotA, (evalLB(+fdEps) - evalLB(-fdEps)) / (2.0 * fdEps), 0.05);
        gpuFree(dP); gpuFree(dT); gpuFree(dO); gpuFree(dGT); gpuFree(dA); gpuFree(dDY); gpuFree(dGP); gpuFree(dGA);
    }

    // 1F. LinkGateValues Backward & MergePackNorm Backward
    {
        const int K = 3, S = 4, D = 64, inner = 128;
        auto hSt = randBF16(K * S * D);
        std::vector<uint16_t> hGW(D);
        for (int i = 0; i < D; ++i) hGW[i] = floatToBf16(nd(rng) * 0.3f);
        auto hGB = randBF16(1), hVP = randBF16(K * S * inner), hDV = randBF16(K * S * inner);
        uint16_t *dSt = static_cast<uint16_t *>(gpuAlloc(hSt.size() * 2));
        uint16_t *dGW = static_cast<uint16_t *>(gpuAlloc(D * 2));
        uint16_t *dGB = static_cast<uint16_t *>(gpuAlloc(2));
        uint16_t *dVP = static_cast<uint16_t *>(gpuAlloc(hVP.size() * 2));
        uint16_t *dDV = static_cast<uint16_t *>(gpuAlloc(hDV.size() * 2));
        uint16_t *dGVP = static_cast<uint16_t *>(gpuAlloc(hVP.size() * 2));
        float *dGSt = static_cast<float *>(gpuAlloc(hSt.size() * 4));
        gpuMemcpyH2D(dSt, hSt.data(), hSt.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dGW, hGW.data(), D * 2, m_gpu.stream);
        gpuMemcpyH2D(dGB, hGB.data(), 2, m_gpu.stream);
        gpuMemcpyH2D(dVP, hVP.data(), hVP.size() * 2, m_gpu.stream);
        gpuMemcpyH2D(dDV, hDV.data(), hDV.size() * 2, m_gpu.stream);
        gpuMemsetZero(dGSt, hSt.size() * 4, m_gpu.stream);
        kLinkGateValuesBwdBF16(m_gpu.stream, dSt, dGW, dGB, dVP, dDV, dGVP, dGSt, K, S, D, inner, 1e-6f);
        std::vector<float> gSt(hSt.size()); std::vector<uint16_t> gVP(hVP.size());
        gpuMemcpyD2H(gSt.data(), dGSt, gSt.size() * 4, m_gpu.stream);
        gpuMemcpyD2H(gVP.data(), dGVP, gVP.size() * 2, m_gpu.stream);
        gpuSync(m_gpu.stream);
        std::vector<float> dirSt(gSt.size()), dirVP(gVP.size());
        double n2 = 0.0;
        for (float v : gSt) n2 += double(v) * v;
        for (uint16_t h : gVP) { float v = bf16ToFloat(h); n2 += double(v) * v; }
        double invN = 1.0 / std::sqrt(std::max(1e-12, n2));
        double dotA = 0.0;
        for (size_t i = 0; i < gSt.size(); ++i) { dirSt[i] = float(double(gSt[i]) * invN); dotA += double(gSt[i]) * dirSt[i]; }
        for (size_t i = 0; i < gVP.size(); ++i) { float v = bf16ToFloat(gVP[i]); dirVP[i] = float(double(v) * invN); dotA += double(v) * dirVP[i]; }
        auto evalLG = [&](float hStep) {
            std::vector<uint16_t> pSt(hSt.size()), pVP(hVP.size());
            for (size_t i = 0; i < pSt.size(); ++i) pSt[i] = floatToBf16(bf16ToFloat(hSt[i]) + hStep * dirSt[i]);
            for (size_t i = 0; i < pVP.size(); ++i) pVP[i] = floatToBf16(bf16ToFloat(hVP[i]) + hStep * dirVP[i]);
            gpuMemcpyH2D(dSt, pSt.data(), pSt.size() * 2, m_gpu.stream);
            gpuMemcpyH2D(dVP, pVP.data(), pVP.size() * 2, m_gpu.stream);
            kLinkGateValuesBF16(m_gpu.stream, dSt, dGW, dGB, dVP, K, S, D, inner, 1e-6f);
            gpuMemcpyD2H(pVP.data(), dVP, pVP.size() * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double loss = 0.0;
            for (size_t i = 0; i < pVP.size(); ++i) loss += double(bf16ToFloat(pVP[i])) * double(bf16ToFloat(hDV[i]));
            return loss;
        };
        float fdEps = 0.4f;
        reportCheck("kLinkGateValuesBwdBF16", dotA, (evalLG(+fdEps) - evalLG(-fdEps)) / (2.0 * fdEps), 0.05);
        gpuFree(dSt); gpuFree(dGW); gpuFree(dGB); gpuFree(dVP); gpuFree(dDV); gpuFree(dGVP); gpuFree(dGSt);
    }

    // ── Part 2: End-to-End 40L Multi-Lap BPTT GradChecks (Mode A, Mode A Multi-Self, Mode B!) ─
    m_mutex.unlock();
    {
        std::atomic<bool> noCancel{false};
        auto runE2E = [&](const std::string &mode, const std::string &tag, int passes = 3, bool abl1p = false) {
            TorusTrainConfig tc;
            tc.baseModel = m_revision;
            tc.outputName = tag;
            tc.mode = mode;
            tc.maxPasses = passes;
            tc.ablationOnePass = abl1p;
            tc.loopStart = (mode == "torus") ? 10 : 18;
            tc.loopEnd = 30;
            tc.deltaRank = 8;
            tc.linkRank = 8;
            tc.outRank = 16;
            tc.seqLen = 48;
            tc.steps = 1;
            QJsonObject r = trainToroidalModel(tc, noCancel);
            if (!r.value("ok").toBool(false)) allPass = false;
        };
        runE2E("strand", "__gradcheck_1p__", 1, true);
        runE2E("strand", "__gradcheck__", 2, false);
        runE2E("strand", "__gradcheck__", 3, false);
        runE2E("strand", "__gradcheck_ms__", 3, false);
        runE2E("torus",  "__gradcheck__", 3, false);
    }
    m_mutex.lock();

    fprintf(stdout, "=== GRADIENT VERIFICATION: %s ===\n\n", allPass ? "ALL PASSED" : "FAILURES DETECTED");
    fflush(stdout);
    return allPass;
}

// ── Comprehensive Toroidal Failure-Horizon, Multi-Hop Relay & Capability Suite ─

QJsonObject BraidEngine::runToroidalBenchmark(const std::vector<int> &passList,
                                              const std::string &overrideMode,
                                              float overrideFixedDt) {
    QJsonObject report;
    if (!m_loaded) {
        report["error"] = "No model loaded";
        return report;
    }

    const std::string mode = !overrideMode.empty() ? overrideMode
                           : (m_cfg.torusMode != "none" ? m_cfg.torusMode : "strand");
    const int K = std::max(1, m_cfg.strandK);
    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;
    const bool useStrands = (m_cfg.strandK > 0);

    // 1. Strictly Out-of-Distribution (OOD) passages (12 diverse domains, NEVER in training!)
    static const std::vector<const char *> kOodPassages = {
        "Stars on the main sequence fuse hydrogen into helium inside their dense radiative or convective cores. "
        "When core hydrogen is exhausted, the helium core contracts under gravity while the outer envelope expands "
        "and cools, carrying the star onto the red giant branch of the Hertzsprung-Russell diagram.",

        "During the fourteenth century, Italian maritime republics pioneered double-entry bookkeeping to track "
        "commenda voyages across the Mediterranean. Recording every transaction as paired debits and credits "
        "allowed merchants to detect arithmetic errors and audit profit shares across distant trading posts.",

        "In organic chemistry, nucleophilic substitution proceeds via either a concerted bimolecular SN2 backside "
        "attack that inverts stereochemistry or a two-step unimolecular SN1 mechanism through a planar carbocation "
        "intermediate that typically yields a racemic mixture of enantiomers.",

        "Template metaprogramming in C++ shifts type computation from runtime to compile time. With constexpr "
        "functions and concepts, generic libraries can constrain template parameters cleanly and eliminate virtual "
        "dispatch overhead inside tight numerical inner loops.",

        "Monetary policy transmits to real output through short-term interest rates, credit spreads, exchange rates, "
        "and asset prices. When nominal rates hit the effective lower bound, central banks rely on forward guidance "
        "and large-scale asset purchases to compress long-maturity term premia.",

        "The old ferryman coiled the wet hemp rope around the iron bollard as twilight settled over the estuary. "
        "Herons lifted silently from the reeds, and a single yellow lantern flickered inside the customs house "
        "where the harbor master waited with his ledger open.",

        "Photosystem II splits water molecules using a manganese-calcium oxygen-evolving complex, releasing molecular "
        "oxygen as a byproduct while driving protons across the thylakoid membrane to power ATP synthase.",

        "In graph theory, Dijkstra's shortest-path algorithm maintains a priority queue of tentative distances from "
        "the source vertex. Because it greedily finalizes the closest unsettled node, every edge weight must be "
        "non-negative; negative cycles require Bellman-Ford instead.",

        "Gothic cathedrals replaced thick Romanesque load-bearing masonry with pointed arches, ribbed vaults, and "
        "external flying buttresses that channeled lateral roof thrust into outer piers, freeing the nave walls "
        "for tall stained-glass clerestory windows.",

        "In acoustics, a Helmholtz resonator consists of an air-filled cavity connected to the outside through a "
        "narrow neck. The plug of air inside the neck oscillates like a mass against the spring-like compressibility "
        "of the trapped cavity volume, producing a sharp resonant absorption peak.",

        "Bacteriophages inject double-stranded DNA across bacterial cell envelopes using contractile tail sheaths "
        "that pierce the peptidoglycan layer. Inside the host, temperate phages choose between immediate lytic "
        "replication and stable lysogenic integration into the bacterial chromosome.",

        "In algebraic topology, the fundamental group records equivalence classes of loops based at a point under "
        "continuous homotopy. A two-dimensional torus has fundamental group isomorphic to the direct product of two "
        "copies of the integers, distinguishing meridians from longitudes cleanly."
    };

    std::vector<std::vector<int32_t>> oodChunks;
    for (const char *txt : kOodPassages) {
        auto ids = m_tok.encode(txt);
        if (ids.size() >= 12) oodChunks.push_back(std::move(ids));
    }

    // 2. Science, Logic & Commonsense Multiple-Choice Questions (32 items)
    struct McqItem { const char *prompt; std::vector<const char *> choices; int gold; };
    static const std::vector<McqItem> kMcq = {
        {"Question: Which gas do plants primarily absorb from the atmosphere for photosynthesis?\nAnswer:", {" oxygen", " nitrogen", " carbon dioxide", " helium"}, 2},
        {"Question: What is the chemical symbol for gold?\nAnswer:", {" Ag", " Au", " Gd", " Fe"}, 1},
        {"Question: Which planet in our solar system is known as the Red Planet?\nAnswer:", {" Venus", " Mars", " Jupiter", " Mercury"}, 1},
        {"Question: Water boils at sea level at approximately what temperature in Celsius?\nAnswer:", {" 50 degrees", " 100 degrees", " 212 degrees", " 0 degrees"}, 1},
        {"Question: Which organ pumps blood throughout the human body?\nAnswer:", {" the liver", " the lungs", " the heart", " the kidney"}, 2},
        {"Question: If a triangle has sides 3, 4, and 5, what kind of triangle is it?\nAnswer:", {" an equilateral triangle", " a right triangle", " an obtuse triangle", " a regular triangle"}, 1},
        {"Question: Which force keeps planets in orbit around the Sun?\nAnswer:", {" magnetism", " friction", " gravity", " buoyancy"}, 2},
        {"Question: What is the capital city of Japan?\nAnswer:", {" Kyoto", " Osaka", " Tokyo", " Seoul"}, 2},
        {"Question: Sound travels fastest through which medium?\nAnswer:", {" vacuum", " air", " water", " solid steel"}, 3},
        {"Question: Which subatomic particle carries a negative electric charge?\nAnswer:", {" proton", " neutron", " electron", " photon"}, 2},
        {"Question: When you drop an ice cube into a glass of warm water, the ice will\nAnswer:", {" freeze the room", " melt into liquid water", " turn into solid iron", " sink like lead"}, 1},
        {"Question: A person who repairs electrical wiring in buildings is called\nAnswer:", {" a baker", " an electrician", " a librarian", " a botanist"}, 1},
        {"Question: If all roses are flowers and some flowers fade quickly, then\nAnswer:", {" every rose is a flower", " no roses are flowers", " all flowers are roses", " roses never grow"}, 0},
        {"Question: Which continent is the Sahara Desert located on?\nAnswer:", {" Asia", " South America", " Africa", " Australia"}, 2},
        {"Question: In binary notation, what decimal number does 1010 represent?\nAnswer:", {" 5", " 8", " 10", " 12"}, 2},
        {"Question: What instrument measures atmospheric pressure?\nAnswer:", {" thermometer", " barometer", " compass", " microscope"}, 1},
        {"Question: Which metal is liquid at standard room temperature?\nAnswer:", {" iron", " copper", " mercury", " aluminum"}, 2},
        {"Question: The Great Wall was built primarily in which country?\nAnswer:", {" India", " China", " Egypt", " Greece"}, 1},
        {"Question: Which vitamin is produced when human skin is exposed to sunlight?\nAnswer:", {" Vitamin A", " Vitamin C", " Vitamin D", " Vitamin K"}, 2},
        {"Question: If today is Tuesday, what day of the week will it be in three days?\nAnswer:", {" Thursday", " Friday", " Saturday", " Monday"}, 1},
        {"Question: What is the largest ocean on Earth?\nAnswer:", {" Atlantic Ocean", " Indian Ocean", " Arctic Ocean", " Pacific Ocean"}, 3},
        {"Question: Which layer of Earth lies directly beneath the crust?\nAnswer:", {" the mantle", " the inner core", " the stratosphere", " the glacier"}, 0},
        {"Question: In computing, RAM stands for\nAnswer:", {" Read Always Memory", " Random Access Memory", " Rapid Array Module", " Remote Archive Mode"}, 1},
        {"Question: If Alice is taller than Bob, and Bob is taller than Carol, then who is the shortest?\nAnswer:", {" Alice", " Bob", " Carol", " both Alice and Bob"}, 2},
        {"Question: Which blood cells carry oxygen from the lungs to body tissues?\nAnswer:", {" white blood cells", " red blood cells", " platelets", " neurons"}, 1},
        {"Question: What is the square root of 144?\nAnswer:", {" 11", " 12", " 13", " 14"}, 1},
        {"Question: Which planet has the most prominent ring system in our solar system?\nAnswer:", {" Mercury", " Mars", " Saturn", " Venus"}, 2},
        {"Question: In electricity, what unit measures electrical resistance?\nAnswer:", {" volt", " ampere", " ohm", " watt"}, 2},
        {"Question: Which process converts liquid water into water vapor at the surface?\nAnswer:", {" condensation", " evaporation", " freezing", " deposition"}, 1},
        {"Question: A polygon with eight sides is called\nAnswer:", {" a hexagon", " a pentagon", " an octagon", " a decagon"}, 2},
        {"Question: Which part of a plant cell contains chlorophyll for photosynthesis?\nAnswer:", {" mitochondria", " ribosome", " chloroplast", " nucleus"}, 2},
        {"Question: If a train travels at 60 miles per hour for 2.5 hours, how far does it travel?\nAnswer:", {" 120 miles", " 150 miles", " 180 miles", " 100 miles"}, 1}
    };

    // 3. Single-Stream Associative Recall & Multi-Hop Deduction (20 exact-token probes)
    struct RecallItem { const char *prompt; const char *answer; };
    static const std::vector<RecallItem> kRecall = {
        {"Alice keeps a silver coin. Bob keeps a wooden flute. Carol keeps a glass marble. What does Bob keep? Bob keeps a", " wooden"},
        {"The secret code for the north gate is crimson. The east gate is locked until noon. The secret code for the north gate is", " crimson"},
        {"Note: Store the spare key in the brass lantern. Ignore the red drawer. Where is the spare key? In the", " brass"},
        {"Directory: Paris -> 412, Berlin -> 809, Lisbon -> 275. The number for Berlin is", " 8"},
        {"In the workshop, Maya built a compass and Liam built a telescope. Who built the telescope?", " Liam"},
        {"Rule: Red means stop, green means go, amber means wait. The light turned amber, so you must", " wait"},
        {"The cat sat on the blue rug. The dog slept on the yellow chair. What color is the rug? The rug is", " blue"},
        {"Inventory: Box A holds apples. Box B holds pears. Box C holds plums. Box C holds", " plums"},
        {"Yesterday Elena moved from Rome to Vienna. Today Elena lives in", " Vienna"},
        {"Factor: alpha = 7, beta = 3. The value of alpha is", " 7"},
        {"Captain Sato commands the Horizon. Captain Diaz commands the Voyager. Captain Diaz commands the", " Voyager"},
        {"The password is otter. Remember the password. Repeat the password:", " otter"},
        {"Chain: Leo owns the flute. The flute is inside the cedar chest. Where is Leo's instrument? Inside the", " cedar"},
        {"Chain: Nora drives the green truck. The green truck is parked at Pier Four. Where is Nora's vehicle? At Pier", " Four"},
        {"Mapping: maple -> north, birch -> south, willow -> west. The direction for willow is", " west"},
        {"Schedule: Monday is chemistry, Tuesday is history, Wednesday is geometry. Tuesday is", " history"},
        {"Log: Sensor A reads dry, Sensor B reads damp, Sensor C reads frozen. Sensor C reads", " frozen"},
        {"Archive: The bronze bell belongs to the south chapel. The iron bell belongs to the old tower. Which bell belongs to the south chapel? The", " bronze"},
        {"Key: fox -> river, hawk -> cliff, bear -> pine. The habitat for hawk is", " cliff"},
        {"Memo: Dr. Chen works on floor nine. Dr. Patel works on floor four. Dr. Patel works on floor", " four"}
    };

    // 4. Multi-Self Cross-Strand Relay Probes (16 strictly held-out 2-hop cross-strand items!)
    // Strand 0 holds Fact A (tick 0), Strand 1 holds Fact B (tick 0), Strand 2 queries (tick 1).
    struct RelayItem { const char *s0; const char *s1; const char *q; const char *ans; };
    static const std::vector<RelayItem> kRelay = {
        {"Record: Clara holds the bronze key.", "Table: the bronze key opens the garnet door.", "Which door does Clara's key open? The", " garnet"},
        {"Record: Henrik holds the ivory ring.", "Table: the ivory ring opens the slate door.", "Which door does Henrik's ring open? The", " slate"},
        {"Record: Mei holds the copper seal.", "Table: the copper seal opens the cedar vault.", "Which vault does Mei's seal open? The", " cedar"},
        {"Record: Omar holds the quartz lens.", "Table: the quartz lens opens the marble arch.", "Which arch does Omar's lens open? The", " marble"},
        {"Registry: the windmill sits in Bruges.", "Dispatch: Greta works at the windmill.", "Which city does Greta work in? Greta works in", " Bruges"},
        {"Registry: the shipyard sits in Gdansk.", "Dispatch: Lukas works at the shipyard.", "Which city does Lukas work in? Lukas works in", " Gdansk"},
        {"Registry: the quarry sits in Verona.", "Dispatch: Sofia works at the quarry.", "Which city does Sofia work in? Sofia works in", " Verona"},
        {"Registry: the monastery sits in Salzburg.", "Dispatch: Felix works at the monastery.", "Which city does Felix work in? Felix works in", " Salzburg"},
        {"Note: the spare radio is inside the canvas bag.", "Log: rain began at dusk.", "Where is the spare radio? Inside the", " canvas"},
        {"Note: the harbor map is inside the leather tube.", "Log: wind shifted east.", "Where is the harbor map? Inside the", " leather"},
        {"Note: the silver badge is inside the tin box.", "Log: tides peaked early.", "Where is the silver badge? Inside the", " tin"},
        {"Note: the cipher wheel is inside the oak desk.", "Log: fog cleared by nine.", "Where is the cipher wheel? Inside the", " oak"},
        {"Code: vessel Aurora docks at Berth Seven.", "Captain: Vera commands vessel Aurora.", "Which berth does Vera's vessel use? Berth", " Seven"},
        {"Code: vessel Borealis docks at Berth Three.", "Captain: Hugo commands vessel Borealis.", "Which berth does Hugo's vessel use? Berth", " Three"},
        {"Code: train Comet departs from Track Nine.", "Driver: Anya drives train Comet.", "Which track does Anya's train use? Track", " Nine"},
        {"Code: train Zephyr departs from Track Two.", "Driver: Emil drives train Zephyr.", "Which track does Emil's train use? Track", " Two"}
    };

    // 5. Greedy generation collapse prompts
    static const std::vector<const char *> kGenPrompts = {
        "In analytical mechanics, the principle of stationary action states that",
        "The lighthouse keeper opened the heavy iron door and stepped into",
        "To prevent deadlocks in a multi-threaded C++ server, engineers typically",
        "Scientists studying exoplanet atmospheres use transmission spectroscopy to",
    };

    auto scoreContinuation = [&](const std::vector<int32_t> &pIds, const std::vector<int32_t> &cIds) -> double {
        if (cIds.empty()) return -1e9;
        std::vector<int32_t> full = pIds;
        full.insert(full.end(), cIds.begin(), cIds.end());
        int S = int(full.size()) - 1;
        int B_in = useStrands ? K : 1;
        std::vector<int32_t> xIds;
        xIds.reserve(size_t(B_in) * S);
        for (int b = 0; b < B_in; ++b) xIds.insert(xIds.end(), full.begin(), full.begin() + S);

        ForwardOptions fo;
        fo.useStrands = useStrands;
        fo.mergeMid = useStrands;
        ForwardOutput out;
        if (!forward(xIds, B_in, S, {}, {}, fo, out)) return -1e9;

        int startPos = int(pIds.size()) - 1;
        int nScore = int(cIds.size());
        std::vector<uint16_t> hBf(size_t(nScore) * D);
        for (int i = 0; i < nScore; ++i) {
            int pos = startPos + i;
            for (int d = 0; d < D; ++d) hBf[size_t(i) * D + d] = floatToBf16(out.hiddenLast[size_t(pos) * D + d]);
        }
        uint16_t *dH = static_cast<uint16_t *>(gpuAlloc(hBf.size() * sizeof(uint16_t)));
        float *dLg = static_cast<float *>(gpuAlloc(size_t(nScore) * V * sizeof(float)));
        gpuMemcpyH2D(dH, hBf.data(), hBf.size() * sizeof(uint16_t), m_gpu.stream);
        gpuLinearBF16ToF32(m_gpu, dH, m_embedW, dLg, nScore, V, D);
        std::vector<float> lgHost(size_t(nScore) * V);
        gpuMemcpyD2H(lgHost.data(), dLg, lgHost.size() * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        gpuFree(dH);
        gpuFree(dLg);

        double sumLp = 0.0;
        for (int i = 0; i < nScore; ++i) {
            int tgt = cIds[i];
            const float *row = lgHost.data() + size_t(i) * V;
            float mx = *std::max_element(row, row + V);
            double sumE = 0.0;
            for (int v = 0; v < V; ++v) sumE += std::exp(double(row[v] - mx));
            sumLp += double(row[tgt] - mx) - std::log(sumE);
        }
        return sumLp / double(nScore);
    };

    ControlState savedCtrl = controlState();
    QJsonArray rows;

    fprintf(stdout, "\n%-6s | %-8s | %-8s | %-8s | %-8s | %-8s | %-7s | %-7s | %s\n",
            "PASS", "OOD PPL", "MCQ(32)", "Rec(20)", "Relay16", "RelProb", "Dist-3", "RankMe", "tok/s");
    fprintf(stdout, "-------+----------+----------+----------+----------+----------+---------+---------+--------\n");
    fflush(stdout);

    for (int p : passList) {
        std::string mUse = (p <= 1) ? "none" : mode;
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_ctrl.loopFixedDt = overrideFixedDt;
        }
        double oodPpl = evalPerplexity(oodChunks, p, mUse);

        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_ctrl.loopPasses = p;
            m_ctrl.loopMode = mUse;
            m_ctrl.loopFixedDt = overrideFixedDt;
        }

        // 2. MCQ
        int mcqCorrect = 0;
        for (const auto &q : kMcq) {
            auto pIds = m_tok.encode(q.prompt);
            double bestScore = -1e18;
            int bestIdx = 0;
            for (size_t ci = 0; ci < q.choices.size(); ++ci) {
                auto cIds = m_tok.encode(q.choices[ci]);
                double sc = scoreContinuation(pIds, cIds);
                if (sc > bestScore) { bestScore = sc; bestIdx = int(ci); }
            }
            if (bestIdx == q.gold) mcqCorrect++;
        }
        double mcqAcc = 100.0 * double(mcqCorrect) / double(kMcq.size());

        // 3. Single-stream Associative Recall
        int recTop1 = 0;
        for (const auto &r : kRecall) {
            auto pIds = m_tok.encode(r.prompt);
            auto aIds = m_tok.encode(r.answer);
            if (pIds.empty() || aIds.empty()) continue;
            int tgt = aIds[0];
            int S = int(pIds.size());
            int B_in = useStrands ? K : 1;
            std::vector<int32_t> xIds;
            for (int b = 0; b < B_in; ++b) xIds.insert(xIds.end(), pIds.begin(), pIds.end());
            ForwardOptions fo;
            fo.useStrands = useStrands;
            fo.mergeMid = useStrands;
            ForwardOutput out;
            if (!forward(xIds, B_in, S, {}, {}, fo, out)) continue;
            const float *lg = out.logitsLast.data();
            int argmax = int(std::max_element(lg, lg + V) - lg);
            if (argmax == tgt) recTop1++;
        }
        double recAcc = 100.0 * double(recTop1) / double(kRecall.size());

        // 4. Cross-Strand 2-Hop Relay (Strand 0 + Strand 1 -> Strand 2 via StrandLinks!)
        int relTop1 = 0;
        double relProbSum = 0.0;
        if (useStrands && K >= 3) {
            for (const auto &ri : kRelay) {
                auto id0 = m_tok.encode(ri.s0);
                auto id1 = m_tok.encode(ri.s1);
                auto id2 = m_tok.encode(ri.q);
                auto ans = m_tok.encode(ri.ans);
                if (id2.empty() || ans.empty()) continue;
                int tgt = ans[0];
                int S = std::max({int(id0.size()), int(id1.size()), int(id2.size()), 1});
                std::vector<int32_t> xIds(size_t(K) * S, m_tok.eosId());
                std::vector<int32_t> tks(size_t(K) * S, 0);
                std::vector<int32_t> vld(size_t(K) * S, 0);
                for (size_t i = 0; i < id0.size(); ++i) { xIds[0 * S + i] = id0[i]; tks[0 * S + i] = 0; vld[0 * S + i] = 1; }
                for (size_t i = 0; i < id1.size(); ++i) { xIds[1 * S + i] = id1[i]; tks[1 * S + i] = 0; vld[1 * S + i] = 1; }
                for (size_t i = 0; i < id2.size(); ++i) { xIds[2 * S + i] = id2[i]; tks[2 * S + i] = 1; vld[2 * S + i] = 1; }
                for (int k = 3; k < K; ++k) { xIds[k * S + 0] = m_tok.bosId(); tks[k * S + 0] = 0; vld[k * S + 0] = 1; }

                // Solo Strand 2 at L30 merge so L30..39 reads Strand 2's cross-strand answer!
                {
                    std::lock_guard<std::mutex> lk(m_mutex);
                    m_ctrl.mix.assign(K, 0.0f);
                    m_ctrl.mix[2] = 1.0f;
                }
                ForwardOptions fo;
                fo.useStrands = true;
                fo.mergeMid = true;
                ForwardOutput out;
                bool ok = forward(xIds, K, S, tks, vld, fo, out);
                {
                    std::lock_guard<std::mutex> lk(m_mutex);
                    m_ctrl.mix.clear();
                }
                if (!ok) continue;

                // Evaluate logits at Strand 2's last valid token position!
                int lastPos = int(id2.size()) - 1;
                std::vector<uint16_t> hBf(D);
                for (int d = 0; d < D; ++d) hBf[d] = floatToBf16(out.hiddenLast[size_t(lastPos) * D + d]);
                uint16_t *dH = static_cast<uint16_t *>(gpuAlloc(D * 2));
                float *dLg = static_cast<float *>(gpuAlloc(V * 4));
                gpuMemcpyH2D(dH, hBf.data(), D * 2, m_gpu.stream);
                gpuLinearBF16ToF32(m_gpu, dH, m_embedW, dLg, 1, V, D);
                std::vector<float> lg(V);
                gpuMemcpyD2H(lg.data(), dLg, V * 4, m_gpu.stream);
                gpuSync(m_gpu.stream);
                gpuFree(dH); gpuFree(dLg);

                float mx = *std::max_element(lg.begin(), lg.end());
                double sumE = 0.0;
                int argmax = 0;
                for (int v = 0; v < V; ++v) {
                    sumE += std::exp(double(lg[v] - mx));
                    if (lg[v] > lg[argmax]) argmax = v;
                }
                relProbSum += std::exp(double(lg[tgt] - mx)) / sumE;
                if (argmax == tgt) relTop1++;
            }
        }
        double relAcc = 100.0 * double(relTop1) / double(kRelay.size());
        double relMeanP = relProbSum / double(kRelay.size());

        // 5. Greedy Generation Distinct-3 + RankMe + tok/s
        double dist3Sum = 0.0, rankMeSum = 0.0, tpsSum = 0.0;
        int nGenRuns = 0;
        for (const char *gp : kGenPrompts) {
            QJsonObject wReq;
            wReq["prompt"] = gp;
            wReq["mode"] = "fronted";
            wReq["max_tokens"] = 64;
            wReq["temperature"] = 0.0;
            wReq["repetition_penalty"] = 1.0;
            QJsonObject wOut = runWeave(wReq);
            QJsonArray toks = wOut.value("tokens").toArray();
            std::vector<int> ids;
            for (const auto &tv : toks) ids.push_back(tv.toObject().value("id").toInt());
            if (ids.size() >= 3) {
                std::unordered_map<uint64_t, int> ng;
                for (size_t i = 0; i + 2 < ids.size(); ++i) {
                    uint64_t key = (uint64_t(ids[i]) << 32) | (uint64_t(ids[i + 1]) << 16) | uint64_t(ids[i + 2]);
                    ng[key]++;
                }
                dist3Sum += double(ng.size()) / double(ids.size() - 2);
            }
            QJsonObject hlth = wOut.value("health").toObject();
            rankMeSum += hlth.value("rankme").toDouble();
            tpsSum += wOut.value("tok_per_s").toDouble();
            nGenRuns++;
        }
        double dist3 = nGenRuns ? (dist3Sum / nGenRuns) : 0.0;
        double rankMe = nGenRuns ? (rankMeSum / nGenRuns) : 0.0;
        double tps = nGenRuns ? (tpsSum / nGenRuns) : 0.0;

        fprintf(stdout, "%-6d | %-8.3f | %6.1f%%  | %6.1f%%  | %6.1f%%  | %-8.4f | %-7.3f | %-7.2f | %.1f\n",
                p, oodPpl, mcqAcc, recAcc, relAcc, relMeanP, dist3, rankMe, tps);
        fflush(stdout);

        QJsonObject row;
        row["passes"] = p;
        row["ood_ppl"] = std::round(oodPpl * 1000.0) / 1000.0;
        row["mcq_acc"] = std::round(mcqAcc * 10.0) / 10.0;
        row["recall_acc"] = std::round(recAcc * 10.0) / 10.0;
        row["relay_acc"] = std::round(relAcc * 10.0) / 10.0;
        row["relay_prob"] = std::round(relMeanP * 10000.0) / 10000.0;
        row["distinct_3"] = std::round(dist3 * 1000.0) / 1000.0;
        row["rankme"] = std::round(rankMe * 100.0) / 100.0;
        row["tok_per_s"] = std::round(tps * 10.0) / 10.0;
        rows.append(row);
    }

    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_ctrl = savedCtrl;
    }

    report["revision"] = QString::fromStdString(m_revision);
    report["mode"] = QString::fromStdString(mode);
    report["torus_version"] = m_torus.present ? m_torus.version : 1;
    report["trained_passes"] = m_torus.present ? m_torus.maxPasses : 1;
    report["fixed_dt"] = double(overrideFixedDt);
    report["results"] = rows;
    return report;
}

} // namespace braid
