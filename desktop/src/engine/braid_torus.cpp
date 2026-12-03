#include "braid_engine.h"
#include "pdf_reader.h"

#include <QDir>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    uint16_t *paramBF16 = nullptr; // null if F32-only (e.g. pass_gate)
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

static std::string builtinBenchmarkCorpus() {
    return
        "In analytical mechanics, the principle of stationary action states that the trajectory of a physical system "
        "between two configurations makes the action integral S = integral(L dt) stationary. From this single variational "
        "statement, the Euler-Lagrange equations emerge automatically in any generalized coordinate system, revealing "
        "how continuous symmetries produce conserved currents by Noether's theorem: time translation yields energy "
        "conservation, spatial translation yields linear momentum, and rotational invariance yields angular momentum.\n\n"
        "In quantitative finance, no-arbitrage pricing relates derivative values to risk-neutral expectations. Under "
        "geometric Brownian motion, Ito's lemma adds a second-order convexity drift term proportional to half the variance "
        "times the second derivative of the payoff. Hedging a short option requires dynamically rebalancing delta while "
        "monitoring gamma exposure near expiry and vega sensitivity across shifts in implied volatility surfaces.\n\n"
        "In systems programming and GPU kernel design, arithmetic intensity governs whether a workload is compute-bound "
        "or memory-bandwidth-bound. Autoregressive transformer decoding reads every weight matrix once per generated token, "
        "making single-batch decode strictly bandwidth-limited. Fusing elementwise RMSNorm, rotary position embeddings, "
        "and online Flash softmax eliminates intermediate DRAM round-trips and keeps activations resident in registers and L2.\n\n"
        "A toroidal transformer combines two orthogonal forms of weight reuse: horizontal braided strands that maintain "
        "parallel specialized working memories connected by sparse cross-strand attention links, and vertical recurrence "
        "that feeds hidden states back through the middle layers for iterative refinement. On the first pass each strand "
        "forms an initial hypothesis; on subsequent passes the strands re-read one another in latent space and resolve "
        "contradictions before the merge layer commits to a single token distribution.\n\n"
        "Consider a small puzzle: three lanterns sit on a lighthouse shelf — amber, cobalt, and green. The keeper lights "
        "cobalt only when fog rolls in from the north, amber whenever the tide falls below two meters, and green when "
        "both ships are anchored inside the breakwater. If the fog lifts at midnight while the tide is still receding "
        "and only one schooner remains in the harbor, only the amber lantern stays lit until dawn.\n\n"
        "In statistical inference, minimizing cross-entropy loss over a sequence is equivalent to minimizing the "
        "Kullback-Leibler divergence from the empirical next-token distribution to the model distribution. Lower perplexity "
        "on held-out validation text indicates sharper calibrated probabilities, provided the model avoids repetitive loops "
        "and preserves high effective representation rank across hidden layers.\n\n"
        "When designing distributed consensus protocols, safety guarantees that no two honest nodes ever commit conflicting "
        "values, while liveness guarantees that a valid proposal eventually commits once network partitions heal. "
        "Quorum intersections ensure every pair of majority sets overlaps in at least one honest replica, preserving "
        "ordered state transitions across leader rotations and asynchronous message delays.\n\n"
        "In molecular biology, allosteric enzymes shift between tense and relaxed conformations when an effector binds "
        "at a regulatory site distant from the active cleft. This cooperative coupling creates sigmoidal response curves "
        "that allow metabolic pathways to maintain tight homeostasis despite sharp fluctuations in substrate supply.\n";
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

// ── Native CUDA Toroidal Trainer (Mode A: "strand" | Mode B: "torus") ─────────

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
        emitLog("[torus] " + msg);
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

    // 2. Build train & held-out validation chunks
    const int S = std::clamp(tcfg.seqLen, 48, 256);
    std::string cacheDir = m_repoRoot + "/.corpus_cache";
    std::vector<std::string> docs;
    if (!tcfg.corpusPaths.empty() || !tcfg.inlineCorpus.empty()) {
        docs = loadCorpusNative(tcfg.corpusPaths, tcfg.inlineCorpus, cacheDir, nullptr,
                                [&]() { return cancelFlag.load(); });
    }
    if (docs.empty()) {
        docs.push_back(builtinBenchmarkCorpus());
    }

    std::vector<int32_t> stream;
    for (const auto &doc : docs) {
        auto toks = m_tok.encode(doc);
        if (toks.size() < 8) continue;
        stream.insert(stream.end(), toks.begin(), toks.end());
        stream.push_back(m_tok.eosId());
    }
    while (int(stream.size()) < (S + 1) * 16) {
        auto orig = stream;
        stream.insert(stream.end(), orig.begin(), orig.end());
    }

    std::vector<std::vector<int32_t>> allChunks;
    int stride = std::max(32, S / 2);
    for (size_t pos = 0; pos + size_t(S) + 1 <= stream.size(); pos += stride) {
        allChunks.emplace_back(stream.begin() + pos, stream.begin() + pos + S + 1);
        if (allChunks.size() >= 1500) break;
    }

    // Strict non-overlapping holdout split (last 15% of chunks for validation)
    size_t nVal = std::max<size_t>(2, allChunks.size() * 15 / 100);
    if (nVal > 24) nVal = 24;
    size_t nTrain = allChunks.size() > nVal ? (allChunks.size() - nVal) : allChunks.size();
    std::vector<std::vector<int32_t>> trainChunks(allChunks.begin(), allChunks.begin() + nTrain);
    std::vector<std::vector<int32_t>> valChunks(allChunks.end() - nVal, allChunks.end());

    // Measure exact 1-pass baseline perplexity BEFORE training
    double ppl1Base = evalPerplexity(valChunks, 1, "none");
    emitProg("eval_base", 0, 1, std::log(std::max(1.0, ppl1Base)),
             "Baseline 1-pass val PPL = " + std::to_string(ppl1Base) +
             " (" + std::to_string(trainChunks.size()) + " train / " + std::to_string(valChunks.size()) + " val chunks)");

    // 3. Allocate trainable Toroidal parameters (lossless identity at step 0!)
    const int K = m_cfg.strandK;
    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int V = m_cfg.vocabSize;
    const int rEnergy = m_cfg.energyRank;
    const int eSteps = m_cfg.energySteps;
    const float eps = m_cfg.normEps;

    const std::string mode = (tcfg.mode == "torus") ? "torus" : "strand";
    const int maxPasses = std::clamp(tcfg.maxPasses, 2, 12);
    // Weight-tied vertical recurrence: slot 0 unused, slot 1 shared across EVERY pass 1..maxPasses-1
    // Guarantees identical parameter count for N=2, 3, 4, 6, 8, 12 (zero parameter-count confounding!)
    const int weightSlots = tcfg.tiedWeights ? 2 : maxPasses;
    const int loopStart = (mode == "torus") ? m_cfg.strandBandStart : std::clamp(tcfg.loopStart, m_cfg.strandBandStart, 29);
    const int loopEnd = (m_cfg.strandMergeLayer > 0) ? m_cfg.strandMergeLayer : 30;
    const int tRank = std::clamp(tcfg.deltaRank, 8, 96);

    std::lock_guard<std::mutex> lk(m_mutex);
    ensureScratch(K, S);
    ensureKvCache(K, std::max(S + 32, 256), maxPasses);

    std::mt19937 rng(20261203);
    std::normal_distribution<float> nd0(0.0f, 1.0f);

    std::vector<TParam> params;
    std::unordered_map<std::string, int> pIdx;

    // 3a. torus.pass_gate [weightSlots, K] F32 — init 0.0 (exact lossless identity at step 0!)
    {
        std::vector<float> initG(size_t(weightSlots) * K, 0.0f);
        TParam tp;
        allocTParam(tp, "torus.pass_gate", {weightSlots, K}, initG, "F32", true, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size());
        params.push_back(tp);
    }
    // 3b. torus.pass_embed [weightSlots, D] BF16 — 0 on pass 0, tiny random on p>=1
    {
        std::vector<float> initE(size_t(weightSlots) * D, 0.0f);
        for (int p = 1; p < weightSlots; ++p) {
            for (int d = 0; d < D; ++d) initE[size_t(p) * D + d] = nd0(rng) * 0.02f;
        }
        TParam tp;
        allocTParam(tp, "torus.pass_embed", {weightSlots, D}, initE, "BF16", false, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size());
        params.push_back(tp);
    }
    // 3c. torus.bridge_norm [D] BF16 — init 1.0
    {
        std::vector<float> initN(D, 1.0f);
        TParam tp;
        allocTParam(tp, "torus.bridge_norm", {D}, initN, "BF16", false, false, m_gpu.stream);
        pIdx[tp.name] = int(params.size());
        params.push_back(tp);
    }
    // 3c2. torus.out_A [weightSlots, outRank, D] & torus.out_B [weightSlots, D, outRank] (zero-init!)
    const int outRank = 96;
    {
        std::vector<float> initOA(size_t(weightSlots) * outRank * D);
        for (size_t j = 0; j < initOA.size(); ++j) initOA[j] = nd0(rng) / std::sqrt(float(D));
        std::vector<float> initOB(size_t(weightSlots) * D * outRank, 0.0f);
        TParam pOA, pOB;
        allocTParam(pOA, "torus.out_A", {weightSlots, outRank, D}, initOA, "BF16", false, true, m_gpu.stream);
        allocTParam(pOB, "torus.out_B", {weightSlots, D, outRank}, initOB, "BF16", false, true, m_gpu.stream);
        pIdx[pOA.name] = int(params.size()); params.push_back(pOA);
        pIdx[pOB.name] = int(params.size()); params.push_back(pOB);
    }

    // 3d. Per-layer LoopDeltas on [loopStart..loopEnd)
    struct LayerTRef { int oA, oB, downA, downB; };
    std::unordered_map<int, LayerTRef> lRefs;
    for (int i = loopStart; i < loopEnd; ++i) {
        std::string pre = "layers." + std::to_string(i) + ".torus.";
        LayerTRef ref{};
        auto mkRand = [&](int n, float stdv) {
            std::vector<float> v(n);
            for (int j = 0; j < n; ++j) v[j] = nd0(rng) * stdv;
            return v;
        };
        TParam oa, ob, da, db;
        allocTParam(oa, pre + "o_A", {weightSlots, tRank, D}, mkRand(weightSlots * tRank * D, 1.0f / std::sqrt(float(D))), "BF16", false, true, m_gpu.stream);
        allocTParam(ob, pre + "o_B", {weightSlots, D, tRank}, std::vector<float>(size_t(weightSlots) * D * tRank, 0.0f), "BF16", false, true, m_gpu.stream);
        allocTParam(da, pre + "down_A", {weightSlots, tRank, FFN}, mkRand(weightSlots * tRank * FFN, 1.0f / std::sqrt(float(FFN))), "BF16", false, true, m_gpu.stream);
        allocTParam(db, pre + "down_B", {weightSlots, D, tRank}, std::vector<float>(size_t(weightSlots) * D * tRank, 0.0f), "BF16", false, true, m_gpu.stream);
        ref.oA = int(params.size()); params.push_back(oa);
        ref.oB = int(params.size()); params.push_back(ob);
        ref.downA = int(params.size()); params.push_back(da);
        ref.downB = int(params.size()); params.push_back(db);
        lRefs[i] = ref;
    }

    // Allocate saved activation buffers for the active training pass & top layers L30..L39
    struct BandSave {
        uint16_t *attnOut = nullptr;  // [K*S, D]
        uint16_t *oTmp = nullptr;     // [K*S, tRank]
        uint16_t *mlpIn = nullptr;    // [K*S, D]
        uint16_t *gatePre = nullptr;  // [K*S, FFN]
        uint16_t *upPre = nullptr;    // [K*S, FFN]
        uint16_t *siluOut = nullptr;  // [K*S, FFN]
        uint16_t *downTmp = nullptr;  // [K*S, tRank]
    };
    std::unordered_map<int, BandSave> bSaved;
    for (int i = loopStart; i < loopEnd; ++i) {
        BandSave bs{};
        bs.attnOut = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));
        bs.oTmp    = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * tRank * sizeof(uint16_t)));
        bs.mlpIn   = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));
        bs.gatePre = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * FFN * sizeof(uint16_t)));
        bs.upPre   = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * FFN * sizeof(uint16_t)));
        bs.siluOut = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * FFN * sizeof(uint16_t)));
        bs.downTmp = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * tRank * sizeof(uint16_t)));
        bSaved[i] = bs;
    }
    struct TopSave { uint16_t *mlpIn = nullptr, *gatePre = nullptr, *upPre = nullptr; };
    std::unordered_map<int, TopSave> tSaved;
    for (int i = loopEnd; i < m_cfg.numLayers; ++i) {
        TopSave ts{};
        ts.mlpIn   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        ts.gatePre = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        ts.upPre   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        tSaved[i] = ts;
    }

    uint16_t *dFinalHIn   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
    float    *dTrainLogit = static_cast<float *>(gpuAlloc(size_t(S) * V * sizeof(float)));
    uint16_t *dDLogits    = static_cast<uint16_t *>(gpuAlloc(size_t(S) * V * sizeof(uint16_t)));
    int32_t  *dTargets    = static_cast<int32_t *>(gpuAlloc(size_t(S) * sizeof(int32_t)));
    float    *dLossSum    = static_cast<float *>(gpuAlloc(sizeof(float)));
    int32_t  *dValidCnt   = static_cast<int32_t *>(gpuAlloc(sizeof(int32_t)));
    float    *dGradNormSq = static_cast<float *>(gpuAlloc(sizeof(float)));
    uint16_t *dGradMerged = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
    uint16_t *dGradKS     = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));
    uint16_t *dGradDelta  = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));
    uint16_t *dTmp1       = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * std::max(D, FFN) * sizeof(uint16_t)));
    uint16_t *dTmp2       = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * std::max(D, FFN) * sizeof(uint16_t)));
    uint16_t *dTmp3       = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * std::max(D, FFN) * sizeof(uint16_t)));
    uint16_t *dTmpR       = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * std::max(tRank, outRank) * sizeof(uint16_t)));
    uint16_t *dPassDelta  = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));
    uint16_t *dPassNorm   = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));
    uint16_t *dOutMid     = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * outRank * sizeof(uint16_t)));
    uint16_t *dReentrySrc = static_cast<uint16_t *>(gpuAlloc(size_t(K) * S * D * sizeof(uint16_t)));

    auto cleanup = [&]() {
        for (auto &kv : bSaved) {
            gpuFree(kv.second.attnOut); gpuFree(kv.second.oTmp); gpuFree(kv.second.mlpIn);
            gpuFree(kv.second.gatePre); gpuFree(kv.second.upPre);
            gpuFree(kv.second.siluOut); gpuFree(kv.second.downTmp);
        }
        for (auto &kv : tSaved) {
            gpuFree(kv.second.mlpIn); gpuFree(kv.second.gatePre); gpuFree(kv.second.upPre);
        }
        gpuFree(dFinalHIn); gpuFree(dTrainLogit); gpuFree(dDLogits);
        gpuFree(dTargets); gpuFree(dLossSum); gpuFree(dValidCnt); gpuFree(dGradNormSq);
        gpuFree(dGradMerged); gpuFree(dGradKS); gpuFree(dGradDelta);
        gpuFree(dTmp1); gpuFree(dTmp2); gpuFree(dTmp3); gpuFree(dTmpR);
        gpuFree(dPassDelta); gpuFree(dPassNorm); gpuFree(dOutMid); gpuFree(dReentrySrc);
    };

    // Block ranges
    std::vector<std::pair<int, int>> blockRanges;
    for (size_t bi = 0; bi < m_cfg.attnResBoundaries.size(); ++bi) {
        int bs = m_cfg.attnResBoundaries[bi];
        int be = (bi + 1 < m_cfg.attnResBoundaries.size()) ? m_cfg.attnResBoundaries[bi + 1] : m_cfg.numLayers;
        blockRanges.push_back({bs, be});
    }

    // Helper lambdas matching forward() identically
    auto applyBaseDelta = [&](const DeltaWeights &dw, const uint16_t *xIn, uint16_t *yOut) {
        gpuStridedBatchedLinearBF16(m_gpu,
                                    xIn, (long long)S * dw.inDim,
                                    dw.A, (long long)dw.rank * dw.inDim,
                                    m_dDeltaTmp, (long long)S * dw.rank,
                                    S, dw.rank, dw.inDim, K, 1.0f, 0.0f);
        gpuStridedBatchedLinearBF16(m_gpu,
                                    m_dDeltaTmp, (long long)S * dw.rank,
                                    dw.B, (long long)dw.outDim * dw.rank,
                                    yOut, (long long)S * dw.outDim,
                                    S, dw.outDim, dw.rank, K, 1.0f, 1.0f);
    };

    auto runLinkTrain = [&](int lyrIdx, int nComm, int pSlot) {
        auto it = m_links.find(lyrIdx);
        if (it == m_links.end()) return;
        const auto &lw = it->second;
        int N_tok = K * S;
        int inner = Hq * Dh;
        kSumStackBF16(m_gpu.stream, m_dCommitted, nComm, m_dPartial, m_dStateSum, N_tok * D);
        kRmsNormBF16(m_gpu.stream, m_dStateSum, lw.qNorm, m_dNorm, N_tok, D, 1e-6f);
        gpuLinearBF16(m_gpu, m_dNorm, lw.qProj, m_dLinkQ, N_tok, inner, D);
        kTickRopeBF16(m_gpu.stream, m_dLinkQ, m_dTicks, K, S, Hq, Dh, 10000.0f);
        kRmsNormBF16(m_gpu.stream, m_dStateSum, lw.kvNorm, m_dLinkHk, N_tok, D, 1e-6f);
        kLinkPrepKeyInBF16(m_gpu.stream, m_dLinkHk, lw.srcK, lw.trunkK, m_dTicks, m_dLinkKin, K, K, S, D);
        gpuLinearBF16(m_gpu, m_dLinkKin, lw.kProj, m_dLinkK, N_tok, inner, D);
        kTickRopeBF16(m_gpu.stream, m_dLinkK, m_dTicks, K, S, Hq, Dh, 10000.0f);
        gpuLinearBF16(m_gpu, m_dLinkHk, lw.vProj, m_dLinkV, N_tok, inner, D);
        kLinkGateValuesBF16(m_gpu.stream, m_dStateSum, lw.gateW, lw.gateB, m_dLinkV, K, S, D, inner, 1e-6f);
        uint16_t *lkK = m_linkKvK[pSlot][lyrIdx];
        uint16_t *lkV = m_linkKvV[pSlot][lyrIdx];
        kAppendKvCacheBF16(m_gpu.stream, m_dLinkK, m_dLinkV, lkK, lkV, 0, K, S, Hq, m_kvMaxSeq, Dh);
        kStrandLinkAttendBF16(m_gpu.stream, m_dLinkQ, lkK, lkV, lw.nullK, m_dLinkTicksCache, m_dLinkValidCache,
                              nullptr, nullptr, m_dLinkOut, nullptr, 1, K, S, 0, S, Hq, m_kvMaxSeq, Dh);
        gpuLinearBF16(m_gpu, m_dLinkOut, lw.oProj, m_dProjOut, N_tok, D, inner);
        kAddScaledInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, std::tanh(lw.alpha) * std::max(0.0f, lw.rEma), N_tok * D);
    };

    auto runMergeW = [&](const uint16_t *stateBuf) {
        kMergePackNormBF16(m_gpu.stream, stateBuf, nullptr, m_dMergeZ, 1, K, K, S, D, 1e-6f);
        gpuLinearBF16(m_gpu, m_dMergeZ, m_merge.upW, m_dMergeMid, S, m_merge.mlpDim, K * D);
        kSiluInplaceBF16(m_gpu.stream, m_dMergeMid, S * m_merge.mlpDim);
        gpuLinearBF16(m_gpu, m_dMergeMid, m_merge.downW, m_dMergeLogits, S, K, m_merge.mlpDim);
        kMergeSoftmaxBF16ToF32(m_gpu.stream, m_dMergeLogits, nullptr, m_dMergeW, 1, S, K, K, m_merge.smooth);
    };

    // 4. Native CUDA Training Loop
    const int nSteps = std::max(1, tcfg.steps);
    double lastLoss = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> zerosKS(size_t(K) * S, 0);
    std::vector<int32_t> onesKS(size_t(K) * S, 1);

    emitProg("train", 0, nSteps, -1.0,
             "Training toroidal '" + mode + "' mode (" + std::to_string(maxPasses) + " passes, L" +
             std::to_string(loopStart) + "..L" + std::to_string(loopEnd - 1) + ", " +
             std::to_string(nSteps) + " steps)...");

    for (int step = 1; step <= nSteps; ++step) {
        if (cancelFlag.load()) break;

        for (auto &tp : params) gpuMemsetZero(tp.gradF32, size_t(tp.numel) * sizeof(float), m_gpu.stream);

        auto wSlot = [&](int p) { return std::min(p, weightSlots - 1); };
        int activePasses = tcfg.fixedPasses ? maxPasses
                         : ((maxPasses == 2) ? 2 : (2 + ((step - 1) % (maxPasses - 1))));
        int trainPass = activePasses - 1;
        int trainWSlot = wSlot(trainPass);

        const auto &ck = trainChunks[rng() % trainChunks.size()];
        std::vector<int32_t> xIds;
        xIds.reserve(size_t(K) * S);
        for (int k = 0; k < K; ++k) xIds.insert(xIds.end(), ck.begin(), ck.begin() + S);
        std::vector<int32_t> yIds(ck.begin() + 1, ck.begin() + S + 1);

        gpuMemcpyH2D(m_dIds, xIds.data(), xIds.size() * sizeof(int32_t), m_gpu.stream);
        gpuMemcpyH2D(m_dTicks, zerosKS.data(), zerosKS.size() * sizeof(int32_t), m_gpu.stream);
        for (int r = 0; r < K; ++r) {
            gpuMemcpyH2D(m_dLinkTicksCache + size_t(r) * m_kvMaxSeq, zerosKS.data(), S * sizeof(int32_t), m_gpu.stream);
            gpuMemcpyH2D(m_dLinkValidCache + size_t(r) * m_kvMaxSeq, onesKS.data(), S * sizeof(int32_t), m_gpu.stream);
        }
        gpuMemcpyH2D(dTargets, yIds.data(), size_t(S) * sizeof(int32_t), m_gpu.stream);

        // ── Forward Pass ──────────────────────────────────────────────────────
        kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, K * S, D);
        int nCommitted = 0;
        int B_cur = K;
        bool inStrands = true;
        int nCommBandEntry = 0;
        size_t ksBytes = size_t(K) * S * D * sizeof(uint16_t);

        auto runTrainLayer = [&](int i, int pIdxRun, bool preRouted, bool saveBand, bool saveTop) {
            const auto &L = m_layers[i];
            int N_tok = B_cur * S;
            uint16_t *kvK = m_kvK[size_t(pIdxRun > 0 && m_kvK[size_t(pIdxRun) * m_cfg.numLayers + i] ? pIdxRun : 0) * m_cfg.numLayers + i];
            uint16_t *kvV = m_kvV[size_t(pIdxRun > 0 && m_kvV[size_t(pIdxRun) * m_cfg.numLayers + i] ? pIdxRun : 0) * m_cfg.numLayers + i];

            if (!preRouted) {
                kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                 L.attnResQw, L.attnResWU, L.attnResSigma, m_dH, N_tok, D, rEnergy, eSteps, eps);
            }
            kRmsNormBF16(m_gpu.stream, m_dH, L.attnNorm, m_dNorm, N_tok, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, L.qProj, m_dQ, N_tok, Hq * Dh, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.kProj, m_dK, N_tok, Hkv * Dh, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.vProj, m_dV, N_tok, Hkv * Dh, D);
            kQkNormRopeBF16(m_gpu.stream, m_dQ, m_dK, L.qNorm, L.kNorm, nullptr, 0, B_cur, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
            kAppendKvCacheBF16(m_gpu.stream, m_dK, m_dV, kvK, kvV, 0, B_cur, S, Hkv, m_kvMaxSeq, Dh);
            kGqaAttentionBF16(m_gpu.stream, m_dQ, kvK, kvV, m_dAttnOut, B_cur, S, 0, Hq, Hkv, m_kvMaxSeq, Dh);

            gpuLinearBF16(m_gpu, m_dAttnOut, L.oProj, m_dProjOut, N_tok, D, Hq * Dh);
            if (inStrands && L.hasDelta) applyBaseDelta(L.dO, m_dAttnOut, m_dProjOut);
            if (pIdxRun > 0 && i >= loopStart && i < loopEnd) {
                const auto &ref = lRefs[i];
                int ws = wSlot(pIdxRun);
                const uint16_t *oA = params[ref.oA].paramBF16 + size_t(ws) * tRank * D;
                const uint16_t *oB = params[ref.oB].paramBF16 + size_t(ws) * D * tRank;
                uint16_t *tmpBuf = saveBand ? bSaved[i].oTmp : m_dTorusDeltaTmp;
                if (saveBand) gpuMemcpyD2D(bSaved[i].attnOut, m_dAttnOut, ksBytes, m_gpu.stream);
                gpuLinearBF16(m_gpu, m_dAttnOut, oA, tmpBuf, N_tok, tRank, D);
                gpuLinearBF16(m_gpu, tmpBuf, oB, m_dProjOut, N_tok, D, tRank, 1.0f, 1.0f);
            }
            kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);

            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                             L.mlpResQw, L.mlpResWU, L.mlpResSigma, m_dH, N_tok, D, rEnergy, eSteps, eps);
            kRmsNormBF16(m_gpu.stream, m_dH, L.ffnNorm, m_dNorm, N_tok, D, eps);
            gpuLinearBF16(m_gpu, m_dNorm, L.gateProj, m_dGate, N_tok, FFN, D);
            gpuLinearBF16(m_gpu, m_dNorm, L.upProj, m_dUp, N_tok, FFN, D);
            if (inStrands && L.hasDelta) {
                applyBaseDelta(L.dGate, m_dNorm, m_dGate);
                applyBaseDelta(L.dUp, m_dNorm, m_dUp);
            }
            if (saveBand) {
                gpuMemcpyD2D(bSaved[i].mlpIn, m_dH, ksBytes, m_gpu.stream);
                gpuMemcpyD2D(bSaved[i].gatePre, m_dGate, size_t(K) * S * FFN * sizeof(uint16_t), m_gpu.stream);
                gpuMemcpyD2D(bSaved[i].upPre, m_dUp, size_t(K) * S * FFN * sizeof(uint16_t), m_gpu.stream);
            } else if (saveTop) {
                gpuMemcpyD2D(tSaved[i].mlpIn, m_dH, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                gpuMemcpyD2D(tSaved[i].gatePre, m_dGate, size_t(S) * FFN * sizeof(uint16_t), m_gpu.stream);
                gpuMemcpyD2D(tSaved[i].upPre, m_dUp, size_t(S) * FFN * sizeof(uint16_t), m_gpu.stream);
            }
            kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, m_dGate, N_tok * FFN);
            if (saveBand) gpuMemcpyD2D(bSaved[i].siluOut, m_dGate, size_t(K) * S * FFN * sizeof(uint16_t), m_gpu.stream);
            gpuLinearBF16(m_gpu, m_dGate, L.downProj, m_dProjOut, N_tok, D, FFN);
            if (inStrands && L.hasDelta) applyBaseDelta(L.dDown, m_dGate, m_dProjOut);
            if (pIdxRun > 0 && i >= loopStart && i < loopEnd) {
                const auto &ref = lRefs[i];
                int ws = wSlot(pIdxRun);
                const uint16_t *dA = params[ref.downA].paramBF16 + size_t(ws) * tRank * FFN;
                const uint16_t *dB = params[ref.downB].paramBF16 + size_t(ws) * D * tRank;
                uint16_t *tmpBuf = saveBand ? bSaved[i].downTmp : m_dTorusDeltaTmp;
                gpuLinearBF16(m_gpu, m_dGate, dA, tmpBuf, N_tok, tRank, FFN);
                gpuLinearBF16(m_gpu, tmpBuf, dB, m_dProjOut, N_tok, D, tRank, 1.0f, 1.0f);
            }
            kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);
        };

        const uint16_t *bridgeW = params[pIdx["torus.bridge_norm"]].paramBF16;
        const uint16_t *passEmbBase = params[pIdx["torus.pass_embed"]].paramBF16;
        const float *passGateBase = params[pIdx["torus.pass_gate"]].masterF32;
        const uint16_t *outABase = params[pIdx["torus.out_A"]].paramBF16;
        const uint16_t *outBBase = params[pIdx["torus.out_B"]].paramBF16;

        const float stepDt = (activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
        auto applyOutBlend = [&](int p, bool saveThis) {
            int ws = wSlot(p);
            if (saveThis) gpuMemcpyD2D(dPassDelta, m_dPartial, ksBytes, m_gpu.stream);
            kPerStrandGateBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial, passGateBase + size_t(ws) * K, 1, K, S, D, stepDt);
            uint16_t *normDst = saveThis ? dPassNorm : m_dNorm;
            uint16_t *midDst = saveThis ? dOutMid : m_dTorusDeltaTmp;
            kRmsNormBF16(m_gpu.stream, m_dPartial, nullptr, normDst, K * S, D, eps);
            gpuLinearBF16(m_gpu, normDst, outABase + size_t(ws) * outRank * D, midDst, K * S, outRank, D);
            gpuLinearBF16(m_gpu, midDst, outBBase + size_t(ws) * D * outRank, m_dTorusPrevPartial, K * S, D, outRank, stepDt, 1.0f);
        };

        for (const auto &br : blockRanges) {
            int bStart = br.first, bEnd = br.second;

            // Mode B ("torus"): right before L30, loop consensus back to L10
            if (mode == "torus" && inStrands && bStart == loopEnd) {
                for (int c = nCommBandEntry; c < nCommitted; ++c) gpuMemcpyD2D(m_dSavedCommitted[c], m_dCommitted[c], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, ksBytes, m_gpu.stream);
                int savedNComm = nCommitted;

                for (int p = 1; p < activePasses; ++p) {
                    kSumStackBF16(m_gpu.stream, m_dCommitted, savedNComm, m_dTorusPrevPartial, m_dStateSum, K * S * D);
                    runMergeW(m_dStateSum);
                    kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dStateSum, m_dTorusMerged, 1, K, S, D);
                    kBroadcastMergedToStrandsBF16(m_gpu.stream, m_dTorusMerged, m_dPartial2, 1, K, S, D);
                    if (p == trainPass) gpuMemcpyD2D(dReentrySrc, m_dPartial2, ksBytes, m_gpu.stream);
                    kRmsScaleMatchBF16(m_gpu.stream, m_dPartial2, m_dTorusEntry, bridgeW,
                                       passEmbBase + size_t(wSlot(p)) * D, m_dPartial, K * S, D, eps);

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
                            if (i != tbS && m_links.count(i - 1)) runLinkTrain(i - 1, nCommitted, p);
                            runTrainLayer(i, p, i == tbS, p == trainPass, false);
                        }
                        if (m_links.count(tbE - 1)) runLinkTrain(tbE - 1, nCommitted, p);
                    }
                    for (int c = nCommBandEntry; c < savedNComm; ++c) gpuMemcpyD2D(m_dCommitted[c], m_dSavedCommitted[c], ksBytes, m_gpu.stream);
                    nCommitted = savedNComm;
                    applyOutBlend(p, p == trainPass);
                }
                gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, ksBytes, m_gpu.stream);
            }

            if (bStart == loopEnd && inStrands) {
                kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, K * S * D);
                runMergeW(m_dStateSum);
                for (int c = 0; c < nCommitted; ++c) {
                    kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dCommitted[c], m_dPartial2, 1, K, S, D);
                    gpuMemcpyD2D(m_dCommitted[c], m_dPartial2, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                }
                kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dPartial, m_dPartial2, 1, K, S, D);
                gpuMemcpyD2D(m_dPartial, m_dPartial2, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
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
            nCommitted++;
            gpuMemsetZero(m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);

            for (int i = bStart; i < bEnd; ++i) {
                if (inStrands && i != bStart && m_links.count(i - 1)) runLinkTrain(i - 1, nCommitted, 0);
                runTrainLayer(i, 0, i == bStart, false, !inStrands && i >= loopEnd);
            }
            if (inStrands && m_links.count(bEnd - 1)) runLinkTrain(bEnd - 1, nCommitted, 0);

            // Mode A ("strand"): loop individual strands over [18..30) before L30 merge!
            if (mode == "strand" && inStrands && bStart == loopStart && bEnd == loopEnd) {
                int cSlot = nCommitted - 1;
                gpuMemcpyD2D(m_dSavedCommitted[cSlot], m_dCommitted[cSlot], ksBytes, m_gpu.stream);
                gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, ksBytes, m_gpu.stream);

                for (int p = 1; p < activePasses; ++p) {
                    kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dTorusPrevPartial, m_dStateSum, K * S * D);
                    if (p == trainPass) gpuMemcpyD2D(dReentrySrc, m_dStateSum, ksBytes, m_gpu.stream);
                    kRmsScaleMatchBF16(m_gpu.stream, m_dStateSum, m_dSavedCommitted[cSlot], bridgeW,
                                       passEmbBase + size_t(wSlot(p)) * D, m_dTorusReentry, K * S, D, eps);
                    gpuMemcpyD2D(m_dCommitted[cSlot], m_dTorusReentry, ksBytes, m_gpu.stream);
                    gpuMemsetZero(m_dPartial, ksBytes, m_gpu.stream);
                    for (int i = bStart; i < bEnd; ++i) {
                        if (i != bStart && m_links.count(i - 1)) runLinkTrain(i - 1, nCommitted, p);
                        runTrainLayer(i, p, false, p == trainPass, false);
                    }
                    if (m_links.count(bEnd - 1)) runLinkTrain(bEnd - 1, nCommitted, p);
                    gpuMemcpyD2D(m_dCommitted[cSlot], m_dSavedCommitted[cSlot], ksBytes, m_gpu.stream);
                    applyOutBlend(p, p == trainPass);
                }
                gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, ksBytes, m_gpu.stream);
            }
        }

        // Final route + RMSNorm + LM Head + Cross-Entropy Fwd/Bwd
        kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                         m_finalResQw, m_finalResWU, m_finalResSigma, dFinalHIn, S, D, rEnergy, eSteps, eps);
        kRmsNormBF16(m_gpu.stream, dFinalHIn, m_finalNormW, m_dNorm, S, D, eps);
        gpuLinearBF16ToF32(m_gpu, m_dNorm, m_embedW, dTrainLogit, S, V, D);
        kCrossEntropyFwdBwd(m_gpu.stream, dTrainLogit, dTargets, dDLogits, dLossSum, dValidCnt, S, V);

        float lossHost = 0.0f;
        int32_t vcHost = 1;
        gpuMemcpyD2H(&lossHost, dLossSum, sizeof(float), m_gpu.stream);
        gpuMemcpyD2H(&vcHost, dValidCnt, sizeof(int32_t), m_gpu.stream);

        // ── Exact Backward through L39..L30 -> StrandMerge -> Gate -> Toroidal Band ──
        gpuGemmBF16(m_gpu, false, false, dDLogits, m_embedW, dTmp1, S, D, V);
        kRmsNormBwdBF16(m_gpu.stream, dFinalHIn, m_finalNormW, dTmp1, dGradMerged, nullptr, S, D, eps);

        for (int i = m_cfg.numLayers - 1; i >= loopEnd; --i) {
            const auto &L = m_layers[i];
            const auto &ts = tSaved[i];
            gpuGemmBF16(m_gpu, false, false, dGradMerged, L.downProj, dTmp1, S, FFN, D);
            kSiluMulBwdBF16(m_gpu.stream, ts.gatePre, ts.upPre, dTmp1, dTmp2, dTmp3, S * FFN);
            gpuGemmBF16(m_gpu, false, false, dTmp2, L.gateProj, dTmp1, S, D, FFN, 1.0f, 0.0f);
            gpuGemmBF16(m_gpu, false, false, dTmp3, L.upProj, dTmp1, S, D, FFN, 1.0f, 1.0f);
            kRmsNormBwdBF16(m_gpu.stream, ts.mlpIn, L.ffnNorm, dTmp1, dTmp2, nullptr, S, D, eps);
            kAddInplaceBF16(m_gpu.stream, dGradMerged, dTmp2, S * D);
        }

        // Backward through StrandMerge.combine -> per-strand gradient dGradKS [K*S, D]
        kStrandCombineBwdInputBF16(m_gpu.stream, m_dMergeW, dGradMerged, dGradKS, 1, K, S, D);

        // Backward through per-strand gate blend + full-gradient out_A/out_B bridge (Euler stepDt-scaled!)
        auto &gateParam = params[pIdx["torus.pass_gate"]];
        kPerStrandGateBwdBF16(m_gpu.stream, dGradKS, dPassDelta,
                              gateParam.masterF32 + size_t(trainWSlot) * K,
                              dGradDelta, gateParam.gradF32 + size_t(trainWSlot) * K,
                              1, K, S, D, stepDt);
        {
            auto &pOA = params[pIdx["torus.out_A"]];
            auto &pOB = params[pIdx["torus.out_B"]];
            int N_ks_o = K * S;
            float *gOA = pOA.gradF32 + size_t(trainWSlot) * outRank * D;
            float *gOB = pOB.gradF32 + size_t(trainWSlot) * D * outRank;
            const uint16_t *wOA = pOA.paramBF16 + size_t(trainWSlot) * outRank * D;
            const uint16_t *wOB = pOB.paramBF16 + size_t(trainWSlot) * D * outRank;
            // gOB[D, outRank] += stepDt * (dGradKS^T @ dOutMid)
            gpuGemmBF16ToF32(m_gpu, true, false, dGradKS, dOutMid, gOB, D, outRank, N_ks_o, stepDt, 1.0f);
            // dOutMid[N_ks, outRank] = stepDt * (dGradKS @ wOB)
            gpuGemmBF16(m_gpu, false, false, dGradKS, wOB, dTmpR, N_ks_o, outRank, D, stepDt, 0.0f);
            // gOA[outRank, D] += dTmpR^T @ dPassNorm
            gpuGemmBF16ToF32(m_gpu, true, false, dTmpR, dPassNorm, gOA, outRank, D, N_ks_o, 1.0f, 1.0f);
            // dPassNorm = dTmpR @ wOA -> RMSNormBwd -> add into dGradDelta!
            gpuGemmBF16(m_gpu, false, false, dTmpR, wOA, dTmp1, N_ks_o, D, outRank);
            kRmsNormBwdBF16(m_gpu.stream, dPassDelta, nullptr, dTmp1, dTmp2, nullptr, N_ks_o, D, eps);
            kAddInplaceBF16(m_gpu.stream, dGradDelta, dTmp2, N_ks_o * D);
        }

        // Backward through looped band layers [loopEnd-1 .. loopStart] updating torus.down_A/B & torus.o_A/B!
        int N_ks = K * S;
        for (int i = loopEnd - 1; i >= loopStart; --i) {
            const auto &L = m_layers[i];
            const auto &bs = bSaved[i];
            const auto &ref = lRefs[i];

            // 1. torus.down_A/B backward
            auto &pDA = params[ref.downA];
            auto &pDB = params[ref.downB];
            float *gDA = pDA.gradF32 + size_t(trainWSlot) * tRank * FFN;
            float *gDB = pDB.gradF32 + size_t(trainWSlot) * D * tRank;
            const uint16_t *wDA = pDA.paramBF16 + size_t(trainWSlot) * tRank * FFN;
            const uint16_t *wDB = pDB.paramBF16 + size_t(trainWSlot) * D * tRank;

            gpuGemmBF16ToF32(m_gpu, true, false, dGradDelta, bs.downTmp, gDB, D, tRank, N_ks, 1.0f, 1.0f);
            gpuGemmBF16(m_gpu, false, false, dGradDelta, wDB, dTmpR, N_ks, tRank, D);
            gpuGemmBF16ToF32(m_gpu, true, false, dTmpR, bs.siluOut, gDA, tRank, FFN, N_ks, 1.0f, 1.0f);

            // Propagate through SwiGLU MLP into residual stream
            gpuGemmBF16(m_gpu, false, false, dGradDelta, L.downProj, dTmp1, N_ks, FFN, D, 1.0f, 0.0f);
            gpuGemmBF16(m_gpu, false, false, dTmpR, wDA, dTmp1, N_ks, FFN, tRank, 1.0f, 1.0f);
            kSiluMulBwdBF16(m_gpu.stream, bs.gatePre, bs.upPre, dTmp1, dTmp2, dTmp3, N_ks * FFN);
            gpuGemmBF16(m_gpu, false, false, dTmp2, L.gateProj, dTmp1, N_ks, D, FFN, 1.0f, 0.0f);
            gpuGemmBF16(m_gpu, false, false, dTmp3, L.upProj, dTmp1, N_ks, D, FFN, 1.0f, 1.0f);
            kRmsNormBwdBF16(m_gpu.stream, bs.mlpIn, L.ffnNorm, dTmp1, dTmp2, nullptr, N_ks, D, eps);
            kAddInplaceBF16(m_gpu.stream, dGradDelta, dTmp2, N_ks * D);

            // 2. torus.o_A/B backward
            auto &pOA = params[ref.oA];
            auto &pOB = params[ref.oB];
            float *gOA = pOA.gradF32 + size_t(trainWSlot) * tRank * D;
            float *gOB = pOB.gradF32 + size_t(trainWSlot) * D * tRank;
            const uint16_t *wOB = pOB.paramBF16 + size_t(trainWSlot) * D * tRank;
            gpuGemmBF16ToF32(m_gpu, true, false, dGradDelta, bs.oTmp, gOB, D, tRank, N_ks, 1.0f, 1.0f);
            gpuGemmBF16(m_gpu, false, false, dGradDelta, wOB, dTmpR, N_ks, tRank, D);
            gpuGemmBF16ToF32(m_gpu, true, false, dTmpR, bs.attnOut, gOA, tRank, D, N_ks, 1.0f, 1.0f);
        }

        // 3. Re-entry pass_embed & bridge_norm gradients
        kAccumStrandEmbedGrad(m_gpu.stream, dGradDelta,
                              params[pIdx["torus.pass_embed"]].gradF32 + size_t(trainWSlot) * D,
                              1, 1, N_ks, D);
        kRmsNormBwdBF16(m_gpu.stream, dReentrySrc, bridgeW, dGradDelta, dTmp1,
                        params[pIdx["torus.bridge_norm"]].gradF32, N_ks, D, eps);

        // Global grad norm clip + AdamW step
        gpuMemsetZero(dGradNormSq, sizeof(float), m_gpu.stream);
        for (const auto &tp : params) kGradNormSqF32(m_gpu.stream, tp.gradF32, dGradNormSq, tp.numel);
        float normSqHost = 0.0f;
        gpuMemcpyD2H(&normSqHost, dGradNormSq, sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);

        float gNorm = std::sqrt(std::max(0.0f, normSqHost));
        float clipScale = (gNorm > 1.0f) ? (1.0f / gNorm) : 1.0f;
        int warmup = std::max(4, nSteps / 10);
        float lrMult = (step <= warmup)
            ? (float(step) / float(warmup))
            : (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * float(step - warmup) / float(std::max(1, nSteps - warmup)))));
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));

        for (auto &tp : params) {
            float lr = (tp.isGate ? tcfg.gateLr : tcfg.lr) * lrMult;
            kAdamWStepF32(m_gpu.stream, tp.masterF32, tp.paramBF16, tp.gradF32, tp.mState, tp.vState,
                          tp.numel, lr, 0.9f, 0.999f, 1e-8f, tp.weightDecay ? 0.01f : 0.0f, bc1, bc2, clipScale);
        }

        lastLoss = (vcHost > 0) ? (double(lossHost) / double(vcHost)) : 0.0;
        if (step == 1 || step % 20 == 0 || step == nSteps) {
            std::vector<float> gHost(size_t(weightSlots) * K);
            gpuMemcpyD2H(gHost.data(), gateParam.masterF32, gHost.size() * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::string gStr;
            for (int k = 0; k < K; ++k) {
                if (k) gStr += ",";
                char buf[16];
                snprintf(buf, sizeof(buf), "%.3f", std::tanh(gHost[size_t(1) * K + k]));
                gStr += buf;
            }
            emitProg("train", step, nSteps, lastLoss,
                     "[" + mode + " N=" + std::to_string(maxPasses) + "] step " + std::to_string(step) + "/" +
                     std::to_string(nSteps) + " · loss=" + std::to_string(lastLoss).substr(0, 6) + " · gates=[" + gStr + "]");
        }
    }

    cleanup();

    if (cancelFlag.load()) {
        for (auto &tp : params) freeTParam(tp);
        result["ok"] = false;
        result["error"] = "Cancelled";
        return result;
    }

    // 5. Save complete toroidal checkpoint to checkpoints/<outputName>/
    std::string outDir = m_repoRoot + "/checkpoints/" + tcfg.outputName;
    QDir().mkpath(QString::fromStdString(outDir));

    SafeTensorsFile baseSt;
    std::string stErr;
    if (!baseSt.open(m_modelPath + "/model.safetensors", &stErr)) {
        for (auto &tp : params) freeTParam(tp);
        result["ok"] = false;
        result["error"] = QString::fromStdString("Cannot reopen base safetensors: " + stErr);
        return result;
    }

    std::vector<std::vector<uint16_t>> ownedBf;
    std::vector<std::vector<float>> ownedF32;
    std::vector<WriteTensor> writeList;
    std::unordered_map<std::string, bool> written;

    // Copy trained torus.* tensors from GPU
    QJsonArray gatesJson;
    for (auto &tp : params) {
        if (tp.dtype == "F32") {
            std::vector<float> buf(tp.numel);
            gpuMemcpyD2H(buf.data(), tp.masterF32, size_t(tp.numel) * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
            if (tp.name == "torus.pass_gate") {
                for (float v : buf) gatesJson.append(std::round(double(std::tanh(v)) * 10000.0) / 10000.0);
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

    // Copy all frozen base tensors zero-copy straight from base mmap
    for (const auto &k : baseSt.keys()) {
        if (written.count(k)) continue;
        const TensorMeta *m = baseSt.meta(k);
        writeList.push_back({k, m->dtype, m->shape, baseSt.dataPtr(k), m->nbytes});
    }

    std::string wErr;
    if (!writeSafeTensors(outDir + "/model.safetensors", writeList, &wErr)) {
        result["ok"] = false;
        result["error"] = QString::fromStdString("Save failed: " + wErr);
        return result;
    }

    QJsonObject newCfg = m_cfg.rawJson;
    newCfg["torus_mode"] = QString::fromStdString(mode);
    newCfg["torus_passes"] = maxPasses;
    newCfg["torus_start"] = loopStart;
    newCfg["torus_end"] = loopEnd;
    newCfg["torus_delta_rank"] = tRank;
    newCfg["torus_euler_scale"] = true;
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
        meta["torus_mode"] = QString::fromStdString(mode);
        meta["torus_passes"] = maxPasses;
        meta["role"] = QString::fromStdString("torus-" + mode);
        meta["memory_policy"] = QString::fromStdString("shared");
        QFile f(QString::fromStdString(outDir + "/braid_meta.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(meta).toJson(QJsonDocument::Indented));
    }

    double trainSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Release lock before reloading & evaluating matched-depth N-pass held-out PPL!
    m_mutex.unlock();
    std::string reloadErr;
    loadModel("local:" + tcfg.outputName, &reloadErr);
    double ppl1 = evalPerplexity(valChunks, 1, mode);
    double pplN = evalPerplexity(valChunks, maxPasses, mode);
    m_mutex.lock();

    emitProg("done", nSteps, nSteps, lastLoss,
             "Saved '" + tcfg.outputName + "' (" + mode + " N=" + std::to_string(maxPasses) + ") in " +
             std::to_string(int(trainSec)) + "s | Matched Val PPL: 1-pass=" + std::to_string(ppl1) +
             ", " + std::to_string(maxPasses) + "-pass=" + std::to_string(pplN));

    result["ok"] = true;
    result["output_name"] = QString::fromStdString(tcfg.outputName);
    result["mode"] = QString::fromStdString(mode);
    result["passes"] = maxPasses;
    result["train_s"] = std::round(trainSec * 10.0) / 10.0;
    result["final_loss"] = std::round(lastLoss * 10000.0) / 10000.0;
    result["val_ppl_1pass"] = std::round(ppl1 * 1000.0) / 1000.0;
    result["val_ppl_matched"] = std::round(pplN * 1000.0) / 1000.0;
    result["gates"] = gatesJson;
    return result;
}

// ── Comprehensive Toroidal Failure-Horizon & Capability Benchmark Suite ───────

QJsonObject BraidEngine::runToroidalBenchmark(const std::vector<int> &passList,
                                              const std::string &overrideMode) {
    QJsonObject report;
    if (!m_loaded) {
        report["error"] = "No model loaded";
        return report;
    }

    const std::string mode = !overrideMode.empty() ? overrideMode
                           : (m_cfg.torusMode != "none" ? m_cfg.torusMode : "torus");
    const int K = std::max(1, m_cfg.strandK);
    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;
    const bool useStrands = (m_cfg.strandK > 0);

    // 1. Strictly Out-of-Distribution (OOD) passages (never touched in training!)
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
    };

    std::vector<std::vector<int32_t>> oodChunks;
    for (const char *txt : kOodPassages) {
        auto ids = m_tok.encode(txt);
        if (ids.size() >= 12) oodChunks.push_back(std::move(ids));
    }

    // 2. Science, Logic & Commonsense Multiple-Choice Questions (24 items, exact length-normalized log-prob)
    struct McqItem { const char *prompt; std::vector<const char *> choices; int gold; };
    static const std::vector<McqItem> kMcq = {
        {"Question: Which gas do plants primarily absorb from the atmosphere for photosynthesis?\nAnswer:",
         {" oxygen", " nitrogen", " carbon dioxide", " helium"}, 2},
        {"Question: What is the chemical symbol for gold?\nAnswer:",
         {" Ag", " Au", " Gd", " Fe"}, 1},
        {"Question: Which planet in our solar system is known as the Red Planet?\nAnswer:",
         {" Venus", " Mars", " Jupiter", " Mercury"}, 1},
        {"Question: Water boils at sea level at approximately what temperature in Celsius?\nAnswer:",
         {" 50 degrees", " 100 degrees", " 212 degrees", " 0 degrees"}, 1},
        {"Question: Which organ pumps blood throughout the human body?\nAnswer:",
         {" the liver", " the lungs", " the heart", " the kidney"}, 2},
        {"Question: If a triangle has sides 3, 4, and 5, what kind of triangle is it?\nAnswer:",
         {" an equilateral triangle", " a right triangle", " an obtuse triangle", " a regular triangle"}, 1},
        {"Question: Which force keeps planets in orbit around the Sun?\nAnswer:",
         {" magnetism", " friction", " gravity", " buoyancy"}, 2},
        {"Question: What is the capital city of Japan?\nAnswer:",
         {" Kyoto", " Osaka", " Tokyo", " Seoul"}, 2},
        {"Question: Sound travels fastest through which medium?\nAnswer:",
         {" vacuum", " air", " water", " solid steel"}, 3},
        {"Question: Which subatomic particle carries a negative electric charge?\nAnswer:",
         {" proton", " neutron", " electron", " photon"}, 2},
        {"Question: When you drop an ice cube into a glass of warm water, the ice will\nAnswer:",
         {" freeze the room", " melt into liquid water", " turn into solid iron", " sink like lead"}, 1},
        {"Question: A person who repairs electrical wiring in buildings is called\nAnswer:",
         {" a baker", " an electrician", " a librarian", " a botanist"}, 1},
        {"Question: If all roses are flowers and some flowers fade quickly, then\nAnswer:",
         {" every rose is a flower", " no roses are flowers", " all flowers are roses", " roses never grow"}, 0},
        {"Question: Which continent is the Sahara Desert located on?\nAnswer:",
         {" Asia", " South America", " Africa", " Australia"}, 2},
        {"Question: In binary notation, what decimal number does 1010 represent?\nAnswer:",
         {" 5", " 8", " 10", " 12"}, 2},
        {"Question: What instrument measures atmospheric pressure?\nAnswer:",
         {" thermometer", " barometer", " compass", " microscope"}, 1},
        {"Question: Which metal is liquid at standard room temperature?\nAnswer:",
         {" iron", " copper", " mercury", " aluminum"}, 2},
        {"Question: The Great Wall was built primarily in which country?\nAnswer:",
         {" India", " China", " Egypt", " Greece"}, 1},
        {"Question: Which vitamin is produced when human skin is exposed to sunlight?\nAnswer:",
         {" Vitamin A", " Vitamin C", " Vitamin D", " Vitamin K"}, 2},
        {"Question: If today is Tuesday, what day of the week will it be in three days?\nAnswer:",
         {" Thursday", " Friday", " Saturday", " Monday"}, 1},
        {"Question: What is the largest ocean on Earth?\nAnswer:",
         {" Atlantic Ocean", " Indian Ocean", " Arctic Ocean", " Pacific Ocean"}, 3},
        {"Question: Which layer of Earth lies directly beneath the crust?\nAnswer:",
         {" the mantle", " the inner core", " the stratosphere", " the glacier"}, 0},
        {"Question: In computing, RAM stands for\nAnswer:",
         {" Read Always Memory", " Random Access Memory", " Rapid Array Module", " Remote Archive Mode"}, 1},
        {"Question: If Alice is taller than Bob, and Bob is taller than Carol, then who is the shortest?\nAnswer:",
         {" Alice", " Bob", " Carol", " both Alice and Bob"}, 2},
    };

    // 3. In-Context Associative Recall & Multi-Hop Deduction (12 exact-token probes)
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
    };

    // 4. Greedy generation collapse prompts (64 tokens each -> Distinct-3gram + tok/s + RankMe)
    static const std::vector<const char *> kGenPrompts = {
        "In analytical mechanics, the principle of stationary action states that",
        "The lighthouse keeper opened the heavy iron door and stepped into",
        "To prevent deadlocks in a multi-threaded C++ server, engineers typically",
        "Scientists studying exoplanet atmospheres use transmission spectroscopy to",
    };

    // Helper: length-normalized log-prob of continuation ids given prompt ids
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

    fprintf(stdout, "\n%-6s | %-8s | %-9s | %-9s | %-8s | %-7s | %-7s | %-8s | %s\n",
            "PASS", "OOD PPL", "MCQ Acc", "Recall@1", "RecProb", "Dist-3", "RankMe", "Aniso", "tok/s");
    fprintf(stdout, "-------+----------+-----------+-----------+----------+---------+---------+----------+--------\n");
    fflush(stdout);

    for (int p : passList) {
        std::string mUse = (p <= 1) ? "none" : mode;

        // 1. OOD PPL
        double oodPpl = evalPerplexity(oodChunks, p, mUse);

        // Set live loop control for MCQ, Recall, and Generation
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_ctrl.loopPasses = p;
            m_ctrl.loopMode = mUse;
        }

        // 2. MCQ Accuracy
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

        // 3. Associative Recall
        int recTop1 = 0;
        double recProbSum = 0.0;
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
            float mx = *std::max_element(lg, lg + V);
            double sumE = 0.0;
            int argmax = 0;
            for (int v = 0; v < V; ++v) {
                sumE += std::exp(double(lg[v] - mx));
                if (lg[v] > lg[argmax]) argmax = v;
            }
            double prob = std::exp(double(lg[tgt] - mx)) / sumE;
            recProbSum += prob;
            if (argmax == tgt) recTop1++;
        }
        double recAcc = 100.0 * double(recTop1) / double(kRecall.size());
        double recMeanP = recProbSum / double(kRecall.size());

        // 4. Greedy Generation Distinct-3gram + RankMe + Anisotropy + tok/s
        double dist3Sum = 0.0, rankMeSum = 0.0, anisoSum = 0.0, tpsSum = 0.0;
        int nGenRuns = 0;
        for (const char *gp : kGenPrompts) {
            QJsonObject wReq;
            wReq["prompt"] = gp;
            wReq["mode"] = "fronted";
            wReq["max_tokens"] = 64;
            wReq["temperature"] = 0.0;
            wReq["repetition_penalty"] = 1.0; // PURE greedy (no rep penalty!) so any repetition collapse is exposed honestly!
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
            anisoSum += hlth.value("anisotropy").toDouble();
            tpsSum += wOut.value("tok_per_s").toDouble();
            nGenRuns++;
        }
        double dist3 = nGenRuns ? (dist3Sum / nGenRuns) : 0.0;
        double rankMe = nGenRuns ? (rankMeSum / nGenRuns) : 0.0;
        double aniso = nGenRuns ? (anisoSum / nGenRuns) : 0.0;
        double tps = nGenRuns ? (tpsSum / nGenRuns) : 0.0;

        fprintf(stdout, "%-6d | %-8.3f | %6.1f%%   | %6.1f%%   | %-8.4f | %-7.3f | %-7.2f | %-8.3f | %.1f\n",
                p, oodPpl, mcqAcc, recAcc, recMeanP, dist3, rankMe, aniso, tps);
        fflush(stdout);

        QJsonObject row;
        row["passes"] = p;
        row["ood_ppl"] = std::round(oodPpl * 1000.0) / 1000.0;
        row["mcq_acc"] = std::round(mcqAcc * 10.0) / 10.0;
        row["recall_acc"] = std::round(recAcc * 10.0) / 10.0;
        row["recall_prob"] = std::round(recMeanP * 10000.0) / 10000.0;
        row["distinct_3"] = std::round(dist3 * 1000.0) / 1000.0;
        row["rankme"] = std::round(rankMe * 100.0) / 100.0;
        row["anisotropy"] = std::round(aniso * 1000.0) / 1000.0;
        row["tok_per_s"] = std::round(tps * 10.0) / 10.0;
        rows.append(row);
    }

    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_ctrl = savedCtrl;
    }

    report["revision"] = QString::fromStdString(m_revision);
    report["mode"] = QString::fromStdString(mode);
    report["trained_passes"] = m_torus.present ? m_torus.maxPasses : 1;
    report["results"] = rows;
    return report;
}

} // namespace braid
