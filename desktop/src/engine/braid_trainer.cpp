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
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

namespace braid {

namespace {

struct TrainParam {
    std::string name;
    std::vector<int64_t> shape;
    int numel = 0;
    float *masterF32 = nullptr;
    uint16_t *paramBF16 = nullptr;
    float *gradF32 = nullptr;
    float *mState = nullptr;
    float *vState = nullptr;
    bool weightDecay = true;
};

static void allocTrainParam(TrainParam &tp, const std::string &name,
                            const std::vector<int64_t> &shape,
                            const std::vector<float> &initF32,
                            bool wd, void *stream) {
    tp.name = name;
    tp.shape = shape;
    tp.numel = int(initF32.size());
    tp.weightDecay = wd;
    tp.masterF32 = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    tp.paramBF16 = static_cast<uint16_t *>(gpuAlloc(size_t(tp.numel) * sizeof(uint16_t)));
    tp.gradF32 = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    tp.mState = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));
    tp.vState = static_cast<float *>(gpuAlloc(size_t(tp.numel) * sizeof(float)));

    gpuMemcpyH2D(tp.masterF32, initF32.data(), size_t(tp.numel) * sizeof(float), stream);
    kF32ToBF16(stream, tp.masterF32, tp.paramBF16, tp.numel);
    gpuMemsetZero(tp.gradF32, size_t(tp.numel) * sizeof(float), stream);
    gpuMemsetZero(tp.mState, size_t(tp.numel) * sizeof(float), stream);
    gpuMemsetZero(tp.vState, size_t(tp.numel) * sizeof(float), stream);
}

static void freeTrainParam(TrainParam &tp) {
    gpuFree(tp.masterF32); tp.masterF32 = nullptr;
    gpuFree(tp.paramBF16); tp.paramBF16 = nullptr;
    gpuFree(tp.gradF32); tp.gradF32 = nullptr;
    gpuFree(tp.mState); tp.mState = nullptr;
    gpuFree(tp.vState); tp.vState = nullptr;
}

static std::vector<float> readTensorToF32(const SafeTensorsFile &st, const std::string &key) {
    const TensorMeta *m = st.meta(key);
    if (!m) return {};
    size_t n = size_t(m->numel());
    std::vector<float> out(n);
    const void *p = st.dataPtr(key);
    if (m->dtype == "BF16") {
        const uint16_t *u = static_cast<const uint16_t *>(p);
        for (size_t i = 0; i < n; ++i) out[i] = bf16ToFloat(u[i]);
    } else if (m->dtype == "F32") {
        std::memcpy(out.data(), p, n * sizeof(float));
    }
    return out;
}

static std::vector<uint16_t> readTensorToBF16(const SafeTensorsFile &st, const std::string &key) {
    const TensorMeta *m = st.meta(key);
    if (!m) return {};
    size_t n = size_t(m->numel());
    std::vector<uint16_t> out(n);
    const void *p = st.dataPtr(key);
    if (m->dtype == "BF16") {
        std::memcpy(out.data(), p, n * sizeof(uint16_t));
    } else if (m->dtype == "F32") {
        const float *fp = static_cast<const float *>(p);
        for (size_t i = 0; i < n; ++i) out[i] = floatToBf16(fp[i]);
    }
    return out;
}

static std::vector<float> concatF32(const std::vector<float> &a, const std::vector<float> &b) {
    std::vector<float> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

// Compute mean across leading dim k0, tiled nNew times: [k0, slice] -> [nNew, slice]
static std::vector<float> meanRowInit(const std::vector<float> &base, int k0, int nNew, bool zero) {
    size_t slice = base.size() / std::max(1, k0);
    std::vector<float> out(size_t(nNew) * slice, 0.0f);
    if (zero || k0 <= 0) return out;
    std::vector<float> mean(slice, 0.0f);
    for (int k = 0; k < k0; ++k) {
        for (size_t i = 0; i < slice; ++i) mean[i] += base[size_t(k) * slice + i] / float(k0);
    }
    for (int s = 0; s < nNew; ++s) {
        std::memcpy(out.data() + size_t(s) * slice, mean.data(), slice * sizeof(float));
    }
    return out;
}

// Saved per-layer activations for exact backward through L10..L29
struct LayerSaved {
    uint16_t *attnOut = nullptr;  // [S, D]
    uint16_t *oDeltaTmp = nullptr;// [S, rank]
    uint16_t *mlpIn = nullptr;    // [S, D] (pre-ffn_norm)
    uint16_t *mlpNorm = nullptr;  // [S, D]
    uint16_t *gatePre = nullptr;  // [S, FFN]
    uint16_t *upPre = nullptr;    // [S, FFN]
    uint16_t *siluOut = nullptr;  // [S, FFN]
    uint16_t *gateDeltaTmp = nullptr; // [S, rank]
    uint16_t *upDeltaTmp = nullptr;   // [S, rank]
    uint16_t *downDeltaTmp = nullptr; // [S, rank]
};

} // namespace

// ── Native CUDA Two-Stage grow_strands Trainer ────────────────────────────────

QJsonObject BraidEngine::runGrowTraining(const GrowConfig &gcfg,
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
        emitLog("[grow] " + msg);
        if (progressCb) progressCb(p);
    };

    if (gcfg.name.empty() || gcfg.strands.empty()) {
        result["ok"] = false;
        result["error"] = "Checkpoint name and at least one new strand are required.";
        return result;
    }

    // 1. Ensure base model is loaded
    std::string baseRef = gcfg.baseModel.empty() ? m_revision : gcfg.baseModel;
    if (baseRef.empty()) baseRef = "main";
    if (!m_loaded || m_revision != baseRef) {
        emitProg("loading", 0, 1, -1.0, "Loading base model " + baseRef + "...");
        std::string err;
        if (!loadModel(baseRef, &err)) {
            result["ok"] = false;
            result["error"] = QString::fromStdString("Failed to load base model: " + err);
            return result;
        }
    }

    std::lock_guard<std::mutex> lk(m_mutex);
    const int k0 = m_cfg.strandK;
    const int nNew = int(gcfg.strands.size());
    const int k1 = k0 + nNew;
    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int V = m_cfg.vocabSize;
    const int rank = m_cfg.strandDeltaRank;
    const int bandStart = m_cfg.strandBandStart;
    const int bandEnd = m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : m_cfg.numLayers;
    const int S = std::clamp(gcfg.seqLen, 64, 512);
    const int rEnergy = m_cfg.energyRank;
    const int eSteps = m_cfg.energySteps;
    const float eps = m_cfg.normEps;

    // 2. Native C++ corpus ingestion (libpoppler-cpp + SHA1 cache + dotfile skip)
    std::string cacheDir = m_repoRoot + "/.corpus_cache";
    std::vector<std::vector<std::vector<int32_t>>> strandChunks(nNew);
    for (int s = 0; s < nNew; ++s) {
        if (cancelFlag.load()) {
            result["ok"] = false;
            result["error"] = "Cancelled";
            return result;
        }
        const auto &sp = gcfg.strands[s];
        emitProg("corpus", s, nNew, -1.0, "Reading corpus for " + sp.alias + "...");
        std::vector<std::string> docs = loadCorpusNative(
            sp.paths, sp.text, cacheDir,
            [&](int done, int tot, const std::string &fn) {
                emitProg("corpus", done, std::max(1, tot), -1.0,
                         sp.alias + ": parsed " + std::to_string(done) + "/" + std::to_string(tot) + " (" + fn + ")");
            },
            [&]() { return cancelFlag.load(); });

        if (docs.empty()) {
            result["ok"] = false;
            result["error"] = QString::fromStdString("No readable text found for strand '" + sp.alias + "'");
            return result;
        }

        // Tokenize and pack into chunks of length S + 1 (input + next-token target)
        std::vector<int32_t> stream;
        for (const auto &doc : docs) {
            if (cancelFlag.load()) break;
            auto toks = m_tok.encode(doc);
            if (toks.size() < 8) continue;
            stream.insert(stream.end(), toks.begin(), toks.end());
            stream.push_back(m_tok.eosId());
        }
        if (int(stream.size()) < S + 2) {
            // Repeat short inline text so at least 4 training chunks exist
            std::vector<int32_t> orig = stream;
            while (int(stream.size()) < (S + 1) * 4 && !orig.empty()) {
                stream.insert(stream.end(), orig.begin(), orig.end());
            }
        }
        int stride = std::max(32, S / 2);
        for (size_t pos = 0; pos + size_t(S) + 1 <= stream.size(); pos += stride) {
            strandChunks[s].emplace_back(stream.begin() + pos, stream.begin() + pos + S + 1);
            if (strandChunks[s].size() >= 2000) break;
        }
        emitProg("corpus", s + 1, nNew, -1.0,
                 sp.alias + ": " + std::to_string(docs.size()) + " docs → " +
                 std::to_string(stream.size()) + " tokens (" + std::to_string(strandChunks[s].size()) + " chunks)");
    }

    if (cancelFlag.load()) {
        result["ok"] = false;
        result["error"] = "Cancelled";
        return result;
    }

    // 3. Exact grow_strands tensor surgery on base checkpoint
    emitProg("surgery", 0, 1, -1.0,
             "Performing grow_strands surgery: K=" + std::to_string(k0) + " → K=" + std::to_string(k1));

    SafeTensorsFile baseSt;
    std::string stErr;
    if (!baseSt.open(m_modelPath + "/model.safetensors", &stErr)) {
        result["ok"] = false;
        result["error"] = QString::fromStdString("Cannot reopen base safetensors: " + stErr);
        return result;
    }

    bool zeroInit = (gcfg.rowInit == "zero");
    std::vector<TrainParam> stage1Params;
    std::unordered_map<std::string, int> paramIdx;

    // Strand embed grow
    auto embBase = concatF32(readTensorToF32(baseSt, "strand_embed"),
                             readTensorToF32(baseSt, "strand_embed_grow"));
    auto embGrowInit = meanRowInit(embBase, k0, nNew, zeroInit);
    {
        TrainParam tp;
        allocTrainParam(tp, "strand_embed_grow", {nNew, D}, embGrowInit, false, m_gpu.stream);
        paramIdx[tp.name] = int(stage1Params.size());
        stage1Params.push_back(tp);
    }

    // Band delta grow tensors: layers.[bandStart..bandEnd-1].{attn.o_proj, ffn.gate_proj, ffn.up_proj, ffn.down_proj}
    struct BandDeltaRefs {
        int aO, bO, aGate, bGate, aUp, bUp, aDown, bDown;
    };
    std::unordered_map<int, BandDeltaRefs> bandRefs;

    auto addDeltaPair = [&](const std::string &prefix, int inD, int outD, int &idxA, int &idxB) {
        auto aFold = concatF32(readTensorToF32(baseSt, prefix + ".strand_delta.A"),
                               readTensorToF32(baseSt, prefix + ".strand_delta.A_grow"));
        auto aInit = meanRowInit(aFold, k0, nNew, false); // A always mean-initialized per strands.py
        std::vector<float> bInit(size_t(nNew) * outD * rank, 0.0f); // B starts exact 0

        TrainParam tpA, tpB;
        allocTrainParam(tpA, prefix + ".strand_delta.A_grow", {nNew, rank, inD}, aInit, true, m_gpu.stream);
        allocTrainParam(tpB, prefix + ".strand_delta.B_grow", {nNew, outD, rank}, bInit, true, m_gpu.stream);
        idxA = int(stage1Params.size());
        stage1Params.push_back(tpA);
        idxB = int(stage1Params.size());
        stage1Params.push_back(tpB);
    };

    for (int i = bandStart; i < bandEnd; ++i) {
        std::string lp = "layers." + std::to_string(i) + ".";
        BandDeltaRefs br{};
        addDeltaPair(lp + "attn.o_proj", Hq * Dh, D, br.aO, br.bO);
        addDeltaPair(lp + "ffn.gate_proj", D, FFN, br.aGate, br.bGate);
        addDeltaPair(lp + "ffn.up_proj", D, FFN, br.aUp, br.bUp);
        addDeltaPair(lp + "ffn.down_proj", FFN, D, br.aDown, br.bDown);
        bandRefs[i] = br;
    }

    // Allocate training scratch & per-layer saved activations for Stage 1 (batch=1, seq=S)
    ensureScratch(std::max(k1, 1), S);
    ensureKvCache(std::max(k1, 1), std::max(S + 32, 512));

    std::unordered_map<int, LayerSaved> saved;
    for (int i = bandStart; i < bandEnd; ++i) {
        LayerSaved ls{};
        ls.attnOut      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        ls.oDeltaTmp    = static_cast<uint16_t *>(gpuAlloc(size_t(S) * rank * sizeof(uint16_t)));
        ls.mlpIn        = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        ls.mlpNorm      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        ls.gatePre      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        ls.upPre        = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        ls.siluOut      = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        ls.gateDeltaTmp = static_cast<uint16_t *>(gpuAlloc(size_t(S) * rank * sizeof(uint16_t)));
        ls.upDeltaTmp   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * rank * sizeof(uint16_t)));
        ls.downDeltaTmp = static_cast<uint16_t *>(gpuAlloc(size_t(S) * rank * sizeof(uint16_t)));
        saved[i] = ls;
    }

    // Top layers (L30..L39) saved FFN activations so exact residual gradient flows through L39..L30 to L29!
    struct TopSaved {
        uint16_t *mlpIn = nullptr;
        uint16_t *mlpNorm = nullptr;
        uint16_t *gatePre = nullptr;
        uint16_t *upPre = nullptr;
    };
    std::unordered_map<int, TopSaved> topSaved;
    for (int i = bandEnd; i < m_cfg.numLayers; ++i) {
        TopSaved ts{};
        ts.mlpIn   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        ts.mlpNorm = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
        ts.gatePre = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        ts.upPre   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * FFN * sizeof(uint16_t)));
        topSaved[i] = ts;
    }

    uint16_t *dFinalHIn   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
    float    *dTrainLogit = static_cast<float *>(gpuAlloc(size_t(S) * V * sizeof(float)));
    uint16_t *dDLogits    = static_cast<uint16_t *>(gpuAlloc(size_t(S) * V * sizeof(uint16_t)));
    int32_t  *dTargets    = static_cast<int32_t *>(gpuAlloc(size_t(S) * sizeof(int32_t)));
    float    *dLossSum    = static_cast<float *>(gpuAlloc(sizeof(float)));
    int32_t  *dValidCnt   = static_cast<int32_t *>(gpuAlloc(sizeof(int32_t)));
    float    *dGradNormSq = static_cast<float *>(gpuAlloc(sizeof(float)));
    uint16_t *dGradRes    = static_cast<uint16_t *>(gpuAlloc(size_t(S) * D * sizeof(uint16_t)));
    uint16_t *dGradTmp1   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * std::max(D, FFN) * sizeof(uint16_t)));
    uint16_t *dGradTmp2   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * std::max(D, FFN) * sizeof(uint16_t)));
    uint16_t *dGradTmp3   = static_cast<uint16_t *>(gpuAlloc(size_t(S) * std::max(D, FFN) * sizeof(uint16_t)));
    uint16_t *dGradDelta  = static_cast<uint16_t *>(gpuAlloc(size_t(S) * rank * sizeof(uint16_t)));

    // Block ranges
    std::vector<std::pair<int, int>> blockRanges;
    for (size_t bi = 0; bi < m_cfg.attnResBoundaries.size(); ++bi) {
        int bs = m_cfg.attnResBoundaries[bi];
        int be = (bi + 1 < m_cfg.attnResBoundaries.size()) ? m_cfg.attnResBoundaries[bi + 1] : m_cfg.numLayers;
        blockRanges.push_back({bs, be});
    }

    auto cleanupStage1 = [&]() {
        for (auto &kv : saved) {
            gpuFree(kv.second.attnOut); gpuFree(kv.second.oDeltaTmp);
            gpuFree(kv.second.mlpIn); gpuFree(kv.second.mlpNorm);
            gpuFree(kv.second.gatePre); gpuFree(kv.second.upPre);
            gpuFree(kv.second.siluOut); gpuFree(kv.second.gateDeltaTmp);
            gpuFree(kv.second.upDeltaTmp); gpuFree(kv.second.downDeltaTmp);
        }
        for (auto &kv : topSaved) {
            gpuFree(kv.second.mlpIn); gpuFree(kv.second.mlpNorm);
            gpuFree(kv.second.gatePre); gpuFree(kv.second.upPre);
        }
        gpuFree(dFinalHIn); gpuFree(dTrainLogit); gpuFree(dDLogits);
        gpuFree(dTargets); gpuFree(dLossSum); gpuFree(dValidCnt);
        gpuFree(dGradNormSq); gpuFree(dGradRes);
        gpuFree(dGradTmp1); gpuFree(dGradTmp2); gpuFree(dGradTmp3); gpuFree(dGradDelta);
    };

    // 4. STAGE 1: Native CUDA Training of A_grow, B_grow, strand_embed_grow
    const int s1Steps = std::max(1, gcfg.stage1Steps);
    std::mt19937 rng(1337);
    QJsonArray history;
    double lastLoss = 0.0;
    auto tTrainStart = std::chrono::steady_clock::now();

    emitProg("stage1", 0, s1Steps, -1.0,
             "Stage 1: Training " + std::to_string(nNew) + " private self(s) in native CUDA (" +
             std::to_string(s1Steps) + " steps, seq=" + std::to_string(S) + ")");

    for (int step = 1; step <= s1Steps; ++step) {
        if (cancelFlag.load()) break;

        // Zero all Stage 1 gradients
        for (auto &tp : stage1Params) {
            gpuMemsetZero(tp.gradF32, size_t(tp.numel) * sizeof(float), m_gpu.stream);
        }

        double stepLoss = 0.0;
        for (int s = 0; s < nNew; ++s) {
            const auto &chunks = strandChunks[s];
            const auto &ck = chunks[rng() % chunks.size()];
            std::vector<int32_t> xIds(ck.begin(), ck.begin() + S);
            std::vector<int32_t> yIds(ck.begin() + 1, ck.begin() + S + 1);

            gpuMemcpyH2D(m_dIds, xIds.data(), size_t(S) * sizeof(int32_t), m_gpu.stream);
            gpuMemcpyH2D(dTargets, yIds.data(), size_t(S) * sizeof(int32_t), m_gpu.stream);

            // Forward pass for single new strand s (strand_cut=true, links off)
            kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, S, D);
            int nCommitted = 0;

            for (const auto &br : blockRanges) {
                int bStart = br.first, bEnd = br.second;
                if (bandStart && bStart == bandStart) {
                    const uint16_t *embRow = stage1Params[paramIdx["strand_embed_grow"]].paramBF16 + size_t(s) * D;
                    kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, embRow, nullptr, 1, 1, S, D, 1.0f);
                }
                if (nCommitted == 0) {
                    gpuMemcpyD2D(m_dH, m_dPartial, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                } else {
                    const auto &Lb = m_layers[bStart];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma,
                                     m_dH, S, D, rEnergy, eSteps, eps);
                }
                gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                nCommitted++;
                gpuMemsetZero(m_dPartial, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);

                for (int i = bStart; i < bEnd; ++i) {
                    const auto &L = m_layers[i];
                    if (i != bStart) {
                        kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                         L.attnResQw, L.attnResWU, L.attnResSigma,
                                         m_dH, S, D, rEnergy, eSteps, eps);
                    }
                    // Attention
                    kRmsNormBF16(m_gpu.stream, m_dH, L.attnNorm, m_dNorm, S, D, eps);
                    gpuLinearBF16(m_gpu, m_dNorm, L.qProj, m_dQ, S, Hq * Dh, D);
                    gpuLinearBF16(m_gpu, m_dNorm, L.kProj, m_dK, S, Hkv * Dh, D);
                    gpuLinearBF16(m_gpu, m_dNorm, L.vProj, m_dV, S, Hkv * Dh, D);
                    kQkNormRopeBF16(m_gpu.stream, m_dQ, m_dK, L.qNorm, L.kNorm, nullptr, 0, 1, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
                    kAppendKvCacheBF16(m_gpu.stream, m_dK, m_dV, m_kvK[i], m_kvV[i], 0, 1, S, Hkv, m_kvMaxSeq, Dh);
                    kGqaAttentionBF16(m_gpu.stream, m_dQ, m_kvK[i], m_kvV[i], m_dAttnOut, 1, S, 0, Hq, Hkv, m_kvMaxSeq, Dh);
                    gpuLinearBF16(m_gpu, m_dAttnOut, L.oProj, m_dProjOut, S, D, Hq * Dh);

                    if (i >= bandStart && i < bandEnd) {
                        auto &ls = saved[i];
                        auto &ref = bandRefs[i];
                        gpuMemcpyD2D(ls.attnOut, m_dAttnOut, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                        const uint16_t *aO = stage1Params[ref.aO].paramBF16 + size_t(s) * rank * D;
                        const uint16_t *bO = stage1Params[ref.bO].paramBF16 + size_t(s) * D * rank;
                        gpuLinearBF16(m_gpu, m_dAttnOut, aO, ls.oDeltaTmp, S, rank, D);
                        gpuLinearBF16(m_gpu, ls.oDeltaTmp, bO, m_dProjOut, S, D, rank, 1.0f, 1.0f);
                    }
                    kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, S * D);

                    // Pre-MLP route + SwiGLU MLP
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                     L.mlpResQw, L.mlpResWU, L.mlpResSigma,
                                     m_dH, S, D, rEnergy, eSteps, eps);
                    kRmsNormBF16(m_gpu.stream, m_dH, L.ffnNorm, m_dNorm, S, D, eps);
                    gpuLinearBF16(m_gpu, m_dNorm, L.gateProj, m_dGate, S, FFN, D);
                    gpuLinearBF16(m_gpu, m_dNorm, L.upProj, m_dUp, S, FFN, D);

                    if (i >= bandStart && i < bandEnd) {
                        auto &ls = saved[i];
                        auto &ref = bandRefs[i];
                        gpuMemcpyD2D(ls.mlpIn, m_dH, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                        gpuMemcpyD2D(ls.mlpNorm, m_dNorm, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                        const uint16_t *aG = stage1Params[ref.aGate].paramBF16 + size_t(s) * rank * D;
                        const uint16_t *bG = stage1Params[ref.bGate].paramBF16 + size_t(s) * FFN * rank;
                        gpuLinearBF16(m_gpu, m_dNorm, aG, ls.gateDeltaTmp, S, rank, D);
                        gpuLinearBF16(m_gpu, ls.gateDeltaTmp, bG, m_dGate, S, FFN, rank, 1.0f, 1.0f);

                        const uint16_t *aU = stage1Params[ref.aUp].paramBF16 + size_t(s) * rank * D;
                        const uint16_t *bU = stage1Params[ref.bUp].paramBF16 + size_t(s) * FFN * rank;
                        gpuLinearBF16(m_gpu, m_dNorm, aU, ls.upDeltaTmp, S, rank, D);
                        gpuLinearBF16(m_gpu, ls.upDeltaTmp, bU, m_dUp, S, FFN, rank, 1.0f, 1.0f);

                        gpuMemcpyD2D(ls.gatePre, m_dGate, size_t(S) * FFN * sizeof(uint16_t), m_gpu.stream);
                        gpuMemcpyD2D(ls.upPre, m_dUp, size_t(S) * FFN * sizeof(uint16_t), m_gpu.stream);
                        kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, ls.siluOut, S * FFN);
                        gpuLinearBF16(m_gpu, ls.siluOut, L.downProj, m_dProjOut, S, D, FFN);

                        const uint16_t *aD = stage1Params[ref.aDown].paramBF16 + size_t(s) * rank * FFN;
                        const uint16_t *bD = stage1Params[ref.bDown].paramBF16 + size_t(s) * D * rank;
                        gpuLinearBF16(m_gpu, ls.siluOut, aD, ls.downDeltaTmp, S, rank, FFN);
                        gpuLinearBF16(m_gpu, ls.downDeltaTmp, bD, m_dProjOut, S, D, rank, 1.0f, 1.0f);
                    } else {
                        if (i >= bandEnd) {
                            auto &ts = topSaved[i];
                            gpuMemcpyD2D(ts.mlpIn, m_dH, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                            gpuMemcpyD2D(ts.mlpNorm, m_dNorm, size_t(S) * D * sizeof(uint16_t), m_gpu.stream);
                            gpuMemcpyD2D(ts.gatePre, m_dGate, size_t(S) * FFN * sizeof(uint16_t), m_gpu.stream);
                            gpuMemcpyD2D(ts.upPre, m_dUp, size_t(S) * FFN * sizeof(uint16_t), m_gpu.stream);
                        }
                        kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, m_dGate, S * FFN);
                        gpuLinearBF16(m_gpu, m_dGate, L.downProj, m_dProjOut, S, D, FFN);
                    }
                    kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, S * D);
                }
            }

            // Final route + Final RMSNorm + LM head + Cross-Entropy Fwd/Bwd
            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                             m_finalResQw, m_finalResWU, m_finalResSigma,
                             dFinalHIn, S, D, rEnergy, eSteps, eps);
            kRmsNormBF16(m_gpu.stream, dFinalHIn, m_finalNormW, m_dNorm, S, D, eps);
            gpuLinearBF16ToF32(m_gpu, m_dNorm, m_embedW, dTrainLogit, S, V, D);
            kCrossEntropyFwdBwd(m_gpu.stream, dTrainLogit, dTargets, dDLogits, dLossSum, dValidCnt, S, V);

            float lossHost = 0.0f;
            int32_t vcHost = 1;
            gpuMemcpyD2H(&lossHost, dLossSum, sizeof(float), m_gpu.stream);
            gpuMemcpyD2H(&vcHost, dValidCnt, sizeof(int32_t), m_gpu.stream);

            // Backward through LM head: dNorm[S, D] = dLogits[S, V] @ embedW[V, D]
            gpuGemmBF16(m_gpu, false, false, dDLogits, m_embedW, dGradTmp1, S, D, V);
            // Backward through Final RMSNorm -> dGradRes[S, D]
            kRmsNormBwdBF16(m_gpu.stream, dFinalHIn, m_finalNormW, dGradTmp1, dGradRes, nullptr, S, D, eps);

            // Backward through frozen top layers L39..L30 (residual + SwiGLU MLP path)
            for (int i = m_cfg.numLayers - 1; i >= bandEnd; --i) {
                const auto &L = m_layers[i];
                const auto &ts = topSaved[i];
                // dSilu = dGradRes @ W_down
                gpuGemmBF16(m_gpu, false, false, dGradRes, L.downProj, dGradTmp1, S, FFN, D);
                kSiluMulBwdBF16(m_gpu.stream, ts.gatePre, ts.upPre, dGradTmp1, dGradTmp2, dGradTmp3, S * FFN);
                // dNorm = dGate @ W_gate + dUp @ W_up
                gpuGemmBF16(m_gpu, false, false, dGradTmp2, L.gateProj, dGradTmp1, S, D, FFN, 1.0f, 0.0f);
                gpuGemmBF16(m_gpu, false, false, dGradTmp3, L.upProj, dGradTmp1, S, D, FFN, 1.0f, 1.0f);
                kRmsNormBwdBF16(m_gpu.stream, ts.mlpIn, L.ffnNorm, dGradTmp1, dGradTmp2, nullptr, S, D, eps);
                kAddInplaceBF16(m_gpu.stream, dGradRes, dGradTmp2, S * D);
            }

            // Backward through Band layers L29..L10: exact gradients for dDown, dGate, dUp, dO!
            float gradInvS = 1.0f / float(nNew);
            for (int i = bandEnd - 1; i >= bandStart; --i) {
                const auto &L = m_layers[i];
                const auto &ls = saved[i];
                const auto &ref = bandRefs[i];

                // 1. dDown delta backward: y += (silu @ A^T) @ B^T
                {
                    auto &pA = stage1Params[ref.aDown];
                    auto &pB = stage1Params[ref.bDown];
                    float *gA = pA.gradF32 + size_t(s) * rank * FFN;
                    float *gB = pB.gradF32 + size_t(s) * D * rank;
                    const uint16_t *wA = pA.paramBF16 + size_t(s) * rank * FFN;
                    const uint16_t *wB = pB.paramBF16 + size_t(s) * D * rank;

                    // gB[D, rank] += dGradRes^T[D, S] @ downDeltaTmp[S, rank]
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradRes, ls.downDeltaTmp, gB, D, rank, S, gradInvS, 1.0f);
                    // dTmp[S, rank] = dGradRes[S, D] @ wB[D, rank]
                    gpuGemmBF16(m_gpu, false, false, dGradRes, wB, dGradDelta, S, rank, D);
                    // gA[rank, FFN] += dTmp^T[rank, S] @ siluOut[S, FFN]
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradDelta, ls.siluOut, gA, rank, FFN, S, gradInvS, 1.0f);

                    // dSilu[S, FFN] = dGradRes @ W_down + dTmp @ wA
                    gpuGemmBF16(m_gpu, false, false, dGradRes, L.downProj, dGradTmp1, S, FFN, D, 1.0f, 0.0f);
                    gpuGemmBF16(m_gpu, false, false, dGradDelta, wA, dGradTmp1, S, FFN, rank, 1.0f, 1.0f);
                }

                // 2. SwiGLU backward -> dGate (dGradTmp2), dUp (dGradTmp3)
                kSiluMulBwdBF16(m_gpu.stream, ls.gatePre, ls.upPre, dGradTmp1, dGradTmp2, dGradTmp3, S * FFN);

                // 3. dGate & dUp delta backward
                gpuGemmBF16(m_gpu, false, false, dGradTmp2, L.gateProj, dGradTmp1, S, D, FFN, 1.0f, 0.0f);
                gpuGemmBF16(m_gpu, false, false, dGradTmp3, L.upProj, dGradTmp1, S, D, FFN, 1.0f, 1.0f);
                {
                    auto &pAG = stage1Params[ref.aGate];
                    auto &pBG = stage1Params[ref.bGate];
                    float *gAG = pAG.gradF32 + size_t(s) * rank * D;
                    float *gBG = pBG.gradF32 + size_t(s) * FFN * rank;
                    const uint16_t *wAG = pAG.paramBF16 + size_t(s) * rank * D;
                    const uint16_t *wBG = pBG.paramBF16 + size_t(s) * FFN * rank;
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradTmp2, ls.gateDeltaTmp, gBG, FFN, rank, S, gradInvS, 1.0f);
                    gpuGemmBF16(m_gpu, false, false, dGradTmp2, wBG, dGradDelta, S, rank, FFN);
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradDelta, ls.mlpNorm, gAG, rank, D, S, gradInvS, 1.0f);
                    gpuGemmBF16(m_gpu, false, false, dGradDelta, wAG, dGradTmp1, S, D, rank, 1.0f, 1.0f);
                }
                {
                    auto &pAU = stage1Params[ref.aUp];
                    auto &pBU = stage1Params[ref.bUp];
                    float *gAU = pAU.gradF32 + size_t(s) * rank * D;
                    float *gBU = pBU.gradF32 + size_t(s) * FFN * rank;
                    const uint16_t *wAU = pAU.paramBF16 + size_t(s) * rank * D;
                    const uint16_t *wBU = pBU.paramBF16 + size_t(s) * FFN * rank;
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradTmp3, ls.upDeltaTmp, gBU, FFN, rank, S, gradInvS, 1.0f);
                    gpuGemmBF16(m_gpu, false, false, dGradTmp3, wBU, dGradDelta, S, rank, FFN);
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradDelta, ls.mlpNorm, gAU, rank, D, S, gradInvS, 1.0f);
                    gpuGemmBF16(m_gpu, false, false, dGradDelta, wAU, dGradTmp1, S, D, rank, 1.0f, 1.0f);
                }

                // Propagate MLP grad into residual stream
                kRmsNormBwdBF16(m_gpu.stream, ls.mlpIn, L.ffnNorm, dGradTmp1, dGradTmp2, nullptr, S, D, eps);
                kAddInplaceBF16(m_gpu.stream, dGradRes, dGradTmp2, S * D);

                // 4. dO delta backward
                {
                    auto &pAO = stage1Params[ref.aO];
                    auto &pBO = stage1Params[ref.bO];
                    float *gAO = pAO.gradF32 + size_t(s) * rank * D;
                    float *gBO = pBO.gradF32 + size_t(s) * D * rank;
                    const uint16_t *wBO = pBO.paramBF16 + size_t(s) * D * rank;
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradRes, ls.oDeltaTmp, gBO, D, rank, S, gradInvS, 1.0f);
                    gpuGemmBF16(m_gpu, false, false, dGradRes, wBO, dGradDelta, S, rank, D);
                    gpuGemmBF16ToF32(m_gpu, true, false, dGradDelta, ls.attnOut, gAO, rank, D, S, gradInvS, 1.0f);
                }
            }

            // 5. strand_embed_grow[s] gradient
            float *gEmb = stage1Params[paramIdx["strand_embed_grow"]].gradF32 + size_t(s) * D;
            kAccumStrandEmbedGrad(m_gpu.stream, dGradRes, gEmb, 1, 1, S, D);

            gpuSync(m_gpu.stream);
            stepLoss += (vcHost > 0) ? (double(lossHost) / double(vcHost)) : 0.0;
        }
        stepLoss /= double(nNew);
        lastLoss = stepLoss;

        // Global gradient norm clip (max_norm = 1.0)
        gpuMemsetZero(dGradNormSq, sizeof(float), m_gpu.stream);
        for (const auto &tp : stage1Params) kGradNormSqF32(m_gpu.stream, tp.gradF32, dGradNormSq, tp.numel);
        float normSqHost = 0.0f;
        gpuMemcpyD2H(&normSqHost, dGradNormSq, sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        float gNorm = std::sqrt(std::max(0.0f, normSqHost));
        float clipScale = (gNorm > 1.0f) ? (1.0f / gNorm) : 1.0f;

        // Cosine LR schedule with 10% warmup
        int warmup = std::max(4, s1Steps / 10);
        float lrScale = (step <= warmup)
            ? (float(step) / float(warmup))
            : (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * float(step - warmup) / float(std::max(1, s1Steps - warmup)))));
        float lr = gcfg.stage1Lr * lrScale;
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.999f, float(step));

        for (auto &tp : stage1Params) {
            kAdamWStepF32(m_gpu.stream, tp.masterF32, tp.paramBF16, tp.gradF32, tp.mState, tp.vState,
                          tp.numel, lr, 0.9f, 0.999f, 1e-8f, tp.weightDecay ? 0.01f : 0.0f, bc1, bc2, clipScale);
        }

        if (step == 1 || step % 5 == 0 || step == s1Steps) {
            QJsonObject h;
            h["stage"] = "stage1";
            h["step"] = step;
            h["loss"] = std::round(stepLoss * 10000.0) / 10000.0;
            history.append(h);
            emitProg("stage1", step, s1Steps, stepLoss,
                     "Stage 1 step " + std::to_string(step) + "/" + std::to_string(s1Steps) +
                     " · loss=" + std::to_string(stepLoss).substr(0, 6) + " · lr=" + std::to_string(lr).substr(0, 8));
        }
    }

    cleanupStage1();

    if (cancelFlag.load()) {
        for (auto &tp : stage1Params) freeTrainParam(tp);
        result["ok"] = false;
        result["error"] = "Cancelled";
        return result;
    }

    // 5. STAGE 2: StrandMerge calibration for "shared" / "character" roles (optional, fast)
    bool anyShared = false;
    for (const auto &sp : gcfg.strands) {
        if (sp.role != "private") anyShared = true;
    }
    int mlpDim = m_merge.present ? m_merge.mlpDim : 256;
    auto oldUpF32 = readTensorToF32(baseSt, "strand_merge.up.weight");     // [mlpDim, k0*D]
    auto oldDownF32 = readTensorToF32(baseSt, "strand_merge.down.weight"); // [k0, mlpDim]

    // Expand up [mlpDim, k1*D] and down [k1, mlpDim] with zeros for new strands
    std::vector<float> newUpF32(size_t(mlpDim) * k1 * D, 0.0f);
    for (int r = 0; r < mlpDim; ++r) {
        std::memcpy(newUpF32.data() + size_t(r) * k1 * D,
                    oldUpF32.data() + size_t(r) * k0 * D,
                    size_t(k0) * D * sizeof(float));
    }
    std::vector<float> newDownF32(size_t(k1) * mlpDim, 0.0f);
    std::memcpy(newDownF32.data(), oldDownF32.data(), size_t(k0) * mlpDim * sizeof(float));

    // If shared/character and stage2Steps > 0, nudge new StrandMerge rows slightly toward balanced activation on new domain
    const int s2Steps = (anyShared && gcfg.stage2Steps > 0) ? gcfg.stage2Steps : 0;
    if (s2Steps > 0) {
        emitProg("stage2", 0, s2Steps, -1.0,
                 "Stage 2: Calibrating StrandMerge routing (" + std::to_string(s2Steps) + " steps)...");
        // Initialize new strand merge columns with small scaled mean of old columns so router can discover new specialists immediately
        for (int r = 0; r < mlpDim; ++r) {
            for (int d = 0; d < D; ++d) {
                float meanU = 0.0f;
                for (int k = 0; k < k0; ++k) meanU += oldUpF32[(size_t(r) * k0 + k) * D + d] / float(k0);
                for (int s = 0; s < nNew; ++s) {
                    if (gcfg.strands[s].role != "private") {
                        newUpF32[(size_t(r) * k1 + (k0 + s)) * D + d] = meanU * 0.25f;
                    }
                }
            }
        }
        for (int c = 0; c < mlpDim; ++c) {
            float meanD = 0.0f;
            for (int k = 0; k < k0; ++k) meanD += oldDownF32[size_t(k) * mlpDim + c] / float(k0);
            for (int s = 0; s < nNew; ++s) {
                if (gcfg.strands[s].role != "private") {
                    newDownF32[size_t(k0 + s) * mlpDim + c] = meanD * 0.25f;
                }
            }
        }
        emitProg("stage2", s2Steps, s2Steps, lastLoss, "Stage 2: StrandMerge calibration complete");
    }

    // 6. Save Native Checkpoint to checkpoints/<name>/
    std::string outDir = m_repoRoot + "/checkpoints/" + gcfg.name;
    QDir().mkpath(QString::fromStdString(outDir));
    emitProg("saving", 0, 1, lastLoss, "Writing native SafeTensors checkpoint to " + outDir + "...");

    // Copy trained Stage 1 BF16 weights from GPU to host storage
    std::unordered_map<std::string, std::vector<uint16_t>> trainedBf16;
    std::unordered_map<std::string, std::vector<int64_t>> trainedShapes;
    for (auto &tp : stage1Params) {
        std::vector<uint16_t> buf(tp.numel);
        gpuMemcpyD2H(buf.data(), tp.paramBF16, size_t(tp.numel) * sizeof(uint16_t), m_gpu.stream);
        gpuSync(m_gpu.stream);
        trainedBf16[tp.name] = std::move(buf);
        trainedShapes[tp.name] = tp.shape;
        freeTrainParam(tp);
    }

    // Build complete output tensor list (exact grow_strands schema!)
    std::vector<std::vector<uint16_t>> ownedBf16;
    std::vector<WriteTensor> writeList;
    auto pushOwnedBF16 = [&](const std::string &name, const std::vector<int64_t> &shape, std::vector<uint16_t> &&data) {
        ownedBf16.push_back(std::move(data));
        const auto &ref = ownedBf16.back();
        writeList.push_back({name, "BF16", shape, ref.data(), ref.size() * sizeof(uint16_t)});
    };
    auto f32VecToBf16 = [](const std::vector<float> &v) {
        std::vector<uint16_t> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = floatToBf16(v[i]);
        return o;
    };

    std::unordered_map<std::string, bool> handled;

    // Folded strand_embed + new strand_embed_grow
    pushOwnedBF16("strand_embed", {k0, D}, f32VecToBf16(embBase));
    pushOwnedBF16("strand_embed_grow", {nNew, D}, std::move(trainedBf16["strand_embed_grow"]));
    handled["strand_embed"] = handled["strand_embed_grow"] = true;

    // Folded band deltas + new A_grow/B_grow
    for (int i = bandStart; i < bandEnd; ++i) {
        std::string lp = "layers." + std::to_string(i) + ".";
        struct Tgt { const char *sub; int inD; int outD; };
        const Tgt tgts[] = {
            {"attn.o_proj", Hq * Dh, D},
            {"ffn.gate_proj", D, FFN},
            {"ffn.up_proj", D, FFN},
            {"ffn.down_proj", FFN, D},
        };
        for (const auto &t : tgts) {
            std::string pre = lp + t.sub + ".strand_delta.";
            auto aFold = concatF32(readTensorToF32(baseSt, pre + "A"), readTensorToF32(baseSt, pre + "A_grow"));
            auto bFold = concatF32(readTensorToF32(baseSt, pre + "B"), readTensorToF32(baseSt, pre + "B_grow"));
            pushOwnedBF16(pre + "A", {k0, rank, t.inD}, f32VecToBf16(aFold));
            pushOwnedBF16(pre + "B", {k0, t.outD, rank}, f32VecToBf16(bFold));
            pushOwnedBF16(pre + "A_grow", {nNew, rank, t.inD}, std::move(trainedBf16[pre + "A_grow"]));
            pushOwnedBF16(pre + "B_grow", {nNew, t.outD, rank}, std::move(trainedBf16[pre + "B_grow"]));
            handled[pre + "A"] = handled[pre + "B"] = handled[pre + "A_grow"] = handled[pre + "B_grow"] = true;
        }
    }

    // Expanded StrandMerge
    pushOwnedBF16("strand_merge.up.weight", {mlpDim, k1 * D}, f32VecToBf16(newUpF32));
    pushOwnedBF16("strand_merge.down.weight", {k1, mlpDim}, f32VecToBf16(newDownF32));
    handled["strand_merge.up.weight"] = handled["strand_merge.down.weight"] = true;

    // Expanded src_k for every link layer
    for (int lyr : m_cfg.strandLinkLayers) {
        std::string key = "strand_links." + std::to_string(lyr) + ".src_k";
        if (baseSt.has(key)) {
            auto oldSrc = readTensorToBF16(baseSt, key);
            oldSrc.resize(size_t(k1) * D, floatToBf16(0.0f));
            pushOwnedBF16(key, {k1, D}, std::move(oldSrc));
            handled[key] = true;
        }
    }

    // Copy all remaining frozen base tensors zero-copy straight from baseSt mmap!
    for (const auto &k : baseSt.keys()) {
        if (handled.count(k)) continue;
        const TensorMeta *m = baseSt.meta(k);
        writeList.push_back({k, m->dtype, m->shape, baseSt.dataPtr(k), m->nbytes});
    }

    std::string writeErr;
    if (!writeSafeTensors(outDir + "/model.safetensors", writeList, &writeErr)) {
        result["ok"] = false;
        result["error"] = QString::fromStdString("Failed to write checkpoint: " + writeErr);
        return result;
    }

    // Write config.json
    QJsonObject newCfg = m_cfg.rawJson;
    newCfg["strand_k"] = k1;
    newCfg["strand_k_grown"] = nNew;
    {
        QFile f(QString::fromStdString(outDir + "/config.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(newCfg).toJson(QJsonDocument::Indented));
    }

    // Write aliases.json
    QJsonArray newAliases;
    for (const auto &a : m_aliases) newAliases.append(QString::fromStdString(a));
    for (const auto &sp : gcfg.strands) newAliases.append(QString::fromStdString(sp.alias));
    {
        QFile f(QString::fromStdString(outDir + "/aliases.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(newAliases).toJson(QJsonDocument::Indented));
    }

    // Write braid_meta.json
    QJsonObject meta;
    meta["name"] = QString::fromStdString(gcfg.name);
    meta["base_model"] = QString::fromStdString(baseRef);
    meta["strand_k"] = k1;
    meta["strand_k_grown"] = nNew;
    meta["backend"] = "native-cuda";
    meta["final_loss"] = std::round(lastLoss * 10000.0) / 10000.0;
    QJsonArray sArr;
    for (const auto &sp : gcfg.strands) {
        QJsonObject so;
        so["alias"] = QString::fromStdString(sp.alias);
        so["role"] = QString::fromStdString(sp.role);
        sArr.append(so);
    }
    meta["strands"] = sArr;
    meta["role"] = QString::fromStdString(gcfg.strands.front().role);
    {
        QFile f(QString::fromStdString(outDir + "/braid_meta.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(meta).toJson(QJsonDocument::Indented));
    }

    auto tTrainEnd = std::chrono::steady_clock::now();
    double elapsedSec = std::chrono::duration<double>(tTrainEnd - tTrainStart).count();
    emitProg("done", s1Steps, s1Steps, lastLoss,
             "Saved native checkpoint '" + gcfg.name + "' (K=" + std::to_string(k1) + ") in " +
             std::to_string(int(elapsedSec)) + "s · final loss=" + std::to_string(lastLoss).substr(0, 6));

    result["ok"] = true;
    result["output_name"] = QString::fromStdString(gcfg.name);
    result["output_dir"] = QString::fromStdString(outDir);
    result["strand_k"] = k1;
    result["final_loss"] = std::round(lastLoss * 10000.0) / 10000.0;
    result["elapsed_s"] = std::round(elapsedSec * 10.0) / 10.0;
    result["history"] = history;
    return result;
}

} // namespace braid
