#pragma once

#include "kernels.h"
#include "safetensors.h"
#include "tokenizer.h"

#include <QJsonArray>
#include <QJsonObject>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace braid {

struct ModelConfig {
    int hiddenSize = 1024;
    int numLayers = 40;
    int numHeads = 8;
    int numKvHeads = 4;
    int headDim = 128;
    int intermediateSize = 2816;
    int vocabSize = 49152;
    int maxPos = 4096;
    float ropeTheta = 500000.0f;
    float normEps = 1e-5f;
    bool qkNorm = true;
    bool tieEmbeddings = true;

    bool attnRes = true;
    std::vector<int> attnResBoundaries = {0, 4, 10, 18, 30, 36};
    int energySteps = 2;
    int energyRank = 32;

    int strandK = 0;
    int strandKGrown = 0;
    int strandBandStart = 10;
    int strandMergeLayer = 30;
    int strandDeltaRank = 96;
    std::vector<int> strandLinkLayers = {11, 15, 19, 23, 26, 29};
    std::string strandLinkPartners = "all";
    std::string strandBandEmbedScale = "abs";
    bool strandTeam = true;

    // Toroidal vertical looping ("none" | "strand" | "torus")
    std::string torusMode = "none";
    int torusPasses = 1;
    int torusStart = 18;
    int torusEnd = 30;
    int torusDeltaRank = 32;
    bool torusEulerScale = false;

    QJsonObject rawJson;
};

struct TorusLayerDelta {
    uint16_t *oA = nullptr;    // [maxPasses, r, D]
    uint16_t *oB = nullptr;    // [maxPasses, D, r]
    uint16_t *downA = nullptr; // [maxPasses, r, FFN]
    uint16_t *downB = nullptr; // [maxPasses, D, r]
    int rank = 0;
};

struct TorusWeights {
    bool present = false;
    int maxPasses = 1;
    int outRank = 96;
    uint16_t *passEmbed = nullptr;  // [maxPasses, D] BF16
    float *passGate = nullptr;      // [maxPasses, K] F32 (per-pass, per-strand gamma)
    uint16_t *bridgeNorm = nullptr; // [D] BF16
    uint16_t *outA = nullptr;       // [maxPasses, outRank, D] BF16
    uint16_t *outB = nullptr;       // [maxPasses, D, outRank] BF16 (zero-init!)
    std::unordered_map<int, TorusLayerDelta> layerDeltas;
    std::vector<float> passGateHost; // mirrored host copy for UI telemetry
};

struct DeltaWeights {
    uint16_t *A = nullptr; // [K, rank, inDim] BF16
    uint16_t *B = nullptr; // [K, outDim, rank] BF16
    int inDim = 0;
    int outDim = 0;
    int rank = 0;
};

struct LayerWeights {
    uint16_t *attnNorm = nullptr;  // [D]
    uint16_t *ffnNorm = nullptr;   // [D]
    uint16_t *qProj = nullptr;     // [Hq*Dh, D]
    uint16_t *kProj = nullptr;     // [Hkv*Dh, D]
    uint16_t *vProj = nullptr;     // [Hkv*Dh, D]
    uint16_t *oProj = nullptr;     // [D, Hq*Dh]
    uint16_t *qNorm = nullptr;     // [Dh]
    uint16_t *kNorm = nullptr;     // [Dh]
    uint16_t *gateProj = nullptr;  // [FFN, D]
    uint16_t *upProj = nullptr;    // [FFN, D]
    uint16_t *downProj = nullptr;  // [D, FFN]

    // AttnRes routing (pre-computed qw and wU)
    uint16_t *attnResQw = nullptr;     // [D]
    uint16_t *attnResWU = nullptr;     // [D, rank]
    uint16_t *attnResSigma = nullptr;  // [rank]
    uint16_t *mlpResQw = nullptr;      // [D]
    uint16_t *mlpResWU = nullptr;      // [D, rank]
    uint16_t *mlpResSigma = nullptr;   // [rank]

    // Optional StrandDeltas (on band layers [bandStart, mergeLayer))
    bool hasDelta = false;
    DeltaWeights dO, dGate, dUp, dDown;
};

struct LinkWeights {
    int layerIdx = -1;
    uint16_t *qNorm = nullptr;   // [D]
    uint16_t *kvNorm = nullptr;  // [D]
    uint16_t *qProj = nullptr;   // [H*Dh, D]
    uint16_t *kProj = nullptr;   // [H*Dh, D]
    uint16_t *vProj = nullptr;   // [H*Dh, D]
    uint16_t *oProj = nullptr;   // [D, H*Dh]
    uint16_t *gateW = nullptr;   // [D]
    uint16_t *gateB = nullptr;   // [1]
    uint16_t *nullK = nullptr;   // [H, Dh]
    uint16_t *trunkK = nullptr;  // [D]
    uint16_t *srcK = nullptr;    // [K, D]
    float alpha = 0.0f;
    float rEma = 0.0f;
};

struct MergeWeights {
    bool present = false;
    uint16_t *upW = nullptr;    // [mlpDim, K*D]
    uint16_t *downW = nullptr;  // [K, mlpDim]
    int mlpDim = 256;
    float smooth = 0.1f;
};

struct ControlState {
    bool strandCut = false;
    bool strandDeltaOff = false;
    std::vector<std::vector<float>> hear;       // [K][K], empty = all 1.0
    std::vector<int> valueOff;                  // source indices
    std::vector<std::vector<float>> valueMask;  // [K][K], empty = all 1.0
    std::vector<int> present;                   // empty = all 0..K-1
    std::vector<float> mix;                     // empty = learned merge
    int energySteps = 2;

    // Toroidal vertical loop live controls (0 / "" = use checkpoint defaults)
    int loopPasses = 0;
    std::string loopMode; // "" | "none" | "strand" | "torus"

    // EGV levers
    float v7 = 0.0f;
    float vrep = 0.0f;
    float vmargin = 0.0f;
    float veos = 0.0f;
    float leverK = 0.0f;   // block-persistent K scale (negative = suppress repetition)
    float leverN = 0.0f;   // novelty scale
    float leverS = 0.0f;   // structure scale
    int leverLayer = 18;

    // Per-strand affect steering: strandIdx -> (axisName -> strength)
    // Special key "all" applies to all strands (and whole stream)
    std::unordered_map<std::string, std::unordered_map<std::string, float>> affectByStrand;
};

struct ForwardOptions {
    bool useStrands = false;
    bool mergeMid = false;
    bool recordMass = false;
    bool useKvCache = false;
    int posOffset = 0;           // for KV-cached incremental steps
    int promptLen = 0;           // for lever rules
    std::vector<int> captureLayers; // optional depth layers to capture [B_active, S, D]
    // Per-strand bias override (if empty, uses ControlState affect bank)
};

struct ForwardOutput {
    std::vector<float> hiddenLast;    // [B_out * S * D] or last token hidden
    std::vector<float> logitsLast;    // [B_out * V] (last token of each row, FP32)
    std::vector<float> mergeW;        // [S * K] if mergeMid
    // Link mass per link layer (layerIdx -> [K][K+1] averaged over heads & last query pos)
    std::unordered_map<int, std::vector<std::vector<float>>> linkMass;
    // Captured layer states: layerIdx -> [B_at_layer, S, D] FP32
    std::unordered_map<int, std::vector<float>> captured;
};

struct GrowConfig {
    std::string baseModel;
    std::string name;
    struct StrandSpec {
        std::string alias;
        std::string role = "private"; // "private" | "shared" | "character"
        std::vector<std::string> paths;
        std::string text;
    };
    std::vector<StrandSpec> strands;
    std::string characterScenesText;
    int seqLen = 256;
    int stage1Steps = 120;
    int stage2Steps = 40;
    float stage1Lr = 3e-4f;
    float stage2Lr = 1e-4f;
    std::string rowInit = "mean";
};

struct TorusTrainConfig {
    std::string baseModel = "main";
    std::string outputName = "torus-strand";
    std::string mode = "strand"; // "strand" | "torus"
    int maxPasses = 3;           // train passes 1..maxPasses (2 or 3)
    int loopStart = 18;          // 18 for "strand", 10 for "torus"
    int loopEnd = 30;
    int deltaRank = 32;
    int seqLen = 128;
    int steps = 80;
    float lr = 4e-4f;
    float gateLr = 4e-3f;
    bool tiedWeights = true; // weight-tied vertical recurrence (same param count for all N!)
    bool fixedPasses = true; // train strictly at maxPasses (apples-to-apples Train-N -> Eval-N!)
    std::vector<std::string> corpusPaths;
    std::string inlineCorpus;
};

class BraidEngine {
public:
    BraidEngine();
    ~BraidEngine();

    bool init(const std::string &repoRoot, int preferredGpu = -1, std::string *err = nullptr);
    void shutdown();

    bool isLoaded() const { return m_loaded; }
    std::string currentRevision() const { return m_revision; }
    std::string currentModelPath() const { return m_modelPath; }
    const ModelConfig &config() const { return m_cfg; }
    const BpeTokenizer &tokenizer() const { return m_tok; }
    const GpuContext &gpu() const { return m_gpu; }
    const std::vector<std::string> &aliases() const { return m_aliases; }

    // Model loading & checkpoint listing
    bool loadModel(const std::string &revisionOrLocal, std::string *err = nullptr,
                   std::function<void(const std::string &)> logCb = nullptr);
    QJsonArray listAvailableModels() const;

    // Control state
    ControlState controlState() const;
    void setControl(const QJsonObject &patch);
    void resetControl();

    // Core GPU forward (prefill or KV-cached step)
    bool forward(const std::vector<int32_t> &ids,         // [B_in * S]
                 int B_in, int S,
                 const std::vector<int32_t> &ticks,       // [B_in * S] (empty if plain)
                 const std::vector<int32_t> &valid,       // [B_in * S] (empty = all 1)
                 const ForwardOptions &opts,
                 ForwardOutput &out,
                 std::string *err = nullptr);

    // High-level endpoints matching Braid UI & API 1:1
    QJsonObject stateJson() const;
    QJsonObject runWeave(const QJsonObject &req,
                         std::function<void(const QJsonObject &)> tokenCb = nullptr);
    QJsonObject runSelves(const QJsonObject &req);
    QJsonObject runLesion(const QJsonObject &req);
    QJsonObject runLensTrace(const QJsonObject &req);

    // Affect Lab (in braid_analysis.cpp)
    bool ensureAffectBank(std::string *err = nullptr,
                          std::function<void(const std::string &)> logCb = nullptr);
    QJsonObject affectBankJson() const;
    void setAffectMatrix(const QJsonObject &patch);
    QJsonObject runAffectPreview(const QJsonObject &req);

    // EGV Lever Bank (in braid_analysis.cpp)
    bool ensureEgvBank(std::string *err = nullptr,
                       std::function<void(const std::string &)> logCb = nullptr);
    QJsonObject egvInfoJson() const;

    // Native CUDA Two-Stage Grow Trainer (in braid_trainer.cpp)
    QJsonObject runGrowTraining(const GrowConfig &gcfg,
                                std::atomic<bool> &cancelFlag,
                                std::function<void(const QJsonObject &)> progressCb);

    // Native CUDA Toroidal Loop Trainer & Eval (in braid_torus.cpp)
    QJsonObject trainToroidalModel(const TorusTrainConfig &tcfg,
                                   std::atomic<bool> &cancelFlag,
                                   std::function<void(const QJsonObject &)> progressCb = nullptr);
    double evalPerplexity(const std::vector<std::vector<int32_t>> &valChunks,
                          int overridePasses, const std::string &overrideMode);
    QJsonObject runToroidalBenchmark(const std::vector<int> &passList,
                                     const std::string &overrideMode = "");

    // Log callback (UI Logs tab)
    void setLogCallback(std::function<void(const std::string &)> cb) { m_logCb = std::move(cb); }
    void emitLog(const std::string &msg);

private:
    friend class BraidAnalysisHelper;
    friend class BraidTrainerHelper;

    void freeModelWeights();
    void freeScratchAndCache();
    bool ensureScratch(int maxB, int maxS);
    bool ensureKvCache(int maxB, int maxSeq, int maxPasses = 1);
    void resetKvCache();
    void syncControlToGpu();
    void syncAffectToGpu();

    // Resolve HF cache snapshot or local checkpoint dir (downloads via QtNetwork if needed)
    bool resolveModelDir(const std::string &rev, std::string &outDir, std::string *err,
                         std::function<void(const std::string &)> logCb);
    bool resolveTokenizerPath(std::string &outPath, std::string *err,
                              std::function<void(const std::string &)> logCb);

    // Sampling helper
    struct SampleResult {
        int32_t tokenId = 0;
        float entropy = 0.0f;
        float topProb = 0.0f;
    };
    SampleResult sampleNextToken(const float *logits, int V,
                                 float temperature, int topK, float topP, float minP,
                                 float repPenalty, const std::vector<int32_t> &seen,
                                 uint64_t &rngState) const;

    // Geometric health (RankMe + anisotropy) on a set of vectors [N, D]
    static QJsonObject computeHealth(const std::vector<float> &vecs, int N, int D);
    QJsonObject formatLinkMassJson(const std::unordered_map<int, std::vector<std::vector<float>>> &lm) const;

    std::string m_repoRoot;
    std::string m_revision;
    std::string m_modelPath;
    bool m_loaded = false;

    GpuContext m_gpu;
    ModelConfig m_cfg;
    BpeTokenizer m_tok;
    std::vector<std::string> m_aliases;
    ControlState m_ctrl;
    mutable std::mutex m_mutex;

    // Model GPU weights
    uint16_t *m_embedW = nullptr;          // [V, D]
    uint16_t *m_finalNormW = nullptr;      // [D]
    uint16_t *m_finalResQw = nullptr;      // [D]
    uint16_t *m_finalResWU = nullptr;      // [D, rank]
    uint16_t *m_finalResSigma = nullptr;   // [rank]
    uint16_t *m_energyU = nullptr;         // [D, rank]
    uint16_t *m_strandEmbed = nullptr;     // [K, D]
    std::vector<LayerWeights> m_layers;
    std::unordered_map<int, LinkWeights> m_links;
    MergeWeights m_merge;
    TorusWeights m_torus;

    // Persistent GPU scratch buffers (resized lazily)
    int m_scratchMaxB = 0;
    int m_scratchMaxS = 0;
    int32_t *m_dIds = nullptr;
    int32_t *m_dTicks = nullptr;
    uint16_t *m_dCommitted[8] = {};
    uint16_t *m_dSavedCommitted[8] = {};
    uint16_t *m_dTorusPrevPartial = nullptr;
    uint16_t *m_dTorusEntry = nullptr;
    uint16_t *m_dTorusReentry = nullptr;
    uint16_t *m_dTorusMerged = nullptr;
    uint16_t *m_dTorusDeltaTmp = nullptr;
    float *m_dDefaultPassGate = nullptr;
    uint16_t *m_dPartial = nullptr;
    uint16_t *m_dPartial2 = nullptr;
    uint16_t *m_dH = nullptr;
    uint16_t *m_dNorm = nullptr;
    uint16_t *m_dQ = nullptr;
    uint16_t *m_dK = nullptr;
    uint16_t *m_dV = nullptr;
    uint16_t *m_dAttnOut = nullptr;
    uint16_t *m_dProjOut = nullptr;
    uint16_t *m_dGate = nullptr;
    uint16_t *m_dUp = nullptr;
    uint16_t *m_dDeltaTmp = nullptr;
    uint16_t *m_dStateSum = nullptr;
    uint16_t *m_dLinkQ = nullptr;
    uint16_t *m_dLinkK = nullptr;
    uint16_t *m_dLinkV = nullptr;
    uint16_t *m_dLinkHk = nullptr;
    uint16_t *m_dLinkKin = nullptr;
    uint16_t *m_dLinkOut = nullptr;
    float *m_dLinkMass = nullptr;
    uint16_t *m_dMergeZ = nullptr;
    uint16_t *m_dMergeMid = nullptr;
    uint16_t *m_dMergeLogits = nullptr;
    uint16_t *m_dMergeUpSubset = nullptr;
    uint16_t *m_dMergeDownSubset = nullptr;
    int32_t *m_dPresentIdx = nullptr;
    float *m_dMergeW = nullptr;
    float *m_dLogits = nullptr; // [maxB * V] for last token logits

    // Control matrices on GPU
    float *m_dHearMat = nullptr;
    float *m_dValScaleMat = nullptr;
    bool m_hearDirty = true;

    // KV Cache on GPU (maxPasses x 40 Transformer layers + maxPasses x 6 StrandLink layers)
    int m_kvMaxB = 0;
    int m_kvMaxSeq = 0;
    int m_kvMaxPasses = 0;
    std::vector<uint16_t *> m_kvK;       // [maxPasses * numLayers] each [maxB, Hkv, maxSeq, Dh]
    std::vector<uint16_t *> m_kvV;       // [maxPasses * numLayers] each [maxB, Hkv, maxSeq, Dh]
    std::vector<std::unordered_map<int, uint16_t *>> m_linkKvK; // [maxPasses][lyr] each [maxB, H, maxSeq, Dh]
    std::vector<std::unordered_map<int, uint16_t *>> m_linkKvV; // [maxPasses][lyr] each [maxB, H, maxSeq, Dh]
    int32_t *m_dLinkTicksCache = nullptr; // [maxB, maxSeq]
    int32_t *m_dLinkValidCache = nullptr; // [maxB, maxSeq]

    // Affect bank (8 axes x 4 layers [14,18,22,26] x D)
    std::vector<int> m_affectLayers = {14, 18, 22, 26};
    std::vector<std::string> m_affectAxes = {
        "warmth", "curiosity", "urgency", "playful",
        "certainty", "melancholy", "poetic", "defiance"
    };
    // axis -> layerIdx -> unit vector [D]
    std::unordered_map<std::string, std::unordered_map<int, std::vector<float>>> m_affectVecs;
    std::unordered_map<int, float> m_affectLayerRms;
    bool m_affectLoaded = false;
    // GPU per-strand affect bias per affect layer: layerIdx -> [K, D] F32
    std::unordered_map<int, float *> m_dAffectBias;
    bool m_affectActive = false;

    // EGV bank (4 unit vectors [D] at m_ctrl.leverLayer = 18)
    bool m_egvLoaded = false;
    float m_egvLayerRms = 1.0f;
    std::vector<float> m_egvV7, m_egvVrep, m_egvVmargin, m_egvVeos;
    float *m_dEgvCombined = nullptr; // [D] F32
    bool m_egvActive = false;

    // Telemetry
    QJsonObject m_lastLinkMass;
    QJsonObject m_lastTelemetry;
    std::function<void(const std::string &)> m_logCb;
};

} // namespace braid
