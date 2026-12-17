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

    // Toroidal vertical looping ("none" | "strand" | "torus" | "native")
    std::string torusArch;      // "" = Kotodama grafted; "toroid_v2_native" = from-scratch Prelude + Core*N + Coda
    std::string torusMode = "none";
    int torusVersion = 1;       // 1 = legacy additive Euler; 2 = contractive leaky-integrator + phase + per-strand
    int torusPasses = 1;
    int torusStart = 18;
    int torusEnd = 30;
    int torusDeltaRank = 32;
    int torusLinkRank = 16;
    int torusOutRank = 32;
    int torusPhaseDim = 16;
    bool torusEulerScale = false;
    float torusFixedDt = 0.0f;  // 0 = Euler 1/(N-1); >0 = fixed contractive step size dt
    bool torusAblationOnePass = false; // matched-parameter N=1 non-looped ablation mode
    std::string baseModelRef;   // non-empty when loaded via lean overlay.safetensors

    QJsonObject rawJson;
};

struct DeltaWeights {
    uint16_t *A = nullptr; // [K, rank, inDim] BF16
    uint16_t *B = nullptr; // [K, outDim, rank] BF16
    int inDim = 0;
    int outDim = 0;
    int rank = 0;
};

struct TorusLayerDelta {
    uint16_t *oA = nullptr;    // v1: [maxPasses, r, D]  | v2: [K, r, Hq*Dh]
    uint16_t *oB = nullptr;    // v1: [maxPasses, D, r]  | v2: [K, D, r]
    uint16_t *downA = nullptr; // v1: [maxPasses, r, FFN]| v2: [K, r, FFN]
    uint16_t *downB = nullptr; // v1: [maxPasses, D, r]  | v2: [K, D, r]
    int rank = 0;
};

struct TorusWeights {
    bool present = false;
    int version = 1;
    int maxPasses = 1;
    int outRank = 96;
    int phaseDim = 16;
    int linkRank = 16;

    // v1 tensors (kept for 100% backward compatibility)
    uint16_t *passEmbed = nullptr;  // [maxPasses, D] BF16
    float *passGate = nullptr;      // [maxPasses, K] F32 (per-pass, per-strand gamma)
    uint16_t *bridgeNorm = nullptr; // [D] BF16
    uint16_t *outA = nullptr;       // [maxPasses, outRank, D] BF16
    uint16_t *outB = nullptr;       // [maxPasses, D, outRank] BF16 (zero-init!)
    std::unordered_map<int, TorusLayerDelta> layerDeltas;
    std::vector<float> passGateHost; // mirrored host copy for UI telemetry

    // v2 tensors (weight-tied across all laps p >= 1, per-strand individuated, zero dead slot 0)
    float *v2GateBase = nullptr;        // [K] F32
    float *v2GatePhase = nullptr;       // [K, phaseDim] F32
    uint16_t *v2BridgeNorm = nullptr;   // [D] BF16
    uint16_t *v2PassEmbed = nullptr;    // [K, D] BF16
    uint16_t *v2PhaseProj = nullptr;    // [D, phaseDim] BF16
    uint16_t *v2OutA = nullptr;         // [K, outRank, D] BF16
    uint16_t *v2OutB = nullptr;         // [K, D, outRank] BF16
    std::unordered_map<int, TorusLayerDelta> v2LayerDeltas; // [K, r, in] / [K, out, r]
    std::unordered_map<int, DeltaWeights> v2LinkQ;          // [K, linkRank, D] / [K, Hq*Dh, linkRank]
    std::vector<float> v2GateBaseHost;
    std::vector<float> v2GatePhaseHost;
    std::vector<float> v2PhaseProjHost;

    // From-scratch Native Single-Stream Toroid v2 tensors (torus_arch == "toroid_v2_native")
    uint16_t *natBetaH = nullptr;      // [D] BF16
    uint16_t *natBetaX = nullptr;      // [D] BF16
    uint16_t *natBridgeW = nullptr;    // [D] BF16
    uint16_t *natPhaseProj = nullptr;  // [D, phaseDim] BF16
    float *natGateBase = nullptr;      // [D] F32
    float *natGatePhase = nullptr;     // [D, phaseDim] F32
    std::vector<float> natGateBaseHost;
    std::vector<float> natGatePhaseHost;
    std::vector<float> natPhaseProjHost;

    // Phase-2 Nine Greek Muses Toroid Choir overlay (torus_arch == "toroid_v2_muses")
    bool musePresent = false;
    int museK = 0;
    int museDeltaRank = 32;
    int museLinkRank = 64;
    uint16_t *museEmbed = nullptr;     // [K, D] BF16
    std::unordered_map<int, TorusLayerDelta> museDeltas; // core layer -> [K, r, in] / [K, D, r]
    uint16_t *museLinkNormW = nullptr; // [D] BF16
    uint16_t *museLinkWIn = nullptr;   // [rLink, D] BF16
    uint16_t *museLinkWOut = nullptr;  // [D, rLink] BF16
    float *museLinkJSym = nullptr;     // [K, K] F32
    float *museLinkJAsym = nullptr;    // [K, K] F32
    float *museLinkGateU = nullptr;    // [K, rLink] F32
    float *museMergeGateW = nullptr;   // [K, D] F32
    std::vector<float> museJSymHost;
    std::vector<float> museJAsymHost;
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
    float loopFixedDt = 0.0f; // 0 = Euler 1/(N-1); >0 = fixed contractive step size dt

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
    std::string outputName = "torus-v2-strand";
    std::string mode = "strand"; // "strand" | "torus"
    int torusVersion = 2;        // 2 = contractive leaky-integrator + phase + per-strand + exact BPTT
    int maxPasses = 4;           // vertical passes N (Pass 0 + N-1 vertical laps)
    int loopStart = 18;          // 18 for "strand", 10 for "torus"
    int loopEnd = 30;
    int deltaRank = 16;          // per-strand layer LoRA rank (K * 16 effective rank)
    int linkRank = 16;           // per-strand StrandLink Q LoRA rank
    int outRank = 32;            // per-strand output bridge rank
    int phaseDim = 16;           // Fourier phase basis dimension (8 sin/cos harmonics)
    int seqLen = 128;
    int steps = 120;
    int gradAccum = 2;           // gradient accumulation microsteps per AdamW step
    float lr = 4e-4f;
    float gateLr = 4e-3f;
    float multiSelfMix = 0.25f;  // fraction of microsteps on procedural multi-hop cross-strand episodes
    bool tiedWeights = true;     // weight-tied vertical recurrence (same param count for all N!)
    bool fixedPasses = true;     // train strictly at maxPasses (or random N in [2..maxPasses] when false)
    bool saveOverlayOnly = true; // save lean ~13 MB overlay.safetensors referencing baseModel
    bool ablationOnePass = false;// matched-parameter N=1 non-looped baseline control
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

    // Native CUDA Toroidal Loop Trainer, Exact BPTT GradCheck & Eval (in braid_torus.cpp)
    QJsonObject trainToroidalModel(const TorusTrainConfig &tcfg,
                                   std::atomic<bool> &cancelFlag,
                                   std::function<void(const QJsonObject &)> progressCb = nullptr);
    double evalPerplexity(const std::vector<std::vector<int32_t>> &valChunks,
                          int overridePasses, const std::string &overrideMode);
    QJsonObject runToroidalBenchmark(const std::vector<int> &passList,
                                     const std::string &overrideMode = "",
                                     float overrideFixedDt = 0.0f);
    bool verifyTorusGradients();

    // From-Scratch Native Single-Stream Toroid v2 Pretraining & Tokenization (in braid_pretrain.cpp)
    struct PretrainConfig {
        std::string runName = "toroid-180m";
        std::string dataDir = "/run/media/m/Lore/braid_pretrain/tokens";
        std::string runDir  = "/run/media/m/Lore/braid_pretrain/runs";
        int hiddenSize = 1024;
        int numHeads = 8;
        int numKvHeads = 4;
        int headDim = 128;
        int intermediateSize = 3072;
        int preludeLayers = 2;
        int coreLayers = 6;
        int codaLayers = 2;
        int phaseDim = 16;
        int seqLen = 512;
        int batchSize = 8;
        int gradAccum = 8;
        int maxPasses = 6;      // randomized depth N in [1..maxPasses]
        int bpttSteps = 3;      // truncated exact BPTT through last k recurrent laps
        float auxPass0Weight = 0.15f; // auxiliary CE loss on pass 0 so N=1 stays sharp
        int auxPass0Every = 4;  // subsample auxPass0 to 1-in-K microsteps (unbiased expectation, saves ~30% LM-head FLOPs)
        bool useMuon = true;    // hybrid Muon (5-step BF16 Newton-Schulz on 2D hidden matrices) + AdamW (embed/norms/gates)
        float muonLrMult = 2.5f;// Muon LR multiplier vs AdamW maxLr (with Moonlight 0.2*sqrt(max(M,K)) RMS scaling)
        bool cacheActivations = true; // auto-cache layer intermediates in VRAM to eliminate activation recomputation
        int totalSteps = 30000;
        int stopStep = 0;       // 0 = run all the way to totalSteps; >0 = stop cleanly & checkpoint at stopStep
        int warmupSteps = 400;
        int evalEvery = 250;
        int saveEvery = 500;
        float maxLr = 6e-4f;
        float minLr = 6e-5f;
        float weightDecay = 0.1f;
        float gradClip = 1.0f;
        uint64_t seed = 1337;
        bool resume = false;
        bool exportSymlink = true;
        bool useCurriculum = false;    // smooth 5-tier coarse-to-fine educational curriculum (tier0_..tier4_ shards)
        bool depthCurriculum = false;  // couple toroidal maxPasses to curriculum progress (1..2 -> 1..4 -> 1..maxPasses)
        int curriculumSteps = 0;       // 0 = span full totalSteps; >0 = complete curriculum ramp over curriculumSteps
        std::string curriculumFile;    // optional JSON schedule (arbitrary named tracks + knots + canon_upsample + per-knot max_passes)
        std::string evalSuiteDir;      // optional dir of val_*.btok for multi-tier held-out eval (Easy/General/Math/Reasoning)
    };

    bool tokenizeStreamToShards(const std::string &outDir, const std::string &prefix,
                                int64_t shardTokens, int64_t valTokens, int numThreads);
    bool generateReasoningShard(const std::string &outPath, int64_t targetTokens, uint64_t seed = 42);
    QJsonObject pretrainToroidFromScratch(const PretrainConfig &pcfg, std::atomic<bool> &cancelFlag);
    QJsonObject evalToroidSuite(const std::string &ckptRev, const std::string &suiteDir,
                                const std::vector<int> &passList, int batchSize = 8, int seqLen = 512, int numBatches = 16);
    QJsonObject probePlatonicRepresentations(const std::string &ckptRev, const std::string &outJsonPath = "");
    bool verifyPretrainGradients();

    // Phase-2 Nine Greek Muses Toroid Choir Trainer, Rung-2 Transplant Eval & GradCheck (in braid_muses.cpp)
    struct MuseTrainConfig {
        std::string baseModel = "local:toroid-180m";
        std::string musesDir = "/run/media/m/Lore/braid_pretrain/muses";
        std::string runDir = "/run/media/m/Lore/braid_pretrain/runs";
        std::string runName = "toroid-180m-muses";
        std::vector<std::string> museNames = {
            "calliope", "clio", "urania", "polyhymnia", "erato",
            "thalia", "melpomene", "euterpe", "terpsichore"
        };
        int deltaRank = 32;
        int linkRank = 64;
        int seqLen = 256;
        int soloSteps = 2700;     // Stage A: per-Muse solo specialization (~300 steps per Muse)
        int choirSteps = 1800;    // Stage B: 9-Muse coupled Choir + antisymmetric flux + Rung-2 recombination
        int gradAccum = 4;
        int maxPasses = 4;        // toroidal laps N in [2..maxPasses]
        int bpttSteps = 3;
        float lr = 8e-4f;
        float linkLr = 2e-3f;
        float routerAuxWeight = 0.25f;   // domain router supervision on MuseMerge weights
        float recombineMix = 0.25f;      // fraction of Stage B steps on Rung-2 cross-Muse recombination episodes
        float wikiUpsample = 4.0f;       // upsample probability weight for ~/wiki curated shards
        bool zeroAsymAblation = false;   // ablation: force J_asym = 0 to test antisymmetric coupling hypothesis!
        uint64_t seed = 2026;
        bool exportSymlink = true;
    };

    QJsonObject trainMuseChoir(const MuseTrainConfig &mcfg, std::atomic<bool> &cancelFlag);
    QJsonObject evalMuseChoir(const std::string &musesDir, const std::vector<int> &passList);
    bool verifyMuseGradients();

    // Log callback (UI Logs tab)
    void setLogCallback(std::function<void(const std::string &)> cb) { m_logCb = std::move(cb); }
    void emitLog(const std::string &msg);

private:
    friend class BraidAnalysisHelper;
    friend class BraidTrainerHelper;

    void freeModelWeights();
    void freeScratchAndCache();
    bool ensureScratch(int maxB, int maxS);
    bool ensureKvCache(int maxB, int maxSeq, int maxPasses = 1, int loopStart = -1, int loopEnd = -1);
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
    uint16_t *m_dTorusPrevBlock2 = nullptr;
    uint16_t *m_dTorusTarget = nullptr;
    uint16_t *m_dTorusEntry = nullptr;
    uint16_t *m_dTorusReentry = nullptr;
    uint16_t *m_dTorusMerged = nullptr;
    uint16_t *m_dTorusDeltaTmp = nullptr;
    float *m_dDefaultPassGate = nullptr;
    float *m_dTorusAlpha = nullptr;
    float *m_dTorusPhaseVec = nullptr;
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

    // KV Cache on GPU (maxPasses x looped Transformer layers + maxPasses x looped StrandLink layers)
    int m_kvMaxB = 0;
    int m_kvMaxSeq = 0;
    int m_kvMaxPasses = 0;
    int m_kvLoopStart = 0;
    int m_kvLoopEnd = 0;
    bool m_kvSingleRoot = false;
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
