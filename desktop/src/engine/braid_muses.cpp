// Phase-2 Nine Greek Muses Toroid Choir:
//   - Native C++/CUDA specialization on top of a pretrained toroid_v2_native backbone
//   - Directed Symmetric + Antisymmetric Cross-Muse Coupling (J = J_sym + J_asym)
//   - Gauge-Anchored Dynamic Consensus Merge (MuseMerge)
//   - Two-Stage Training (Solo Muse Specialization -> Coupled Choir + Rung-2 Recombination)
//   - 9x9 Cross-Muse Specialization Matrix + Rung-2 Causal Donor-Recipient Transplant Test
//   - Exhaustive Finite-Difference Gradient Verification (--verify-muse-grads)

#include "braid_engine.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace braid {

namespace {

static constexpr uint32_t kMuseBtokMagic = 0x4B4F5442u; // "BTOK"

struct MuseMappedShard {
    std::string path;
    int fd = -1;
    void *map = nullptr;
    size_t fileSize = 0;
    const uint16_t *tokens = nullptr;
    uint64_t numTokens = 0;
    double weight = 1.0;
    bool isVal = false;
    bool isWiki = false;
};

struct MuseShardBank {
    std::vector<std::string> names;
    std::vector<std::vector<MuseMappedShard>> trainShards; // [K]
    std::vector<std::vector<MuseMappedShard>> valShards;   // [K]
    std::vector<uint64_t> trainToks;
    std::vector<uint64_t> valToks;

    ~MuseShardBank() { close(); }

    void close() {
        auto drop = [](std::vector<std::vector<MuseMappedShard>> &vv) {
            for (auto &v : vv) {
                for (auto &s : v) {
                    if (s.map && s.map != MAP_FAILED) munmap(s.map, s.fileSize);
                    if (s.fd >= 0) ::close(s.fd);
                }
            }
            vv.clear();
        };
        drop(trainShards);
        drop(valShards);
    }

    bool open(const std::string &musesDir, const std::vector<std::string> &museNames,
              double wikiUpsample, std::string *err = nullptr) {
        close();
        names = museNames;
        int K = int(names.size());
        trainShards.resize(K);
        valShards.resize(K);
        trainToks.assign(K, 0);
        valToks.assign(K, 0);

        for (int k = 0; k < K; ++k) {
            std::string tokDir = musesDir + "/" + names[k] + "/tokens";
            QDir qd(QString::fromStdString(tokDir));
            if (!qd.exists()) {
                if (err) *err = "Missing Muse token dir: " + tokDir;
                return false;
            }
            QStringList files = qd.entryList({"*.btok"}, QDir::Files, QDir::Name);
            for (const QString &fn : files) {
                std::string full = tokDir + "/" + fn.toStdString();
                int fd = ::open(full.c_str(), O_RDONLY);
                if (fd < 0) continue;
                struct stat st{};
                if (fstat(fd, &st) != 0 || st.st_size < 64) { ::close(fd); continue; }
                void *mp = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
                if (mp == MAP_FAILED) { ::close(fd); continue; }
                uint32_t hdr32[4];
                uint64_t nt = 0;
                std::memcpy(hdr32, mp, 16);
                std::memcpy(&nt, static_cast<const uint8_t *>(mp) + 16, 8);
                if (hdr32[0] != kMuseBtokMagic || size_t(st.st_size) < 64 + size_t(nt) * 2) {
                    munmap(mp, size_t(st.st_size));
                    ::close(fd);
                    continue;
                }
                MuseMappedShard ms;
                ms.path = full;
                ms.fd = fd;
                ms.map = mp;
                ms.fileSize = size_t(st.st_size);
                ms.tokens = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(mp) + 64);
                ms.numTokens = nt;
                ms.isVal = (fn == "val.btok");
                ms.isWiki = fn.startsWith("wiki_");
                ms.weight = double(nt) * (ms.isWiki ? std::max(1.0, wikiUpsample) : 1.0);
                if (ms.isVal) {
                    valShards[k].push_back(ms);
                    valToks[k] += nt;
                } else {
                    trainShards[k].push_back(ms);
                    trainToks[k] += nt;
                }
            }
            if (trainShards[k].empty()) {
                if (err) *err = "No train .btok shards for Muse: " + names[k];
                return false;
            }
        }
        return true;
    }

    bool sampleSeq(int museIdx, int S, std::mt19937_64 &rng,
                   std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) const {
        const auto &sh = trainShards[museIdx];
        if (sh.empty()) return false;
        double totW = 0.0;
        for (const auto &s : sh) if (s.numTokens > uint64_t(S + 2)) totW += s.weight;
        if (totW <= 0.0) return false;
        double r = (double(rng() & 0xFFFFFFFFULL) / 4294967296.0) * totW;
        const MuseMappedShard *pick = &sh[0];
        for (const auto &s : sh) {
            if (s.numTokens <= uint64_t(S + 2)) continue;
            if (r <= s.weight) { pick = &s; break; }
            r -= s.weight;
        }
        uint64_t maxOff = pick->numTokens - uint64_t(S + 1);
        uint64_t off = rng() % std::max<uint64_t>(1, maxOff);
        xOut.resize(S);
        yOut.resize(S);
        for (int t = 0; t < S; ++t) {
            xOut[t] = int32_t(pick->tokens[off + t]);
            yOut[t] = int32_t(pick->tokens[off + t + 1]);
        }
        return true;
    }

    bool getValSeq(int museIdx, int chunkIdx, int S,
                   std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) const {
        const auto &sh = valShards[museIdx].empty() ? trainShards[museIdx] : valShards[museIdx];
        if (sh.empty()) return false;
        const auto &s = sh[0];
        uint64_t off = uint64_t(chunkIdx) * uint64_t(S);
        if (off + uint64_t(S + 1) > s.numTokens) return false;
        xOut.resize(S);
        yOut.resize(S);
        for (int t = 0; t < S; ++t) {
            xOut[t] = int32_t(s.tokens[off + t]);
            yOut[t] = int32_t(s.tokens[off + t + 1]);
        }
        return true;
    }
};

struct MParam {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype = "BF16";
    size_t numel = 0;
    float *masterF32 = nullptr;
    uint16_t *paramBF16 = nullptr;
    float *gradF32 = nullptr;
    float *mState = nullptr;
    float *vState = nullptr;
    bool isLink = false;
    bool weightDecay = true;
};

static void allocMParam(MParam &p, const std::string &name, const std::vector<int64_t> &shape,
                        const std::vector<float> &vals, const std::string &dtype,
                        bool isLink, bool wd, void *stream) {
    p.name = name;
    p.shape = shape;
    p.dtype = dtype;
    p.numel = vals.size();
    p.isLink = isLink;
    p.weightDecay = wd;
    p.masterF32 = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    p.gradF32   = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    p.mState    = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    p.vState    = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    gpuMemcpyH2D(p.masterF32, vals.data(), p.numel * sizeof(float), nullptr);
    if (dtype == "BF16") {
        p.paramBF16 = static_cast<uint16_t *>(gpuAlloc(p.numel * sizeof(uint16_t)));
        kF32ToBF16(stream, p.masterF32, p.paramBF16, int(p.numel));
    }
    gpuMemsetZero(p.gradF32, p.numel * sizeof(float), stream);
    gpuMemsetZero(p.mState,  p.numel * sizeof(float), stream);
    gpuMemsetZero(p.vState,  p.numel * sizeof(float), stream);
}

static void freeMParam(MParam &p) {
    gpuFree(p.masterF32); p.masterF32 = nullptr;
    gpuFree(p.paramBF16); p.paramBF16 = nullptr;
    gpuFree(p.gradF32);   p.gradF32 = nullptr;
    gpuFree(p.mState);    p.mState = nullptr;
    gpuFree(p.vState);    p.vState = nullptr;
}

// Trainable Phase-2 Nine Greek Muses Overlay (sits atop frozen toroid_v2_native backbone)
struct MuseOverlay {
    int K = 9, D = 1024, Hq = 8, Hkv = 4, Dh = 128, FFN = 3072;
    int coreStart = 2, coreEnd = 8, rDelta = 32, rLink = 64;

    std::vector<MParam> params;
    int embedIdx = -1;
    std::unordered_map<int, int> oAIdx, oBIdx, downAIdx, downBIdx;
    int linkNormWIdx = -1, linkWInIdx = -1, linkWOutIdx = -1;
    int linkJSymIdx = -1, linkJAsymIdx = -1, linkGateUIdx = -1;
    int mergeGateWIdx = -1;

    void init(int kStrands, int hiddenSize, int heads, int kvHeads, int headDim, int ffnSize,
              int cStart, int cEnd, int dRank, int lRank, bool zeroAsym,
              uint64_t seed, void *stream) {
        K = kStrands; D = hiddenSize; Hq = heads; Hkv = kvHeads; Dh = headDim; FFN = ffnSize;
        coreStart = cStart; coreEnd = cEnd; rDelta = dRank; rLink = lRank;
        const int inner = Hq * Dh;

        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto mkN = [&](size_t n, float sd) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = nd(rng) * sd;
            return v;
        };
        auto addP = [&](const std::string &nm, const std::vector<int64_t> &sh,
                        const std::vector<float> &vals, const std::string &dt, bool isLink, bool wd) {
            int id = int(params.size());
            MParam mp;
            allocMParam(mp, nm, sh, vals, dt, isLink, wd, stream);
            params.push_back(mp);
            return id;
        };

        // Zero-init identity & B/W_out/gate matrices -> exact 0-perturbation at step 0!
        embedIdx = addP("muses.embed", {K, D}, std::vector<float>(size_t(K) * D, 0.0f), "BF16", false, false);

        for (int i = coreStart; i < coreEnd; ++i) {
            std::string pre = "muses.delta." + std::to_string(i) + ".";
            oAIdx[i]    = addP(pre + "o_A",    {K, rDelta, inner}, mkN(size_t(K) * rDelta * inner, 1.0f / std::sqrt(float(inner))), "BF16", false, true);
            oBIdx[i]    = addP(pre + "o_B",    {K, D, rDelta},     std::vector<float>(size_t(K) * D * rDelta, 0.0f), "BF16", false, true);
            downAIdx[i] = addP(pre + "down_A", {K, rDelta, FFN},   mkN(size_t(K) * rDelta * FFN,   1.0f / std::sqrt(float(FFN))),   "BF16", false, true);
            downBIdx[i] = addP(pre + "down_B", {K, D, rDelta},     std::vector<float>(size_t(K) * D * rDelta, 0.0f), "BF16", false, true);
        }

        // Directed Symmetric + Antisymmetric Coupling (J = J_sym + J_asym)
        linkNormWIdx = addP("muses.link.norm_w", {D},        std::vector<float>(D, 1.0f), "BF16", true, false);
        linkWInIdx   = addP("muses.link.W_in",   {rLink, D}, mkN(size_t(rLink) * D, 1.0f / std::sqrt(float(D))), "BF16", true, true);
        linkWOutIdx  = addP("muses.link.W_out",  {D, rLink}, std::vector<float>(size_t(D) * rLink, 0.0f), "BF16", true, true);
        linkJSymIdx  = addP("muses.link.J_sym",  {K, K},     mkN(size_t(K) * K, 0.05f), "F32", true, false);
        linkJAsymIdx = addP("muses.link.J_asym", {K, K},     zeroAsym ? std::vector<float>(size_t(K) * K, 0.0f) : mkN(size_t(K) * K, 0.05f), "F32", true, false);
        linkGateUIdx = addP("muses.link.gate_u", {K, rLink}, std::vector<float>(size_t(K) * rLink, 0.0f), "F32", true, false);

        // Gauge-Anchored Consensus Merge scorer (zero-init -> uniform 1/K!)
        mergeGateWIdx = addP("muses.merge.gate_w", {K, D}, std::vector<float>(size_t(K) * D, 0.0f), "F32", true, false);
        gpuSync(stream);
    }

    int64_t totalParams() const {
        int64_t tot = 0;
        for (const auto &p : params) tot += int64_t(p.numel);
        return tot;
    }

    void freeAll() {
        for (auto &p : params) freeMParam(p);
        params.clear();
    }
};

// Frozen base backbone views (points directly into BraidEngine's loaded toroid_v2_native weights!)
struct BaseView {
    int V = 0, D = 0, Hq = 0, Hkv = 0, Dh = 0, FFN = 0;
    int numL = 0, coreStart = 0, coreEnd = 0, phaseDim = 16;
    float ropeTheta = 500000.0f, normEps = 1e-5f;
    const uint16_t *embedW = nullptr;
    const uint16_t *finalNormW = nullptr;
    const std::vector<LayerWeights> *layers = nullptr;
    const uint16_t *natBetaH = nullptr;
    const uint16_t *natBetaX = nullptr;
    const uint16_t *natBridgeW = nullptr;
    const uint16_t *natPhaseProj = nullptr;
    const float *natGateBase = nullptr;
    const float *natGatePhase = nullptr;
};

struct MuseTrainWS {
    int K = 9, S = 256, D = 1024, Hq = 8, Hkv = 4, Dh = 128, FFN = 3072, V = 49152;
    int coreL = 6, codaL = 2, maxBptt = 3, rDelta = 32, rLink = 64, chunkToks = 512;

    int32_t *dIds = nullptr;      // [K * S]
    int32_t *dTargets = nullptr;  // [S]

    uint16_t *x0 = nullptr;       // [K * S, D]
    uint16_t *hCur = nullptr;     // [K * S, D]
    uint16_t *hPrevRoll = nullptr;// [K * S, D]
    uint16_t *hMerged = nullptr;  // [S, D]
    uint16_t *hFinalNorm = nullptr;// [S, D]
    float    *wMerge = nullptr;   // [S, K]

    std::vector<uint16_t *> pass0In;               // [coreL] each [K*S, D]
    uint16_t *pass0PostCore = nullptr;             // [K*S, D] before MuseLink on pass 0
    std::vector<uint16_t *> lapHPrev;              // [maxBptt] [K*S, D]
    std::vector<uint16_t *> lapPostCore;           // [maxBptt] [K*S, D] before MuseLink
    std::vector<uint16_t *> lapAfterLink;          // [maxBptt] [K*S, D] after MuseLink (input to leaky blend)
    std::vector<std::vector<uint16_t *>> lapLayerIn;// [maxBptt][coreL] [K*S, D]
    std::vector<uint16_t *> codaIn;                // [codaL] [S, D]

    // Single reusable layer recompute scratch (max rows = K * S)
    uint16_t *hLayerTmp = nullptr;
    uint16_t *wAttnNorm = nullptr, *wQPre = nullptr, *wKPre = nullptr;
    uint16_t *wQ = nullptr, *wK = nullptr, *wV = nullptr, *wAttnOut = nullptr;
    uint16_t *wAfterAttn = nullptr, *wFfnNorm = nullptr;
    uint16_t *wGatePre = nullptr, *wUpPre = nullptr, *wSilu = nullptr;
    float *wLse = nullptr, *wDRow = nullptr;

    // MuseLink & Delta scratch
    uint16_t *mLinkNorm = nullptr;  // [K*S, D]
    uint16_t *mLinkM = nullptr;     // [K*S, rLink]
    uint16_t *mLinkC = nullptr;     // [K*S, rLink]
    uint16_t *mLinkDM = nullptr;    // [K*S, rLink]
    uint16_t *mLinkDC = nullptr;    // [K*S, rLink]
    uint16_t *mDeltaTmp = nullptr;  // [K*S, rDelta]
    uint16_t *mDeltaDTmp = nullptr; // [K*S, rDelta]

    // Backward buffers
    float *dHF32 = nullptr;         // [K*S, D]
    float *dNextHF32 = nullptr;     // [K*S, D]
    float *dX0F32 = nullptr;        // [K*S, D]
    float *dMergedF32 = nullptr;    // [S, D]
    float *dWExtF32 = nullptr;      // [S, K]
    float *alphaDF32 = nullptr;     // [D]
    float *phaseVecF32 = nullptr;   // [D]
    uint16_t *dTmp1 = nullptr, *dTmp2 = nullptr, *dTmp3 = nullptr, *dTmp4 = nullptr;
    uint16_t *dDQ = nullptr, *dDK = nullptr, *dDV = nullptr;

    float *cLogits = nullptr;       // [chunkToks, V]
    uint16_t *cDLogits = nullptr;   // [chunkToks, V]
    float *dLossSum = nullptr;      // [1]
    float *dGradNormSq = nullptr;   // [1]
    float *dHearMat = nullptr;      // [K*K] optional

    void alloc(const BaseView &bv, int kStrands, int seqLen, int bpttK, int dRank, int lRank) {
        K = kStrands; S = seqLen; D = bv.D; Hq = bv.Hq; Hkv = bv.Hkv; Dh = bv.Dh; FFN = bv.FFN; V = bv.V;
        coreL = bv.coreEnd - bv.coreStart;
        codaL = bv.numL - bv.coreEnd;
        maxBptt = std::max(1, bpttK);
        rDelta = dRank; rLink = lRank;
        chunkToks = std::min(S, 512);

        const size_t Nmax = size_t(K) * S;
        const size_t inner = size_t(Hq) * Dh;
        const size_t kvInner = size_t(Hkv) * Dh;
        const size_t maxW = std::max({size_t(D), size_t(FFN), inner});
        const size_t ndB = Nmax * D * sizeof(uint16_t);
        const size_t ndF = Nmax * D * sizeof(float);
        const size_t sdB = size_t(S) * D * sizeof(uint16_t);

        dIds     = static_cast<int32_t *>(gpuAlloc(Nmax * sizeof(int32_t)));
        dTargets = static_cast<int32_t *>(gpuAlloc(size_t(S) * sizeof(int32_t)));

        x0         = static_cast<uint16_t *>(gpuAlloc(ndB));
        hCur       = static_cast<uint16_t *>(gpuAlloc(ndB));
        hPrevRoll  = static_cast<uint16_t *>(gpuAlloc(ndB));
        hMerged    = static_cast<uint16_t *>(gpuAlloc(sdB));
        hFinalNorm = static_cast<uint16_t *>(gpuAlloc(sdB));
        wMerge     = static_cast<float *>(gpuAlloc(size_t(S) * K * sizeof(float)));

        pass0In.resize(coreL);
        for (int j = 0; j < coreL; ++j) pass0In[j] = static_cast<uint16_t *>(gpuAlloc(ndB));
        pass0PostCore = static_cast<uint16_t *>(gpuAlloc(ndB));

        lapHPrev.resize(maxBptt);
        lapPostCore.resize(maxBptt);
        lapAfterLink.resize(maxBptt);
        lapLayerIn.resize(maxBptt);
        for (int s = 0; s < maxBptt; ++s) {
            lapHPrev[s]     = static_cast<uint16_t *>(gpuAlloc(ndB));
            lapPostCore[s]  = static_cast<uint16_t *>(gpuAlloc(ndB));
            lapAfterLink[s] = static_cast<uint16_t *>(gpuAlloc(ndB));
            lapLayerIn[s].resize(coreL);
            for (int j = 0; j < coreL; ++j) lapLayerIn[s][j] = static_cast<uint16_t *>(gpuAlloc(ndB));
        }
        codaIn.resize(codaL);
        for (int j = 0; j < codaL; ++j) codaIn[j] = static_cast<uint16_t *>(gpuAlloc(sdB));

        hLayerTmp  = static_cast<uint16_t *>(gpuAlloc(ndB));
        wAttnNorm  = static_cast<uint16_t *>(gpuAlloc(ndB));
        wQPre      = static_cast<uint16_t *>(gpuAlloc(Nmax * inner * sizeof(uint16_t)));
        wKPre      = static_cast<uint16_t *>(gpuAlloc(Nmax * kvInner * sizeof(uint16_t)));
        wQ         = static_cast<uint16_t *>(gpuAlloc(Nmax * inner * sizeof(uint16_t)));
        wK         = static_cast<uint16_t *>(gpuAlloc(Nmax * kvInner * sizeof(uint16_t)));
        wV         = static_cast<uint16_t *>(gpuAlloc(Nmax * kvInner * sizeof(uint16_t)));
        wAttnOut   = static_cast<uint16_t *>(gpuAlloc(Nmax * inner * sizeof(uint16_t)));
        wAfterAttn = static_cast<uint16_t *>(gpuAlloc(ndB));
        wFfnNorm   = static_cast<uint16_t *>(gpuAlloc(ndB));
        wGatePre   = static_cast<uint16_t *>(gpuAlloc(Nmax * FFN * sizeof(uint16_t)));
        wUpPre     = static_cast<uint16_t *>(gpuAlloc(Nmax * FFN * sizeof(uint16_t)));
        wSilu      = static_cast<uint16_t *>(gpuAlloc(Nmax * FFN * sizeof(uint16_t)));
        wLse       = static_cast<float *>(gpuAlloc(Nmax * Hq * sizeof(float)));
        wDRow      = static_cast<float *>(gpuAlloc(Nmax * Hq * sizeof(float)));

        mLinkNorm  = static_cast<uint16_t *>(gpuAlloc(ndB));
        mLinkM     = static_cast<uint16_t *>(gpuAlloc(Nmax * rLink * sizeof(uint16_t)));
        mLinkC     = static_cast<uint16_t *>(gpuAlloc(Nmax * rLink * sizeof(uint16_t)));
        mLinkDM    = static_cast<uint16_t *>(gpuAlloc(Nmax * rLink * sizeof(uint16_t)));
        mLinkDC    = static_cast<uint16_t *>(gpuAlloc(Nmax * rLink * sizeof(uint16_t)));
        mDeltaTmp  = static_cast<uint16_t *>(gpuAlloc(Nmax * rDelta * sizeof(uint16_t)));
        mDeltaDTmp = static_cast<uint16_t *>(gpuAlloc(Nmax * rDelta * sizeof(uint16_t)));

        dHF32      = static_cast<float *>(gpuAlloc(ndF));
        dNextHF32  = static_cast<float *>(gpuAlloc(ndF));
        dX0F32     = static_cast<float *>(gpuAlloc(ndF));
        dMergedF32 = static_cast<float *>(gpuAlloc(size_t(S) * D * sizeof(float)));
        dWExtF32   = static_cast<float *>(gpuAlloc(size_t(S) * K * sizeof(float)));
        alphaDF32  = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        phaseVecF32= static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        dTmp1      = static_cast<uint16_t *>(gpuAlloc(Nmax * maxW * sizeof(uint16_t)));
        dTmp2      = static_cast<uint16_t *>(gpuAlloc(Nmax * maxW * sizeof(uint16_t)));
        dTmp3      = static_cast<uint16_t *>(gpuAlloc(Nmax * maxW * sizeof(uint16_t)));
        dTmp4      = static_cast<uint16_t *>(gpuAlloc(ndB));
        dDQ        = static_cast<uint16_t *>(gpuAlloc(Nmax * inner * sizeof(uint16_t)));
        dDK        = static_cast<uint16_t *>(gpuAlloc(Nmax * kvInner * sizeof(uint16_t)));
        dDV        = static_cast<uint16_t *>(gpuAlloc(Nmax * kvInner * sizeof(uint16_t)));

        cLogits     = static_cast<float *>(gpuAlloc(size_t(chunkToks) * V * sizeof(float)));
        cDLogits    = static_cast<uint16_t *>(gpuAlloc(size_t(chunkToks) * V * sizeof(uint16_t)));
        dLossSum    = static_cast<float *>(gpuAlloc(sizeof(float)));
        dGradNormSq = static_cast<float *>(gpuAlloc(sizeof(float)));
    }

    void freeAll() {
        gpuFree(dIds); gpuFree(dTargets);
        gpuFree(x0); gpuFree(hCur); gpuFree(hPrevRoll); gpuFree(hMerged); gpuFree(hFinalNorm); gpuFree(wMerge);
        for (auto *p : pass0In) gpuFree(p);
        gpuFree(pass0PostCore);
        for (auto *p : lapHPrev) gpuFree(p);
        for (auto *p : lapPostCore) gpuFree(p);
        for (auto *p : lapAfterLink) gpuFree(p);
        for (auto &v : lapLayerIn) for (auto *p : v) gpuFree(p);
        for (auto *p : codaIn) gpuFree(p);
        gpuFree(hLayerTmp); gpuFree(wAttnNorm); gpuFree(wQPre); gpuFree(wKPre);
        gpuFree(wQ); gpuFree(wK); gpuFree(wV); gpuFree(wAttnOut);
        gpuFree(wAfterAttn); gpuFree(wFfnNorm);
        gpuFree(wGatePre); gpuFree(wUpPre); gpuFree(wSilu); gpuFree(wLse); gpuFree(wDRow);
        gpuFree(mLinkNorm); gpuFree(mLinkM); gpuFree(mLinkC); gpuFree(mLinkDM); gpuFree(mLinkDC);
        gpuFree(mDeltaTmp); gpuFree(mDeltaDTmp);
        gpuFree(dHF32); gpuFree(dNextHF32); gpuFree(dX0F32); gpuFree(dMergedF32); gpuFree(dWExtF32);
        gpuFree(alphaDF32); gpuFree(phaseVecF32);
        gpuFree(dTmp1); gpuFree(dTmp2); gpuFree(dTmp3); gpuFree(dTmp4);
        gpuFree(dDQ); gpuFree(dDK); gpuFree(dDV);
        gpuFree(cLogits); gpuFree(cDLogits); gpuFree(dLossSum); gpuFree(dGradNormSq);
    }
};

// Frozen base layer forward (+ optional per-Muse low-rank MuseDelta on Core layers!)
static void museLayerForward(GpuContext &gpu, const BaseView &bv, const MuseOverlay &ov, MuseTrainWS &ws,
                             int lyrIdx, int B_run, int soloMuse, uint16_t *hInOut, bool applyDelta, bool saveForBwd) {
    const auto &L = (*bv.layers)[lyrIdx];
    const int S = ws.S, N = B_run * S, D = bv.D, Hq = bv.Hq, Hkv = bv.Hkv, Dh = bv.Dh, FFN = bv.FFN;
    const int inner = Hq * Dh, kvInner = Hkv * Dh, rD = ov.rDelta;
    const float eps = bv.normEps;

    kRmsNormBF16(gpu.stream, hInOut, L.attnNorm, ws.wAttnNorm, N, D, eps);
    gpuLinearBF16(gpu, ws.wAttnNorm, L.qProj, ws.wQ, N, inner, D);
    gpuLinearBF16(gpu, ws.wAttnNorm, L.kProj, ws.wK, N, kvInner, D);
    gpuLinearBF16(gpu, ws.wAttnNorm, L.vProj, ws.wV, N, kvInner, D);
    if (saveForBwd) {
        gpuMemcpyD2D(ws.wQPre, ws.wQ, size_t(N) * inner * sizeof(uint16_t), gpu.stream);
        gpuMemcpyD2D(ws.wKPre, ws.wK, size_t(N) * kvInner * sizeof(uint16_t), gpu.stream);
    }
    kQkNormRopeBF16(gpu.stream, ws.wQ, ws.wK, L.qNorm, L.kNorm, nullptr, 0, B_run, S, Hq, Hkv, Dh, eps, bv.ropeTheta);
    kFlashGqaFwdBF16(gpu.stream, ws.wQ, ws.wK, ws.wV, ws.wAttnOut, saveForBwd ? ws.wLse : nullptr, B_run, S, Hq, Hkv, Dh);
    gpuLinearBF16(gpu, ws.wAttnOut, L.oProj, ws.dTmp4, N, D, inner);
    if (applyDelta && ov.oAIdx.count(lyrIdx)) {
        const uint16_t *oA = ov.params[ov.oAIdx.at(lyrIdx)].paramBF16;
        const uint16_t *oB = ov.params[ov.oBIdx.at(lyrIdx)].paramBF16;
        if (soloMuse >= 0) {
            gpuLinearBF16(gpu, ws.wAttnOut, oA + size_t(soloMuse) * rD * inner, ws.mDeltaTmp, S, rD, inner);
            gpuLinearBF16(gpu, ws.mDeltaTmp, oB + size_t(soloMuse) * D * rD, ws.dTmp4, S, D, rD, 1.0f, 1.0f);
        } else {
            gpuStridedBatchedLinearBF16(gpu, ws.wAttnOut, (long long)S * inner, oA, (long long)rD * inner,
                                        ws.mDeltaTmp, (long long)S * rD, S, rD, inner, ov.K, 1.0f, 0.0f);
            gpuStridedBatchedLinearBF16(gpu, ws.mDeltaTmp, (long long)S * rD, oB, (long long)D * rD,
                                        ws.dTmp4, (long long)S * D, S, D, rD, ov.K, 1.0f, 1.0f);
        }
    }
    kAddInplaceBF16(gpu.stream, hInOut, ws.dTmp4, N * D);
    if (saveForBwd) gpuMemcpyD2D(ws.wAfterAttn, hInOut, size_t(N) * D * sizeof(uint16_t), gpu.stream);

    kRmsNormBF16(gpu.stream, hInOut, L.ffnNorm, ws.wFfnNorm, N, D, eps);
    gpuLinearBF16(gpu, ws.wFfnNorm, L.gateProj, ws.wGatePre, N, FFN, D);
    gpuLinearBF16(gpu, ws.wFfnNorm, L.upProj,   ws.wUpPre,   N, FFN, D);
    kSiluMulBF16(gpu.stream, ws.wGatePre, ws.wUpPre, ws.wSilu, N * FFN);
    gpuLinearBF16(gpu, ws.wSilu, L.downProj, ws.dTmp4, N, D, FFN);
    if (applyDelta && ov.downAIdx.count(lyrIdx)) {
        const uint16_t *dA = ov.params[ov.downAIdx.at(lyrIdx)].paramBF16;
        const uint16_t *dB = ov.params[ov.downBIdx.at(lyrIdx)].paramBF16;
        if (soloMuse >= 0) {
            gpuLinearBF16(gpu, ws.wSilu, dA + size_t(soloMuse) * rD * FFN, ws.mDeltaTmp, S, rD, FFN);
            gpuLinearBF16(gpu, ws.mDeltaTmp, dB + size_t(soloMuse) * D * rD, ws.dTmp4, S, D, rD, 1.0f, 1.0f);
        } else {
            gpuStridedBatchedLinearBF16(gpu, ws.wSilu, (long long)S * FFN, dA, (long long)rD * FFN,
                                        ws.mDeltaTmp, (long long)S * rD, S, rD, FFN, ov.K, 1.0f, 0.0f);
            gpuStridedBatchedLinearBF16(gpu, ws.mDeltaTmp, (long long)S * rD, dB, (long long)D * rD,
                                        ws.dTmp4, (long long)S * D, S, D, rD, ov.K, 1.0f, 1.0f);
        }
    }
    kAddInplaceBF16(gpu.stream, hInOut, ws.dTmp4, N * D);
}

// Exact layer backward: flows dHF32 through frozen base backbone + accumulates exact MuseDelta grads!
static void museLayerBackward(GpuContext &gpu, const BaseView &bv, MuseOverlay &ov, MuseTrainWS &ws,
                              int lyrIdx, int B_run, int soloMuse, const uint16_t *hEntry,
                              bool applyDelta, float *dHF32) {
    const auto &L = (*bv.layers)[lyrIdx];
    const int S = ws.S, N = B_run * S, D = bv.D, Hq = bv.Hq, Hkv = bv.Hkv, Dh = bv.Dh, FFN = bv.FFN;
    const int inner = Hq * Dh, kvInner = Hkv * Dh, rD = ov.rDelta;
    const float eps = bv.normEps;

    gpuMemcpyD2D(ws.hLayerTmp, hEntry, size_t(N) * D * sizeof(uint16_t), gpu.stream);
    museLayerForward(gpu, bv, ov, ws, lyrIdx, B_run, soloMuse, ws.hLayerTmp, applyDelta, true);

    // 1. MLP sublayer backward
    kF32ToBF16(gpu.stream, dHF32, ws.dTmp4, N * D);
    gpuGemmBF16(gpu, false, false, ws.dTmp4, L.downProj, ws.dTmp1, N, FFN, D, 1.0f, 0.0f);
    if (applyDelta && ov.downAIdx.count(lyrIdx)) {
        auto &pA = ov.params[ov.downAIdx.at(lyrIdx)];
        auto &pB = ov.params[ov.downBIdx.at(lyrIdx)];
        int kStart = (soloMuse >= 0) ? soloMuse : 0;
        int kEnd   = (soloMuse >= 0) ? (soloMuse + 1) : ov.K;
        for (int k = kStart; k < kEnd; ++k) {
            int rowOff = (soloMuse >= 0) ? 0 : k;
            const uint16_t *siluK = ws.wSilu + size_t(rowOff) * S * FFN;
            const uint16_t *dOutK = ws.dTmp4 + size_t(rowOff) * S * D;
            uint16_t *dSiluK      = ws.dTmp1 + size_t(rowOff) * S * FFN;
            const uint16_t *aK    = pA.paramBF16 + size_t(k) * rD * FFN;
            const uint16_t *bK    = pB.paramBF16 + size_t(k) * D * rD;
            float *gAK            = pA.gradF32   + size_t(k) * rD * FFN;
            float *gBK            = pB.gradF32   + size_t(k) * D * rD;
            // Recompute h_mid = siluK @ aK^T -> [S, rD]
            gpuLinearBF16(gpu, siluK, aK, ws.mDeltaTmp, S, rD, FFN);
            // gB += dOutK^T @ h_mid
            gpuGemmBF16ToF32(gpu, true, false, dOutK, ws.mDeltaTmp, gBK, D, rD, S, 1.0f, 1.0f);
            // dMid = dOutK @ bK -> [S, rD]
            gpuGemmBF16(gpu, false, false, dOutK, bK, ws.mDeltaDTmp, S, rD, D, 1.0f, 0.0f);
            // gA += dMid^T @ siluK
            gpuGemmBF16ToF32(gpu, true, false, ws.mDeltaDTmp, siluK, gAK, rD, FFN, S, 1.0f, 1.0f);
            // dSiluK += dMid @ aK
            gpuGemmBF16(gpu, false, false, ws.mDeltaDTmp, aK, dSiluK, S, FFN, rD, 1.0f, 1.0f);
        }
    }
    kSiluMulBwdBF16(gpu.stream, ws.wGatePre, ws.wUpPre, ws.dTmp1, ws.dTmp2, ws.dTmp3, N * FFN);
    gpuGemmBF16(gpu, false, false, ws.dTmp2, L.gateProj, ws.dTmp1, N, D, FFN, 1.0f, 0.0f);
    gpuGemmBF16(gpu, false, false, ws.dTmp3, L.upProj,   ws.dTmp1, N, D, FFN, 1.0f, 1.0f);
    kRmsNormBwdBF16(gpu.stream, ws.wAfterAttn, L.ffnNorm, ws.dTmp1, ws.dTmp2, nullptr, N, D, eps);
    kAddBF16ToF32(gpu.stream, dHF32, ws.dTmp2, N * D, 1.0f);

    // 2. Attention sublayer backward
    kF32ToBF16(gpu.stream, dHF32, ws.dTmp4, N * D);
    gpuGemmBF16(gpu, false, false, ws.dTmp4, L.oProj, ws.dTmp1, N, inner, D, 1.0f, 0.0f);
    if (applyDelta && ov.oAIdx.count(lyrIdx)) {
        auto &pA = ov.params[ov.oAIdx.at(lyrIdx)];
        auto &pB = ov.params[ov.oBIdx.at(lyrIdx)];
        int kStart = (soloMuse >= 0) ? soloMuse : 0;
        int kEnd   = (soloMuse >= 0) ? (soloMuse + 1) : ov.K;
        for (int k = kStart; k < kEnd; ++k) {
            int rowOff = (soloMuse >= 0) ? 0 : k;
            const uint16_t *attnK = ws.wAttnOut + size_t(rowOff) * S * inner;
            const uint16_t *dOutK = ws.dTmp4    + size_t(rowOff) * S * D;
            uint16_t *dAttnK      = ws.dTmp1    + size_t(rowOff) * S * inner;
            const uint16_t *aK    = pA.paramBF16 + size_t(k) * rD * inner;
            const uint16_t *bK    = pB.paramBF16 + size_t(k) * D * rD;
            float *gAK            = pA.gradF32   + size_t(k) * rD * inner;
            float *gBK            = pB.gradF32   + size_t(k) * D * rD;
            gpuLinearBF16(gpu, attnK, aK, ws.mDeltaTmp, S, rD, inner);
            gpuGemmBF16ToF32(gpu, true, false, dOutK, ws.mDeltaTmp, gBK, D, rD, S, 1.0f, 1.0f);
            gpuGemmBF16(gpu, false, false, dOutK, bK, ws.mDeltaDTmp, S, rD, D, 1.0f, 0.0f);
            gpuGemmBF16ToF32(gpu, true, false, ws.mDeltaDTmp, attnK, gAK, rD, inner, S, 1.0f, 1.0f);
            gpuGemmBF16(gpu, false, false, ws.mDeltaDTmp, aK, dAttnK, S, inner, rD, 1.0f, 1.0f);
        }
    }
    kFlashGqaBwdBF16(gpu.stream, ws.wQ, ws.wK, ws.wV, ws.wAttnOut, ws.dTmp1, ws.wLse,
                     ws.dDQ, ws.dDK, ws.dDV, ws.wDRow, B_run, S, Hq, Hkv, Dh);
    kQkNormRopeBwdFullBF16(gpu.stream, ws.wQPre, ws.wKPre, L.qNorm, L.kNorm,
                           ws.dDQ, ws.dDK, nullptr, nullptr, nullptr, 0,
                           B_run, S, Hq, Hkv, Dh, eps, bv.ropeTheta);
    gpuGemmBF16(gpu, false, false, ws.dDQ, L.qProj, ws.dTmp1, N, D, inner, 1.0f, 0.0f);
    gpuGemmBF16(gpu, false, false, ws.dDK, L.kProj, ws.dTmp1, N, D, kvInner, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dDV, L.vProj, ws.dTmp1, N, D, kvInner, 1.0f, 1.0f);
    kRmsNormBwdBF16(gpu.stream, hEntry, L.attnNorm, ws.dTmp1, ws.dTmp2, nullptr, N, D, eps);
    kAddBF16ToF32(gpu.stream, dHF32, ws.dTmp2, N * D, 1.0f);
}

static void museLinkForward(GpuContext &gpu, const BaseView &bv, const MuseOverlay &ov, MuseTrainWS &ws,
                            uint16_t *hInOut, const uint16_t *transplantM = nullptr, int transplantSrcMuse = -1) {
    const int N = ov.K * ws.S, D = bv.D, Rl = ov.rLink;
    kRmsNormBF16(gpu.stream, hInOut, ov.params[ov.linkNormWIdx].paramBF16, ws.mLinkNorm, N, D, bv.normEps);
    gpuLinearBF16(gpu, ws.mLinkNorm, ov.params[ov.linkWInIdx].paramBF16, ws.mLinkM, N, Rl, D);
    if (transplantM && transplantSrcMuse >= 0 && transplantSrcMuse < ov.K) {
        // Rung-2 Causal Transplant: replace ONLY source Muse's broadcast message M[src] with donor message!
        gpuMemcpyD2D(ws.mLinkM + size_t(transplantSrcMuse) * ws.S * Rl,
                     transplantM + size_t(transplantSrcMuse) * ws.S * Rl,
                     size_t(ws.S) * Rl * sizeof(uint16_t), gpu.stream);
    }
    kMuseLinkMixBF16(gpu.stream, ws.mLinkM,
                     ov.params[ov.linkJSymIdx].masterF32, ov.params[ov.linkJAsymIdx].masterF32,
                     ws.dHearMat, ov.params[ov.linkGateUIdx].masterF32,
                     ws.mLinkC, 1, ov.K, ws.S, Rl);
    gpuLinearBF16(gpu, ws.mLinkC, ov.params[ov.linkWOutIdx].paramBF16, ws.dTmp4, N, D, Rl);
    kAddInplaceBF16(gpu.stream, hInOut, ws.dTmp4, N * D);
}

static void museLinkBackward(GpuContext &gpu, const BaseView &bv, MuseOverlay &ov, MuseTrainWS &ws,
                             const uint16_t *hPreLink, float *dHF32) {
    const int N = ov.K * ws.S, D = bv.D, Rl = ov.rLink;
    kRmsNormBF16(gpu.stream, hPreLink, ov.params[ov.linkNormWIdx].paramBF16, ws.mLinkNorm, N, D, bv.normEps);
    gpuLinearBF16(gpu, ws.mLinkNorm, ov.params[ov.linkWInIdx].paramBF16, ws.mLinkM, N, Rl, D);
    kMuseLinkMixBF16(gpu.stream, ws.mLinkM,
                     ov.params[ov.linkJSymIdx].masterF32, ov.params[ov.linkJAsymIdx].masterF32,
                     ws.dHearMat, ov.params[ov.linkGateUIdx].masterF32,
                     ws.mLinkC, 1, ov.K, ws.S, Rl);

    kF32ToBF16(gpu.stream, dHF32, ws.dTmp4, N * D);
    // W_out grad & dC
    gpuGemmBF16ToF32(gpu, true, false, ws.dTmp4, ws.mLinkC, ov.params[ov.linkWOutIdx].gradF32, D, Rl, N, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dTmp4, ov.params[ov.linkWOutIdx].paramBF16, ws.mLinkDC, N, Rl, D, 1.0f, 0.0f);
    // Mix backward -> dM, dJSym, dJAsym, dGateU
    kMuseLinkMixBwdBF16(gpu.stream, ws.mLinkM, ws.mLinkDC,
                        ov.params[ov.linkJSymIdx].masterF32, ov.params[ov.linkJAsymIdx].masterF32,
                        ws.dHearMat, ov.params[ov.linkGateUIdx].masterF32,
                        ws.mLinkDM, ov.params[ov.linkJSymIdx].gradF32,
                        ov.params[ov.linkJAsymIdx].gradF32, ov.params[ov.linkGateUIdx].gradF32,
                        1, ov.K, ws.S, Rl);
    // W_in grad & dNorm -> RMSNorm backward -> dHF32
    gpuGemmBF16ToF32(gpu, true, false, ws.mLinkDM, ws.mLinkNorm, ov.params[ov.linkWInIdx].gradF32, Rl, D, N, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.mLinkDM, ov.params[ov.linkWInIdx].paramBF16, ws.dTmp1, N, D, Rl, 1.0f, 0.0f);
    kRmsNormBwdBF16(gpu.stream, hPreLink, ov.params[ov.linkNormWIdx].paramBF16, ws.dTmp1,
                    ws.dTmp2, ov.params[ov.linkNormWIdx].gradF32, N, D, bv.normEps);
    kAddBF16ToF32(gpu.stream, dHF32, ws.dTmp2, N * D, 1.0f);
}

// Complete Phase-2 Solo or Full-Choir Forward + Exact Multi-Lap BPTT
// idsIn: [S] if soloMuse >= 0, or [K*S] if soloMuse == -1
// targetsIn: [S] (positions with -100 ignored via zeroing loss/grad cleanly — or standard valid token ids!)
static double museChoirFwdBwd(GpuContext &gpu, const BaseView &bv, MuseOverlay &ov, MuseTrainWS &ws,
                              const std::vector<int32_t> &idsIn, const std::vector<int32_t> &targetsIn,
                              int soloMuse, int activePasses, int bpttSteps,
                              int targetRouterMuse, float routerAuxW, bool runBackward,
                              int lossStartPos = 0,
                              const uint16_t *transplantM = nullptr, int transplantSrcMuse = -1,
                              std::vector<float> *lastLogitsOut = nullptr) {
    const int S = ws.S, D = bv.D, V = bv.V;
    const int B_run = (soloMuse >= 0) ? 1 : ov.K;
    const int N_run = B_run * S;
    const size_t nBytes = size_t(N_run) * D * sizeof(uint16_t);
    const size_t nF32   = size_t(N_run) * D * sizeof(float);
    const size_t sBytes = size_t(S) * D * sizeof(uint16_t);
    const int coreL = bv.coreEnd - bv.coreStart;
    const int codaL = bv.numL - bv.coreEnd;
    const int bpttStart = (activePasses <= 1) ? 1 : std::max(1, activePasses - std::min(bpttSteps, ws.maxBptt));
    const int nBpttLaps = (activePasses >= 2) ? (activePasses - bpttStart) : 0;
    const bool fullBpttToPass0 = (activePasses == 1) || (bpttStart == 1);

    gpuMemcpyH2D(ws.dIds, idsIn.data(), size_t(N_run) * sizeof(int32_t), gpu.stream);
    gpuMemcpyH2D(ws.dTargets, targetsIn.data(), size_t(S) * sizeof(int32_t), gpu.stream);

    // 1. Frozen Prelude (0 .. coreStart-1) + Per-Muse Identity Embedding -> immutable x_0
    kEmbedLookupBF16(gpu.stream, ws.dIds, bv.embedW, ws.hCur, N_run, D);
    for (int i = 0; i < bv.coreStart; ++i) {
        museLayerForward(gpu, bv, ov, ws, i, B_run, soloMuse, ws.hCur, false, false);
    }
    if (soloMuse >= 0) {
        kAddPerStrandBiasBF16(gpu.stream, ws.hCur,
                              ov.params[ov.embedIdx].paramBF16 + size_t(soloMuse) * D,
                              nullptr, 1, 1, S, D, 1.0f);
    } else {
        kAddPerStrandBiasBF16(gpu.stream, ws.hCur, ov.params[ov.embedIdx].paramBF16,
                              nullptr, 1, ov.K, S, D, 1.0f);
    }
    gpuMemcpyD2D(ws.x0, ws.hCur, nBytes, gpu.stream);

    // 2. Recurrent Core Pass 0 (+ MuseLink if full Choir)
    for (int j = 0; j < coreL; ++j) {
        if (runBackward && fullBpttToPass0) gpuMemcpyD2D(ws.pass0In[j], ws.hCur, nBytes, gpu.stream);
        museLayerForward(gpu, bv, ov, ws, bv.coreStart + j, B_run, soloMuse, ws.hCur, true, false);
    }
    if (soloMuse < 0) {
        if (runBackward && fullBpttToPass0) gpuMemcpyD2D(ws.pass0PostCore, ws.hCur, nBytes, gpu.stream);
        museLinkForward(gpu, bv, ov, ws, ws.hCur, transplantM, transplantSrcMuse);
    }

    // 3. Recurrent Core Laps p = 1 .. activePasses - 1 (anchored bridge + Core + MuseLink + contractive leaky blend)
    const float dt = (activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
    if (activePasses >= 2) {
        gpuMemcpyD2D(ws.hPrevRoll, ws.hCur, nBytes, gpu.stream);
        for (int p = 1; p < activePasses; ++p) {
            float tPhase = std::clamp(float(p) * dt, 0.0f, 1.0f);
            kNatPhasePrepF32(gpu.stream, bv.natGateBase, bv.natGatePhase, bv.natPhaseProj,
                             ws.alphaDF32, nullptr, ws.phaseVecF32, D, bv.phaseDim, dt, tPhase);
            bool saveLap = runBackward && (p >= bpttStart);
            int slot = p - bpttStart;
            if (saveLap) gpuMemcpyD2D(ws.lapHPrev[slot], ws.hPrevRoll, nBytes, gpu.stream);

            kTorusInjectBF16(gpu.stream, ws.hPrevRoll, ws.x0,
                             bv.natBetaH, bv.natBetaX, bv.natBridgeW, ws.phaseVecF32,
                             ws.hCur, N_run, D, bv.normEps);
            for (int j = 0; j < coreL; ++j) {
                if (saveLap) gpuMemcpyD2D(ws.lapLayerIn[slot][j], ws.hCur, nBytes, gpu.stream);
                museLayerForward(gpu, bv, ov, ws, bv.coreStart + j, B_run, soloMuse, ws.hCur, true, false);
            }
            if (soloMuse < 0) {
                if (saveLap) gpuMemcpyD2D(ws.lapPostCore[slot], ws.hCur, nBytes, gpu.stream);
                museLinkForward(gpu, bv, ov, ws, ws.hCur, transplantM, transplantSrcMuse);
            }
            if (saveLap) gpuMemcpyD2D(ws.lapAfterLink[slot], ws.hCur, nBytes, gpu.stream);
            kLeakyBlendPerChanBF16(gpu.stream, ws.hPrevRoll, ws.hCur, ws.alphaDF32, ws.hPrevRoll, N_run, D);
        }
        gpuMemcpyD2D(ws.hCur, ws.hPrevRoll, nBytes, gpu.stream);
    }

    // 4. Gauge-Anchored MuseMerge (when full Choir) -> Coda (B=1) -> Final RMSNorm -> Chunked CE
    if (soloMuse < 0) {
        kMuseMergeFwdBF16(gpu.stream, ws.hCur, ov.params[ov.mergeGateWIdx].masterF32, nullptr,
                          ws.hMerged, ws.wMerge, 1, ov.K, S, D, -1, 1.0f, bv.normEps);
    } else {
        gpuMemcpyD2D(ws.hMerged, ws.hCur, sBytes, gpu.stream);
    }

    for (int j = 0; j < codaL; ++j) {
        if (runBackward) gpuMemcpyD2D(ws.codaIn[j], ws.hMerged, sBytes, gpu.stream);
        museLayerForward(gpu, bv, ov, ws, bv.coreEnd + j, 1, 0, ws.hMerged, false, false);
    }
    kRmsNormBF16(gpu.stream, ws.hMerged, bv.finalNormW, ws.hFinalNorm, S, D, bv.normEps);

    if (lastLogitsOut) {
        gpuLinearBF16ToF32(gpu, ws.hFinalNorm + size_t(S - 1) * D, bv.embedW, ws.cLogits, 1, V, D);
        lastLogitsOut->resize(V);
        gpuMemcpyD2H(lastLogitsOut->data(), ws.cLogits, size_t(V) * sizeof(float), gpu.stream);
        gpuSync(gpu.stream);
    }

    // Cross-entropy over [lossStartPos .. S-1]
    int validToks = std::max(1, S - lossStartPos);
    float gradScale = 1.0f / float(validToks);
    gpuMemsetZero(ws.dLossSum, sizeof(float), gpu.stream);
    if (runBackward) gpuMemsetZero(ws.dTmp1, sBytes, gpu.stream);

    for (int off = lossStartPos; off < S; off += ws.chunkToks) {
        int nc = std::min(ws.chunkToks, S - off);
        const uint16_t *hSl = ws.hFinalNorm + size_t(off) * D;
        gpuLinearBF16ToF32(gpu, hSl, bv.embedW, ws.cLogits, nc, V, D);
        kCrossEntropyChunkFwdBwd(gpu.stream, ws.cLogits, ws.dTargets + off,
                                 runBackward ? ws.cDLogits : nullptr,
                                 ws.dLossSum, nc, V, gradScale);
        if (runBackward) {
            gpuGemmBF16(gpu, false, false, ws.cDLogits, bv.embedW,
                        ws.dTmp1 + size_t(off) * D, nc, D, V, 1.0f, 0.0f);
        }
    }

    float lossHost = 0.0f;
    gpuMemcpyD2H(&lossHost, ws.dLossSum, sizeof(float), gpu.stream);
    gpuSync(gpu.stream);
    double totalLoss = double(lossHost) / double(validToks);

    // Optional auxiliary domain router supervision loss on MuseMerge weights w[S, K]
    bool doRouterAux = (soloMuse < 0 && targetRouterMuse >= 0 && targetRouterMuse < ov.K && routerAuxW > 0.0f);
    if (doRouterAux) {
        std::vector<float> wHost(size_t(S) * ov.K);
        gpuMemcpyD2H(wHost.data(), ws.wMerge, wHost.size() * sizeof(float), gpu.stream);
        gpuSync(gpu.stream);
        double rLoss = 0.0;
        std::vector<float> dWExt(size_t(S) * ov.K, 0.0f);
        for (int s = 0; s < S; ++s) {
            float wt = std::max(1e-6f, wHost[size_t(s) * ov.K + targetRouterMuse]);
            rLoss += -std::log(double(wt));
            // d(-routerAuxW * log(w_t) / S) / d(w_k) = -routerAuxW / (S * w_t) if k == target else 0
            dWExt[size_t(s) * ov.K + targetRouterMuse] = -routerAuxW / (float(S) * wt);
        }
        totalLoss += double(routerAuxW) * (rLoss / double(S));
        if (runBackward) gpuMemcpyH2D(ws.dWExtF32, dWExt.data(), dWExt.size() * sizeof(float), gpu.stream);
    } else if (runBackward && soloMuse < 0) {
        gpuMemsetZero(ws.dWExtF32, size_t(S) * ov.K * sizeof(float), gpu.stream);
    }

    if (!runBackward) return totalLoss;

    // 5. Final RMSNorm & Coda Backward -> dMergedF32 [S, D]
    gpuMemsetZero(ws.dMergedF32, size_t(S) * D * sizeof(float), gpu.stream);
    kRmsNormBwdBF16(gpu.stream, ws.hMerged, bv.finalNormW, ws.dTmp1, ws.dTmp2, nullptr, S, D, bv.normEps);
    kAddBF16ToF32(gpu.stream, ws.dMergedF32, ws.dTmp2, S * D, 1.0f);
    for (int j = codaL - 1; j >= 0; --j) {
        museLayerBackward(gpu, bv, ov, ws, bv.coreEnd + j, 1, 0, ws.codaIn[j], false, ws.dMergedF32);
    }

    // 6. MuseMerge Backward -> dHF32 [K*S, D]
    gpuMemsetZero(ws.dHF32, nF32, gpu.stream);
    gpuMemsetZero(ws.dX0F32, nF32, gpu.stream);
    if (soloMuse < 0) {
        kMuseMergeBwdBF16(gpu.stream, ws.hCur, ov.params[ov.mergeGateWIdx].masterF32, ws.wMerge,
                          ws.dMergedF32, doRouterAux ? ws.dWExtF32 : nullptr,
                          ws.dHF32, ov.params[ov.mergeGateWIdx].gradF32,
                          1, ov.K, S, D, -1, 1.0f, bv.normEps);
    } else {
        gpuMemcpyD2D(ws.dHF32, ws.dMergedF32, nF32, gpu.stream);
    }

    // 7. Exact Multi-Lap BPTT through recurrent laps
    for (int slot = nBpttLaps - 1; slot >= 0; --slot) {
        int p = bpttStart + slot;
        float tPhase = std::clamp(float(p) * dt, 0.0f, 1.0f);
        kNatPhasePrepF32(gpu.stream, bv.natGateBase, bv.natGatePhase, bv.natPhaseProj,
                         ws.alphaDF32, nullptr, ws.phaseVecF32, D, bv.phaseDim, dt, tPhase);

        gpuMemsetZero(ws.dNextHF32, nF32, gpu.stream);
        kLeakyBlendPerChanBwdBF16(gpu.stream, ws.lapHPrev[slot], ws.lapAfterLink[slot],
                                  ws.dHF32, ws.alphaDF32, ws.dNextHF32, ws.dTmp4, nullptr, N_run, D);
        kBF16ToF32(gpu.stream, ws.dTmp4, ws.dHF32, N_run * D);

        if (soloMuse < 0) {
            museLinkBackward(gpu, bv, ov, ws, ws.lapPostCore[slot], ws.dHF32);
        }
        for (int j = coreL - 1; j >= 0; --j) {
            museLayerBackward(gpu, bv, ov, ws, bv.coreStart + j, B_run, soloMuse,
                              ws.lapLayerIn[slot][j], true, ws.dHF32);
        }
        kTorusInjectBwdBF16(gpu.stream, ws.lapHPrev[slot], ws.x0,
                            bv.natBetaH, bv.natBetaX, bv.natBridgeW, ws.dHF32,
                            ws.dNextHF32, ws.dX0F32,
                            nullptr, nullptr, nullptr, nullptr, N_run, D, bv.normEps);
        gpuMemcpyD2D(ws.dHF32, ws.dNextHF32, nF32, gpu.stream);
    }

    // 8. Core Pass-0 Backward -> adds into dX0F32
    if (fullBpttToPass0) {
        if (soloMuse < 0) {
            museLinkBackward(gpu, bv, ov, ws, ws.pass0PostCore, ws.dHF32);
        }
        for (int j = coreL - 1; j >= 0; --j) {
            museLayerBackward(gpu, bv, ov, ws, bv.coreStart + j, B_run, soloMuse,
                              ws.pass0In[j], true, ws.dHF32);
        }
        kAddF32Inplace(gpu.stream, ws.dX0F32, ws.dHF32, N_run * D, 1.0f);
    }

    // 9. Per-Muse Identity Embedding Gradient: sum over S positions into muses.embed.gradF32[k, D]
    // (dX0F32 is [B_run, S, D] F32 -> convert to BF16 in dTmp4 and use kAccumStrandEmbedGrad!)
    kF32ToBF16(gpu.stream, ws.dX0F32, ws.dTmp4, N_run * D);
    if (soloMuse >= 0) {
        kAccumStrandEmbedGrad(gpu.stream, ws.dTmp4,
                              ov.params[ov.embedIdx].gradF32 + size_t(soloMuse) * D,
                              1, 1, S, D);
    } else {
        kAccumStrandEmbedGrad(gpu.stream, ws.dTmp4, ov.params[ov.embedIdx].gradF32, 1, ov.K, S, D);
    }

    return totalLoss;
}

// ── Procedural Rung-2 Causal Recombination Episode Generator (arXiv:2611.26018) ─
struct Rung2Pair {
    std::vector<int32_t> recipIds; // [K * S]
    std::vector<int32_t> donorIds; // [K * S]
    std::vector<int32_t> targets;  // [S]
    int lossStartPos = 0;
    int32_t tokIgnore = 0;         // Recipient's own location (LocA)
    int32_t tokRelay = 0;          // Donor's final location (LocD)
    int32_t tokRecombine = 0;      // Hybrid: Donor's holder (NameB) + Recipient's map -> LocB!
};

static bool buildRung2Pair(const BpeTokenizer &tok, int K, int S, std::mt19937_64 &rng, Rung2Pair &out) {
    static const char *kNames[] = {"Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry"};
    static const char *kItems[] = {"lantern", "compass", "scroll", "chalice", "crystal", "astrolabe"};
    static const char *kLocs[]  = {"garden", "harbor", "library", "observatory", "temple", "tower", "market", "citadel"};

    auto pickDiff = [&](int n, int count) {
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);
        idx.resize(count);
        return idx;
    };

    auto ni = pickDiff(8, 2);
    auto ii = pickDiff(6, 2);
    auto li = pickDiff(8, 4);

    std::string nameA = kNames[ni[0]], nameB = kNames[ni[1]];
    std::string itemX = kItems[ii[0]], itemY = kItems[ii[1]];
    std::string locA = kLocs[li[0]], locB = kLocs[li[1]], locC = kLocs[li[2]], locD = kLocs[li[3]];

    // Ensure single-token answers for clean Rung-2 classification
    auto tA = tok.encode(" " + locA);
    auto tB = tok.encode(" " + locB);
    auto tD = tok.encode(" " + locD);
    if (tA.empty() || tB.empty() || tD.empty()) return false;
    out.tokIgnore    = tA[0];
    out.tokRecombine = tB[0];
    out.tokRelay     = tD[0];

    std::string query = " Question: Where is the " + itemX + "? Answer:";
    std::string clioRecip = "Chronicle: " + nameA + " holds the " + itemX + ". " + nameB + " holds the " + itemY + "." + query;
    std::string clioDonor = "Chronicle: " + nameB + " holds the " + itemX + ". " + nameA + " holds the " + itemY + "." + query;
    std::string callRecip = "Atlas: " + nameA + " is at the " + locA + ". " + nameB + " is at the " + locB + "." + query;
    std::string callDonor = "Atlas: " + nameA + " is at the " + locC + ". " + nameB + " is at the " + locD + "." + query;
    std::string otherCtx  = "Choir: Recombine the chronicle holder with the atlas place." + query;

    int32_t pad = tok.eosId();
    auto packRightAligned = [&](const std::string &txt, int32_t ansTok) {
        auto ids = tok.encode(txt);
        std::vector<int32_t> seq(S, pad);
        // Place prompt so final token predicts ansTok at position S-2 (target at S-2 is ansTok)
        int maxP = std::max(1, S - 2);
        int len = std::min(int(ids.size()), maxP);
        int start = maxP - len;
        for (int i = 0; i < len; ++i) seq[start + i] = ids[ids.size() - len + i];
        seq[S - 1] = ansTok;
        return seq;
    };

    out.recipIds.assign(size_t(K) * S, pad);
    out.donorIds.assign(size_t(K) * S, pad);
    for (int k = 0; k < K; ++k) {
        std::string rTxt = (k == 1) ? clioRecip : ((k == 0) ? callRecip : otherCtx);
        std::string dTxt = (k == 1) ? clioDonor : ((k == 0) ? callDonor : otherCtx);
        auto rSeq = packRightAligned(rTxt, out.tokIgnore);
        auto dSeq = packRightAligned(dTxt, out.tokRelay);
        std::memcpy(out.recipIds.data() + size_t(k) * S, rSeq.data(), size_t(S) * sizeof(int32_t));
        std::memcpy(out.donorIds.data() + size_t(k) * S, dSeq.data(), size_t(S) * sizeof(int32_t));
    }
    out.targets.assign(S, pad);
    for (int t = 0; t + 1 < S; ++t) out.targets[t] = out.recipIds[t + 1];
    out.targets[S - 2] = out.tokIgnore; // exact prediction position!
    out.lossStartPos = S - 2;
    return true;
}

static bool saveMuseOverlayCheckpoint(const std::string &dir, const BaseView &bv,
                                      const MuseOverlay &ov, const BraidEngine::MuseTrainConfig &mcfg,
                                      const std::string &baseModelRef, void *stream) {
    QDir().mkpath(QString::fromStdString(dir));
    std::vector<std::vector<uint16_t>> ownedBf;
    std::vector<std::vector<float>> ownedF32;
    std::vector<WriteTensor> wlist;
    ownedBf.reserve(ov.params.size());
    ownedF32.reserve(8);

    for (const auto &p : ov.params) {
        if (p.dtype == "F32") {
            std::vector<float> buf(p.numel);
            gpuMemcpyD2H(buf.data(), p.masterF32, p.numel * sizeof(float), stream);
            gpuSync(stream);
            ownedF32.push_back(std::move(buf));
            const auto &ref = ownedF32.back();
            wlist.push_back({p.name, "F32", p.shape, ref.data(), ref.size() * sizeof(float)});
        } else {
            std::vector<uint16_t> buf(p.numel);
            gpuMemcpyD2H(buf.data(), p.paramBF16, p.numel * sizeof(uint16_t), stream);
            gpuSync(stream);
            ownedBf.push_back(std::move(buf));
            const auto &ref = ownedBf.back();
            wlist.push_back({p.name, "BF16", p.shape, ref.data(), ref.size() * sizeof(uint16_t)});
        }
    }
    std::string wErr;
    if (!writeSafeTensors(dir + "/overlay.safetensors", wlist, &wErr)) {
        fprintf(stderr, "[muses] Failed saving overlay.safetensors: %s\n", wErr.c_str());
        return false;
    }

    QJsonArray namesArr;
    for (const auto &nm : mcfg.museNames) {
        QString qn = QString::fromStdString(nm);
        if (!qn.isEmpty()) qn[0] = qn[0].toUpper();
        namesArr.append(qn);
    }

    QJsonObject cfg;
    cfg["architectures"] = QJsonArray{"BraidToroidV2Muses"};
    cfg["base_model"] = QString::fromStdString(baseModelRef);
    cfg["torus_arch"] = "toroid_v2_muses";
    cfg["torus_mode"] = "muses";
    cfg["torus_version"] = 2;
    cfg["torus_passes"] = mcfg.maxPasses;
    cfg["torus_start"] = bv.coreStart;
    cfg["torus_end"] = bv.coreEnd;
    cfg["torus_phase_dim"] = bv.phaseDim;
    cfg["torus_delta_rank"] = mcfg.deltaRank;
    cfg["torus_link_rank"] = mcfg.linkRank;
    cfg["torus_euler_scale"] = true;
    cfg["hidden_size"] = bv.D;
    cfg["num_layers"] = bv.numL;
    cfg["num_attention_heads"] = bv.Hq;
    cfg["num_kv_heads"] = bv.Hkv;
    cfg["head_dim"] = bv.Dh;
    cfg["intermediate_size"] = bv.FFN;
    cfg["vocab_size"] = bv.V;
    cfg["max_position_embeddings"] = 4096;
    cfg["rope_theta"] = double(bv.ropeTheta);
    cfg["norm_eps"] = double(bv.normEps);
    cfg["qk_norm"] = true;
    cfg["tie_word_embeddings"] = true;
    cfg["attn_res"] = false;
    cfg["strand_k"] = ov.K;
    cfg["strand_names"] = namesArr;
    {
        QFile f(QString::fromStdString(dir + "/config.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(cfg).toJson(QJsonDocument::Indented));
    }
    {
        QFile f(QString::fromStdString(dir + "/aliases.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(namesArr).toJson(QJsonDocument::Indented));
    }
    return true;
}

} // namespace

// ── Phase-2 Nine Greek Muses Toroid Choir Training Loop ──────────────────────

QJsonObject BraidEngine::trainMuseChoir(const MuseTrainConfig &mcfg, std::atomic<bool> &cancelFlag) {
    QJsonObject res;
    std::string err;
    if (!loadModel(mcfg.baseModel, &err)) {
        res["ok"] = false;
        res["error"] = QString::fromStdString("Failed to load base model: " + err);
        return res;
    }
    if (m_cfg.torusArch != "toroid_v2_native" && m_cfg.torusArch != "toroid_v2_muses") {
        res["ok"] = false;
        res["error"] = "Base model must be a toroid_v2_native checkpoint";
        return res;
    }

    MuseShardBank bank;
    if (!bank.open(mcfg.musesDir, mcfg.museNames, mcfg.wikiUpsample, &err)) {
        res["ok"] = false;
        res["error"] = QString::fromStdString(err);
        return res;
    }

    std::lock_guard<std::mutex> lk(m_mutex);
    const int K = int(mcfg.museNames.size());
    BaseView bv;
    bv.V = m_cfg.vocabSize; bv.D = m_cfg.hiddenSize;
    bv.Hq = m_cfg.numHeads; bv.Hkv = m_cfg.numKvHeads; bv.Dh = m_cfg.headDim; bv.FFN = m_cfg.intermediateSize;
    bv.numL = m_cfg.numLayers; bv.coreStart = m_cfg.torusStart; bv.coreEnd = m_cfg.torusEnd;
    bv.phaseDim = m_torus.phaseDim; bv.ropeTheta = m_cfg.ropeTheta; bv.normEps = m_cfg.normEps;
    bv.embedW = m_embedW; bv.finalNormW = m_finalNormW; bv.layers = &m_layers;
    bv.natBetaH = m_torus.natBetaH; bv.natBetaX = m_torus.natBetaX; bv.natBridgeW = m_torus.natBridgeW;
    bv.natPhaseProj = m_torus.natPhaseProj; bv.natGateBase = m_torus.natGateBase; bv.natGatePhase = m_torus.natGatePhase;

    MuseOverlay ov;
    ov.init(K, bv.D, bv.Hq, bv.Hkv, bv.Dh, bv.FFN, bv.coreStart, bv.coreEnd,
            mcfg.deltaRank, mcfg.linkRank, mcfg.zeroAsymAblation, mcfg.seed, m_gpu.stream);

    MuseTrainWS ws;
    ws.alloc(bv, K, mcfg.seqLen, mcfg.bpttSteps, mcfg.deltaRank, mcfg.linkRank);
    gpuSync(m_gpu.stream);
    gpuQueryMem(m_gpu);

    std::string outDir = mcfg.runDir + "/" + mcfg.runName;
    QDir().mkpath(QString::fromStdString(outDir));
    double vramGB = double(m_gpu.totalMemBytes - m_gpu.freeMemBytes) / (1024.0 * 1024.0 * 1024.0);

    fprintf(stdout,
            "\n=== BRAID PHASE-2 NINE GREEK MUSES TOROID CHOIR TRAINING ===\n"
            "  Run      : %s -> %s\n"
            "  Base     : %s (D=%d, %dL, core=%d..%d)\n"
            "  Overlay  : %.2fM trainable params (K=%d Muses, rDelta=%d, rLink=%d, J_asym=%s)\n"
            "  Stages   : Stage A Solo=%d steps | Stage B Choir=%d steps (N in [2..%d], recombineMix=%.2f)\n"
            "  VRAM     : %.2f / %.2f GB on %s\n"
            "============================================================\n",
            mcfg.runName.c_str(), outDir.c_str(), mcfg.baseModel.c_str(),
            bv.D, bv.numL, bv.coreStart, bv.coreEnd,
            double(ov.totalParams()) / 1e6, K, mcfg.deltaRank, mcfg.linkRank,
            mcfg.zeroAsymAblation ? "ABLATED (0)" : "ACTIVE (directed)",
            mcfg.soloSteps, mcfg.choirSteps, mcfg.maxPasses, mcfg.recombineMix,
            vramGB, double(m_gpu.totalMemBytes) / (1024.0 * 1024.0 * 1024.0), m_gpu.deviceName.c_str());
    fflush(stdout);

    std::mt19937_64 rng(mcfg.seed);
    int totalSteps = mcfg.soloSteps + mcfg.choirSteps;
    auto t0 = std::chrono::steady_clock::now();

    auto doOptimStep = [&](int stepNow, float lrScale) {
        if (mcfg.zeroAsymAblation) {
            gpuMemsetZero(ov.params[ov.linkJAsymIdx].gradF32, ov.params[ov.linkJAsymIdx].numel * sizeof(float), m_gpu.stream);
        }
        gpuMemsetZero(ws.dGradNormSq, sizeof(float), m_gpu.stream);
        for (const auto &p : ov.params) kGradNormSqF32(m_gpu.stream, p.gradF32, ws.dGradNormSq, int(p.numel));
        float gSq = 0.0f;
        gpuMemcpyD2H(&gSq, ws.dGradNormSq, sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        float gNorm = std::sqrt(std::max(0.0f, gSq));
        float clip = (gNorm > 1.0f) ? (1.0f / gNorm) : 1.0f;
        float bc1 = 1.0f - std::pow(0.9f, float(stepNow));
        float bc2 = 1.0f - std::pow(0.95f, float(stepNow));
        for (auto &p : ov.params) {
            float baseLr = p.isLink ? mcfg.linkLr : mcfg.lr;
            float pLr = baseLr * lrScale;
            float wd = p.weightDecay ? 0.01f : 0.0f;
            kAdamWStepF32(m_gpu.stream, p.masterF32, p.paramBF16, p.gradF32, p.mState, p.vState,
                          int(p.numel), pLr, 0.9f, 0.95f, 1e-8f, wd, bc1, bc2, clip);
        }
        gpuSync(m_gpu.stream);
        return gNorm;
    };

    // ── Stage A: Per-Muse Solo Domain Specialization ─────────────────────────
    std::vector<int32_t> xSeq, ySeq;
    for (int step = 1; step <= mcfg.soloSteps && !cancelFlag.load(); ++step) {
        for (auto &p : ov.params) gpuMemsetZero(p.gradF32, p.numel * sizeof(float), m_gpu.stream);
        double lossSum = 0.0;
        for (int acc = 0; acc < mcfg.gradAccum; ++acc) {
            int k = int((size_t(step - 1) * mcfg.gradAccum + acc) % K);
            bank.sampleSeq(k, mcfg.seqLen, rng, xSeq, ySeq);
            int pNow = (mcfg.maxPasses <= 2) ? mcfg.maxPasses : (2 + int(rng() % uint64_t(mcfg.maxPasses - 1)));
            lossSum += museChoirFwdBwd(m_gpu, bv, ov, ws, xSeq, ySeq, k, pNow, mcfg.bpttSteps, -1, 0.0f, true);
        }
        float invA = 1.0f / float(mcfg.gradAccum);
        for (auto &p : ov.params) kScaleInplaceF32(m_gpu.stream, p.gradF32, invA, int(p.numel));
        float prog = float(step) / float(std::max(1, mcfg.soloSteps));
        float lrS = (step <= 50) ? (float(step) / 50.0f) : (0.15f + 0.85f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
        float gn = doOptimStep(step, lrS);
        if (step == 1 || step % 50 == 0 || step == mcfg.soloSteps) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stdout, "[Stage A Solo] step %4d/%d | loss %.4f | gnorm %.3f | %.0fs\n",
                    step, mcfg.soloSteps, lossSum / mcfg.gradAccum, gn, sec);
            fflush(stdout);
        }
    }

    // ── Stage B: Coupled 9-Muse Choir + Directed Antisymmetric Flux + Rung-2 Recombination ─
    for (int step = 1; step <= mcfg.choirSteps && !cancelFlag.load(); ++step) {
        for (auto &p : ov.params) gpuMemsetZero(p.gradF32, p.numel * sizeof(float), m_gpu.stream);
        double lossSum = 0.0;
        for (int acc = 0; acc < mcfg.gradAccum; ++acc) {
            bool doRecomb = (double(rng() % 1000) / 1000.0) < double(mcfg.recombineMix);
            int pNow = (mcfg.maxPasses <= 2) ? mcfg.maxPasses : (2 + int(rng() % uint64_t(mcfg.maxPasses - 1)));
            Rung2Pair rp;
            if (doRecomb && buildRung2Pair(m_tok, K, mcfg.seqLen, rng, rp)) {
                lossSum += museChoirFwdBwd(m_gpu, bv, ov, ws, rp.recipIds, rp.targets,
                                           -1, pNow, mcfg.bpttSteps, -1, 0.0f, true, rp.lossStartPos);
            } else {
                int kDom = int(rng() % K);
                bank.sampleSeq(kDom, mcfg.seqLen, rng, xSeq, ySeq);
                std::vector<int32_t> broadIds(size_t(K) * mcfg.seqLen);
                for (int k = 0; k < K; ++k) {
                    std::memcpy(broadIds.data() + size_t(k) * mcfg.seqLen, xSeq.data(), size_t(mcfg.seqLen) * sizeof(int32_t));
                }
                lossSum += museChoirFwdBwd(m_gpu, bv, ov, ws, broadIds, ySeq,
                                           -1, pNow, mcfg.bpttSteps, kDom, mcfg.routerAuxWeight, true);
            }
        }
        float invA = 1.0f / float(mcfg.gradAccum);
        for (auto &p : ov.params) kScaleInplaceF32(m_gpu.stream, p.gradF32, invA, int(p.numel));
        float prog = float(step) / float(std::max(1, mcfg.choirSteps));
        float lrS = (step <= 40) ? (float(step) / 40.0f) : (0.10f + 0.90f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
        float gn = doOptimStep(mcfg.soloSteps + step, lrS);
        if (step == 1 || step % 50 == 0 || step == mcfg.choirSteps) {
            std::vector<float> jS(K * K), jA(K * K);
            gpuMemcpyD2H(jS.data(), ov.params[ov.linkJSymIdx].masterF32, jS.size() * 4, m_gpu.stream);
            gpuMemcpyD2H(jA.data(), ov.params[ov.linkJAsymIdx].masterF32, jA.size() * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double nS = 0.0, nA = 0.0;
            for (int r = 0; r < K; ++r) for (int c = 0; c < K; ++c) if (r != c) {
                double s = 0.5 * (jS[r * K + c] + jS[c * K + r]);
                double a = 0.5 * (jA[r * K + c] - jA[c * K + r]);
                nS += s * s; nA += a * a;
            }
            nS = std::sqrt(nS); nA = std::sqrt(nA);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stdout, "[Stage B Choir] step %4d/%d | loss %.4f | gnorm %.3f | ||J_s||=%.3f ||J_a||=%.3f (a/s=%.2f) | %.0fs\n",
                    step, mcfg.choirSteps, lossSum / mcfg.gradAccum, gn, nS, nA, nA / std::max(1e-6, nS), sec);
            fflush(stdout);
        }
    }

    // Save compact ~22 MB overlay.safetensors + config.json + aliases.json
    saveMuseOverlayCheckpoint(outDir, bv, ov, mcfg, mcfg.baseModel, m_gpu.stream);
    if (mcfg.exportSymlink) {
        std::string linkDir = m_repoRoot + "/checkpoints";
        QDir().mkpath(QString::fromStdString(linkDir));
        std::string linkPath = linkDir + "/" + mcfg.runName;
        ::unlink(linkPath.c_str());
        if (::symlink(outDir.c_str(), linkPath.c_str()) != 0) {
            fprintf(stderr, "[muses] Warning: symlink %s -> %s failed\n", linkPath.c_str(), outDir.c_str());
        }
    }

    // Quick inline Rung-2 Causal Transplant Check on trained Choir!
    int nIgn = 0, nRel = 0, nRec = 0, nTot = 0;
    uint16_t *donorMsgBuf = static_cast<uint16_t *>(gpuAlloc(size_t(K) * mcfg.seqLen * mcfg.linkRank * sizeof(uint16_t)));
    std::mt19937_64 evalRng(9001);
    for (int ep = 0; ep < 32; ++ep) {
        Rung2Pair rp;
        if (!buildRung2Pair(m_tok, K, mcfg.seqLen, evalRng, rp)) continue;
        // 1. Run Donor forward to capture Clio's broadcast message M[1] in ws.mLinkM
        museChoirFwdBwd(m_gpu, bv, ov, ws, rp.donorIds, rp.targets, -1, mcfg.maxPasses, mcfg.bpttSteps, -1, 0.0f, false);
        gpuMemcpyD2D(donorMsgBuf, ws.mLinkM, size_t(K) * mcfg.seqLen * mcfg.linkRank * sizeof(uint16_t), m_gpu.stream);
        // 2. Run Recipient with Donor Clio's broadcast transplanted! Read logits at prediction pos S-2
        std::vector<float> logits;
        museChoirFwdBwd(m_gpu, bv, ov, ws, rp.recipIds, rp.targets, -1, mcfg.maxPasses, mcfg.bpttSteps, -1, 0.0f, false,
                        rp.lossStartPos, donorMsgBuf, 1, nullptr);
        gpuLinearBF16ToF32(m_gpu, ws.hFinalNorm + size_t(mcfg.seqLen - 2) * bv.D, bv.embedW, ws.cLogits, 1, bv.V, bv.D);
        logits.resize(bv.V);
        gpuMemcpyD2H(logits.data(), ws.cLogits, size_t(bv.V) * sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        float sIgn = logits[rp.tokIgnore], sRel = logits[rp.tokRelay], sRec = logits[rp.tokRecombine];
        if (sRec >= sIgn && sRec >= sRel) nRec++;
        else if (sRel >= sIgn) nRel++;
        else nIgn++;
        nTot++;
    }
    gpuFree(donorMsgBuf);

    fprintf(stdout,
            "\n=== RUNG-2 CAUSAL TRANSPLANT VERDICT (32 Donor->Recipient Pairs, arXiv:2611.26018) ===\n"
            "  Recombine (Hybrid!) : %d/%d (%.1f%%)\n"
            "  Relay (Donor Copy)  : %d/%d (%.1f%%)\n"
            "  Ignore (Self Only)  : %d/%d (%.1f%%)\n"
            "======================================================================================\n",
            nRec, nTot, 100.0 * nRec / std::max(1, nTot),
            nRel, nTot, 100.0 * nRel / std::max(1, nTot),
            nIgn, nTot, 100.0 * nIgn / std::max(1, nTot));
    fflush(stdout);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ws.freeAll();
    ov.freeAll();

    res["ok"] = true;
    res["run_name"] = QString::fromStdString(mcfg.runName);
    res["out_dir"] = QString::fromStdString(outDir);
    res["total_steps"] = totalSteps;
    res["elapsed_s"] = std::round(elapsed * 10.0) / 10.0;
    res["rung2_recombine_pct"] = std::round(1000.0 * nRec / std::max(1, nTot)) / 10.0;
    res["rung2_relay_pct"] = std::round(1000.0 * nRel / std::max(1, nTot)) / 10.0;
    res["rung2_ignore_pct"] = std::round(1000.0 * nIgn / std::max(1, nTot)) / 10.0;
    return res;
}

// ── 9x9 Cross-Muse Specialization Matrix & Multi-Pass Flux Benchmark ─────────

QJsonObject BraidEngine::evalMuseChoir(const std::string &musesDir, const std::vector<int> &passList) {
    QJsonObject res;
    if (!m_loaded || !m_torus.musePresent) {
        res["ok"] = false;
        res["error"] = "Load a toroid_v2_muses checkpoint first";
        return res;
    }
    const int K = m_torus.museK;
    std::vector<std::string> names;
    for (int k = 0; k < K; ++k) {
        std::string nm = (k < int(m_aliases.size())) ? m_aliases[k] : ("muse_" + std::to_string(k));
        std::transform(nm.begin(), nm.end(), nm.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        names.push_back(nm);
    }
    MuseShardBank bank;
    std::string err;
    if (!bank.open(musesDir, names, 1.0, &err)) {
        res["ok"] = false;
        res["error"] = QString::fromStdString(err);
        return res;
    }

    // Report symmetric vs antisymmetric coupling norms
    double nS = 0.0, nA = 0.0;
    if (int(m_torus.museJSymHost.size()) == K * K && int(m_torus.museJAsymHost.size()) == K * K) {
        for (int r = 0; r < K; ++r) for (int c = 0; c < K; ++c) if (r != c) {
            double s = 0.5 * (m_torus.museJSymHost[r * K + c] + m_torus.museJSymHost[c * K + r]);
            double a = 0.5 * (m_torus.museJAsymHost[r * K + c] - m_torus.museJAsymHost[c * K + r]);
            nS += s * s; nA += a * a;
        }
    }
    nS = std::sqrt(nS); nA = std::sqrt(nA);

    fprintf(stdout, "\n=== NINE GREEK MUSES CHOIR EVALUATION (||J_sym||=%.4f, ||J_asym||=%.4f, ratio=%.3f) ===\n",
            nS, nA, nA / std::max(1e-6, nS));

    QJsonObject byPass;
    for (int p : passList) {
        int prevP = m_ctrl.loopPasses;
        m_ctrl.loopPasses = p;
        double chorusSum = 0.0;
        QJsonObject domPpls;
        for (int dom = 0; dom < K; ++dom) {
            std::vector<int32_t> x, y;
            if (!bank.getValSeq(dom, 0, 128, x, y)) continue;
            std::vector<int32_t> kIds(size_t(K) * x.size());
            for (int k = 0; k < K; ++k) std::memcpy(kIds.data() + size_t(k) * x.size(), x.data(), x.size() * sizeof(int32_t));
            ForwardOptions fo;
            fo.useStrands = true;
            fo.mergeMid = true;
            fo.recordMass = false;
            ForwardOutput fOut;
            // Eval PPL on positions 64..95 using live KV-cached incremental forward (fast & tests KV path!)
            double nll = 0.0;
            int cnt = 0;
            resetKvCache();
            fo.useKvCache = true;
            fo.posOffset = 0;
            std::vector<int32_t> pref(size_t(K) * 65);
            for (int k = 0; k < K; ++k) std::memcpy(pref.data() + size_t(k) * 65, x.data(), 65 * sizeof(int32_t));
            if (forward(pref, K, 65, {}, {}, fo, fOut)) {
                auto addLogp = [&](int32_t targetId) {
                    const float *lg = fOut.logitsLast.data();
                    float mx = *std::max_element(lg, lg + m_cfg.vocabSize);
                    double sumE = 0.0;
                    for (int v = 0; v < m_cfg.vocabSize; ++v) sumE += std::exp(double(lg[v] - mx));
                    nll += -(double(lg[targetId] - mx) - std::log(sumE));
                    cnt++;
                };
                addLogp(y[64]);
                std::vector<int32_t> stepIds(K);
                for (int t = 65; t < 96; ++t) {
                    for (int k = 0; k < K; ++k) stepIds[k] = x[t];
                    fo.posOffset = t;
                    if (!forward(stepIds, K, 1, {}, {}, fo, fOut)) break;
                    addLogp(y[t]);
                }
            }
            double ppl = cnt ? std::exp(std::min(20.0, nll / cnt)) : 0.0;
            domPpls[QString::fromStdString(names[dom])] = std::round(ppl * 100.0) / 100.0;
            chorusSum += ppl;
        }
        m_ctrl.loopPasses = prevP;
        double meanPpl = chorusSum / double(std::max(1, K));
        fprintf(stdout, "  Pass N=%2d | Mean 9-Muse Val PPL = %.2f\n", p, meanPpl);
        fflush(stdout);
        domPpls["mean_ppl"] = std::round(meanPpl * 100.0) / 100.0;
        byPass[QString::number(p)] = domPpls;
    }

    res["ok"] = true;
    res["j_sym_norm"] = std::round(nS * 10000.0) / 10000.0;
    res["j_asym_norm"] = std::round(nA * 10000.0) / 10000.0;
    res["by_pass"] = byPass;
    return res;
}

// ── Exhaustive Phase-2 Muse Kernel & End-to-End Finite-Difference GradCheck ──

bool BraidEngine::verifyMuseGradients() {
    fprintf(stdout, "\n=== BRAID PHASE-2 NINE GREEK MUSES GRADIENT VERIFICATION ===\n");
    fflush(stdout);

    std::mt19937_64 rng(202604);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto randF32 = [&](int n, float sc = 0.5f) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) v[i] = nd(rng) * sc;
        return v;
    };
    auto randBF16 = [&](int n, float sc = 0.5f) {
        std::vector<uint16_t> v(n);
        for (int i = 0; i < n; ++i) v[i] = floatToBf16(nd(rng) * sc);
        return v;
    };

    bool allPass = true;
    auto report = [&](const char *name, double analytic, double numeric, double tol) {
        double denom = std::max(1e-6, std::max(std::fabs(analytic), std::fabs(numeric)));
        double rel = std::fabs(analytic - numeric) / denom;
        bool ok = rel <= tol;
        if (!ok) allPass = false;
        fprintf(stdout, "  [%s] %-34s analytic=%+10.5f  numeric=%+10.5f  relErr=%.4f\n",
                ok ? "PASS" : "FAIL", name, analytic, numeric, rel);
        fflush(stdout);
    };

    // 1. Standalone Directed Symmetric + Antisymmetric Cross-Muse Coupling (kMuseLinkMixBwdBF16)
    {
        const int B = 1, K = 5, S = 12, R = 32;
        const int nM = B * K * S * R;
        auto hM = randBF16(nM, 0.5f), hDC = randBF16(nM, 0.5f);
        auto hJS = randF32(K * K, 0.35f), hJA = randF32(K * K, 0.35f), hU = randF32(K * R, 0.25f);
        std::vector<float> hMask(K * K, 1.0f);
        hMask[0 * K + 2] = 0.0f; hMask[3 * K + 1] = 0.4f; // asymmetric hear-mask!

        uint16_t *dM = static_cast<uint16_t *>(gpuAlloc(nM * 2));
        uint16_t *dC = static_cast<uint16_t *>(gpuAlloc(nM * 2));
        uint16_t *dDC = static_cast<uint16_t *>(gpuAlloc(nM * 2));
        uint16_t *dDM = static_cast<uint16_t *>(gpuAlloc(nM * 2));
        float *dJS = static_cast<float *>(gpuAlloc(K * K * 4));
        float *dJA = static_cast<float *>(gpuAlloc(K * K * 4));
        float *dHM = static_cast<float *>(gpuAlloc(K * K * 4));
        float *dU  = static_cast<float *>(gpuAlloc(K * R * 4));
        float *gJS = static_cast<float *>(gpuAlloc(K * K * 4));
        float *gJA = static_cast<float *>(gpuAlloc(K * K * 4));
        float *gU  = static_cast<float *>(gpuAlloc(K * R * 4));

        gpuMemcpyH2D(dM, hM.data(), nM * 2, nullptr);
        gpuMemcpyH2D(dDC, hDC.data(), nM * 2, nullptr);
        gpuMemcpyH2D(dJS, hJS.data(), K * K * 4, nullptr);
        gpuMemcpyH2D(dJA, hJA.data(), K * K * 4, nullptr);
        gpuMemcpyH2D(dHM, hMask.data(), K * K * 4, nullptr);
        gpuMemcpyH2D(dU, hU.data(), K * R * 4, nullptr);
        gpuMemsetZero(gJS, K * K * 4, m_gpu.stream);
        gpuMemsetZero(gJA, K * K * 4, m_gpu.stream);
        gpuMemsetZero(gU,  K * R * 4, m_gpu.stream);

        kMuseLinkMixBwdBF16(m_gpu.stream, dM, dDC, dJS, dJA, dHM, dU, dDM, gJS, gJA, gU, B, K, S, R);
        std::vector<uint16_t> vGM(nM);
        std::vector<float> vGJS(K * K), vGJA(K * K), vGU(K * R);
        gpuMemcpyD2H(vGM.data(), dDM, nM * 2, m_gpu.stream);
        gpuMemcpyD2H(vGJS.data(), gJS, K * K * 4, m_gpu.stream);
        gpuMemcpyD2H(vGJA.data(), gJA, K * K * 4, m_gpu.stream);
        gpuMemcpyD2H(vGU.data(), gU, K * R * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);

        double n2 = 0.0;
        for (uint16_t x : vGM) { float v = bf16ToFloat(x); n2 += double(v) * v; }
        for (float v : vGJS) n2 += double(v) * v;
        for (float v : vGJA) n2 += double(v) * v;
        for (float v : vGU)  n2 += double(v) * v;
        double inv = 1.0 / std::sqrt(std::max(1e-12, n2));
        float eps = 0.15f;
        auto ev = [&](float sgn, std::vector<float> &rM, std::vector<float> &rJS,
                      std::vector<float> &rJA, std::vector<float> &rU) {
            std::vector<uint16_t> pM(nM), ho(nM);
            rM.resize(nM); rJS.resize(K * K); rJA.resize(K * K); rU.resize(K * R);
            for (int i = 0; i < nM; ++i) {
                pM[i] = floatToBf16(bf16ToFloat(hM[i]) + sgn * eps * float(bf16ToFloat(vGM[i]) * inv));
                rM[i] = bf16ToFloat(pM[i]);
            }
            for (int i = 0; i < K * K; ++i) {
                rJS[i] = hJS[i] + sgn * eps * float(vGJS[i] * inv);
                rJA[i] = hJA[i] + sgn * eps * float(vGJA[i] * inv);
            }
            for (int i = 0; i < K * R; ++i) rU[i] = hU[i] + sgn * eps * float(vGU[i] * inv);
            gpuMemcpyH2D(dM, pM.data(), nM * 2, nullptr);
            gpuMemcpyH2D(dJS, rJS.data(), K * K * 4, nullptr);
            gpuMemcpyH2D(dJA, rJA.data(), K * K * 4, nullptr);
            gpuMemcpyH2D(dU, rU.data(), K * R * 4, nullptr);
            kMuseLinkMixBF16(m_gpu.stream, dM, dJS, dJA, dHM, dU, dC, B, K, S, R);
            gpuMemcpyD2H(ho.data(), dC, nM * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double l = 0.0;
            for (int i = 0; i < nM; ++i) l += double(bf16ToFloat(ho[i])) * double(bf16ToFloat(hDC[i]));
            return l;
        };
        std::vector<float> rMp, rJSp, rJAp, rUp, rMm, rJSm, rJAm, rUm;
        double lP = ev(+1.0f, rMp, rJSp, rJAp, rUp), lM = ev(-1.0f, rMm, rJSm, rJAm, rUm);
        double ad = 0.0;
        for (int i = 0; i < nM; ++i)    ad += double(bf16ToFloat(vGM[i])) * double(rMp[i] - rMm[i]);
        for (int i = 0; i < K * K; ++i) ad += double(vGJS[i]) * double(rJSp[i] - rJSm[i]) + double(vGJA[i]) * double(rJAp[i] - rJAm[i]);
        for (int i = 0; i < K * R; ++i) ad += double(vGU[i]) * double(rUp[i] - rUm[i]);
        report("kMuseLinkMixBwdBF16 (all 4)", ad / (2.0 * eps), (lP - lM) / (2.0 * eps), 0.03);
        gpuFree(dM); gpuFree(dC); gpuFree(dDC); gpuFree(dDM);
        gpuFree(dJS); gpuFree(dJA); gpuFree(dHM); gpuFree(dU);
        gpuFree(gJS); gpuFree(gJA); gpuFree(gU);
    }

    // 2. Standalone Gauge-Anchored Muse Consensus Merge (kMuseMergeBwdBF16, incl. dWExt!)
    {
        const int B = 1, K = 5, S = 10, D = 128;
        const int nH = B * K * S * D, nO = B * S * D, nW = B * S * K;
        auto hIn = randBF16(nH, 0.6f);
        auto hGW = randF32(K * D, 0.35f);
        auto hDHO = randF32(nO, 0.5f), hDWE = randF32(nW, 0.4f);

        uint16_t *dIn = static_cast<uint16_t *>(gpuAlloc(nH * 2));
        uint16_t *dOut = static_cast<uint16_t *>(gpuAlloc(nO * 2));
        float *dGW = static_cast<float *>(gpuAlloc(K * D * 4));
        float *dW = static_cast<float *>(gpuAlloc(nW * 4));
        float *dDHO = static_cast<float *>(gpuAlloc(nO * 4));
        float *dDWE = static_cast<float *>(gpuAlloc(nW * 4));
        float *gIn = static_cast<float *>(gpuAlloc(nH * 4));
        float *gGW = static_cast<float *>(gpuAlloc(K * D * 4));

        gpuMemcpyH2D(dIn, hIn.data(), nH * 2, nullptr);
        gpuMemcpyH2D(dGW, hGW.data(), K * D * 4, nullptr);
        gpuMemcpyH2D(dDHO, hDHO.data(), nO * 4, nullptr);
        gpuMemcpyH2D(dDWE, hDWE.data(), nW * 4, nullptr);
        gpuMemsetZero(gIn, nH * 4, m_gpu.stream);
        gpuMemsetZero(gGW, K * D * 4, m_gpu.stream);

        kMuseMergeFwdBF16(m_gpu.stream, dIn, dGW, nullptr, dOut, dW, B, K, S, D, -1, 1.0f, 1e-5f);
        kMuseMergeBwdBF16(m_gpu.stream, dIn, dGW, dW, dDHO, dDWE, gIn, gGW, B, K, S, D, -1, 1.0f, 1e-5f);

        std::vector<float> vGIn(nH), vGGW(K * D);
        gpuMemcpyD2H(vGIn.data(), gIn, nH * 4, m_gpu.stream);
        gpuMemcpyD2H(vGGW.data(), gGW, K * D * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);

        double n2 = 0.0;
        for (float v : vGIn) n2 += double(v) * v;
        for (float v : vGGW) n2 += double(v) * v;
        double inv = 1.0 / std::sqrt(std::max(1e-12, n2));
        float eps = 0.25f;
        auto ev = [&](float sgn, std::vector<float> &rIn, std::vector<float> &rGW) {
            std::vector<uint16_t> pIn(nH), ho(nO);
            std::vector<float> pw(nW);
            rIn.resize(nH); rGW.resize(K * D);
            for (int i = 0; i < nH; ++i) {
                pIn[i] = floatToBf16(bf16ToFloat(hIn[i]) + sgn * eps * float(vGIn[i] * inv));
                rIn[i] = bf16ToFloat(pIn[i]);
            }
            for (int i = 0; i < K * D; ++i) rGW[i] = hGW[i] + sgn * eps * float(vGGW[i] * inv);
            gpuMemcpyH2D(dIn, pIn.data(), nH * 2, nullptr);
            gpuMemcpyH2D(dGW, rGW.data(), K * D * 4, nullptr);
            kMuseMergeFwdBF16(m_gpu.stream, dIn, dGW, nullptr, dOut, dW, B, K, S, D, -1, 1.0f, 1e-5f);
            gpuMemcpyD2H(ho.data(), dOut, nO * 2, m_gpu.stream);
            gpuMemcpyD2H(pw.data(), dW, nW * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double l = 0.0;
            for (int i = 0; i < nO; ++i) l += double(bf16ToFloat(ho[i])) * double(hDHO[i]);
            for (int i = 0; i < nW; ++i) l += double(pw[i]) * double(hDWE[i]);
            return l;
        };
        std::vector<float> rIp, rGp, rIm, rGm;
        double lP = ev(+1.0f, rIp, rGp), lM = ev(-1.0f, rIm, rGm);
        double ad = 0.0;
        for (int i = 0; i < nH; ++i) ad += double(vGIn[i]) * double(rIp[i] - rIm[i]);
        for (int i = 0; i < K * D; ++i) ad += double(vGGW[i]) * double(rGp[i] - rGm[i]);
        report("kMuseMergeBwdBF16 (dH + dGateW)", ad / (2.0 * eps), (lP - lM) / (2.0 * eps), 0.03);
        gpuFree(dIn); gpuFree(dOut); gpuFree(dGW); gpuFree(dW);
        gpuFree(dDHO); gpuFree(dDWE); gpuFree(gIn); gpuFree(gGW);
    }

    // 3. End-to-End Miniature 4-Muse Toroid Choir (2+2x2+2, D=256, Hq=4, Hkv=2, Dh=64, N=2 laps, routerAux=0.25)
    {
        const int V = 128, D = 256, Hq = 4, Hkv = 2, Dh = 64, FFN = 512, numL = 6, K = 4, S = 16;
        const int inner = Hq * Dh, kvInner = Hkv * Dh;
        auto mkGpuBF = [&](size_t n, float sc, float bias = 0.0f) {
            std::vector<uint16_t> h(n);
            for (size_t i = 0; i < n; ++i) h[i] = floatToBf16(bias + nd(rng) * sc);
            uint16_t *d = static_cast<uint16_t *>(gpuAlloc(n * 2));
            gpuMemcpyH2D(d, h.data(), n * 2, nullptr);
            return d;
        };
        auto mkGpuF32 = [&](size_t n, float sc, float bias = 0.0f) {
            std::vector<float> h(n);
            for (size_t i = 0; i < n; ++i) h[i] = bias + nd(rng) * sc;
            float *d = static_cast<float *>(gpuAlloc(n * 4));
            gpuMemcpyH2D(d, h.data(), n * 4, nullptr);
            return d;
        };

        std::vector<LayerWeights> layers(numL);
        for (int i = 0; i < numL; ++i) {
            layers[i].attnNorm = mkGpuBF(D, 0.0f, 1.0f);
            layers[i].ffnNorm  = mkGpuBF(D, 0.0f, 1.0f);
            layers[i].qNorm    = mkGpuBF(Dh, 0.0f, 1.0f);
            layers[i].kNorm    = mkGpuBF(Dh, 0.0f, 1.0f);
            layers[i].qProj    = mkGpuBF(size_t(inner) * D, 0.06f);
            layers[i].kProj    = mkGpuBF(size_t(kvInner) * D, 0.06f);
            layers[i].vProj    = mkGpuBF(size_t(kvInner) * D, 0.06f);
            layers[i].oProj    = mkGpuBF(size_t(D) * inner, 0.04f);
            layers[i].gateProj = mkGpuBF(size_t(FFN) * D, 0.06f);
            layers[i].upProj   = mkGpuBF(size_t(FFN) * D, 0.06f);
            layers[i].downProj = mkGpuBF(size_t(D) * FFN, 0.04f);
        }
        uint16_t *embedW = mkGpuBF(size_t(V) * D, 0.10f);
        uint16_t *finalNormW = mkGpuBF(D, 0.0f, 1.0f);
        uint16_t *betaH = mkGpuBF(D, 0.0f, 0.5f), *betaX = mkGpuBF(D, 0.0f, 0.5f), *bridgeW = mkGpuBF(D, 0.0f, 1.0f);
        uint16_t *phaseProj = mkGpuBF(size_t(D) * 8, 0.05f);
        float *gateBase = mkGpuF32(D, 0.1f, 0.0f), *gatePhase = mkGpuF32(size_t(D) * 8, 0.1f, 0.0f);

        BaseView bv;
        bv.V = V; bv.D = D; bv.Hq = Hq; bv.Hkv = Hkv; bv.Dh = Dh; bv.FFN = FFN;
        bv.numL = numL; bv.coreStart = 2; bv.coreEnd = 4; bv.phaseDim = 8;
        bv.embedW = embedW; bv.finalNormW = finalNormW; bv.layers = &layers;
        bv.natBetaH = betaH; bv.natBetaX = betaX; bv.natBridgeW = bridgeW;
        bv.natPhaseProj = phaseProj; bv.natGateBase = gateBase; bv.natGatePhase = gatePhase;

        MuseOverlay ov;
        ov.init(K, D, Hq, Hkv, Dh, FFN, 2, 4, 8, 16, false, 777, m_gpu.stream);
        // Non-zero init for ALL Muse paths so every residual branch is well above BF16 activation ULP during gradcheck!
        for (auto &p : ov.params) {
            if (p.name.find("_B") != std::string::npos || p.name == "muses.merge.gate_w" || p.name == "muses.embed") {
                auto v = randF32(int(p.numel), 0.15f);
                gpuMemcpyH2D(p.masterF32, v.data(), v.size() * 4, nullptr);
                if (p.paramBF16) kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));
            } else if (p.name == "muses.link.W_in" || p.name == "muses.link.W_out") {
                auto v = randF32(int(p.numel), 0.25f);
                gpuMemcpyH2D(p.masterF32, v.data(), v.size() * 4, nullptr);
                kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));
            } else if (p.name == "muses.link.J_sym" || p.name == "muses.link.J_asym" || p.name == "muses.link.gate_u") {
                auto v = randF32(int(p.numel), 0.35f);
                gpuMemcpyH2D(p.masterF32, v.data(), v.size() * 4, nullptr);
            }
        }
        gpuSync(m_gpu.stream);

        MuseTrainWS ws;
        ws.alloc(bv, K, S, 2, 8, 16);
        std::vector<int32_t> xIds(K * S), yIds(S);
        for (int i = 0; i < K * S; ++i) xIds[i] = int32_t(rng() % V);
        for (int i = 0; i < S; ++i) yIds[i] = int32_t(rng() % V);

        // Single end-to-end 4-Muse Toroid Choir check [2+2×2+2, D=256, K=4, auxRouter=0.25]
        for (auto &p : ov.params) gpuMemsetZero(p.gradF32, p.numel * 4, m_gpu.stream);
        double loss0 = museChoirFwdBwd(m_gpu, bv, ov, ws, xIds, yIds, -1, 2, 2, 1, 0.25f, true);
        fprintf(stdout, "  --- End-to-End 4-Muse Toroid Choir [2+2×2+2, D=256, K=4, auxRouter=0.25, loss=%.5f] ---\n", loss0);

        std::vector<std::string> targets = {
            "muses.embed",
            "muses.delta.2.o_A",
            "muses.delta.2.o_B",
            "muses.delta.3.down_A",
            "muses.delta.3.down_B",
            "muses.link.norm_w",
            "muses.link.W_in",
            "muses.link.W_out",
            "muses.link.J_sym",
            "muses.link.J_asym",
            "muses.link.gate_u",
            "muses.merge.gate_w"
        };
        for (const auto &nm : targets) {
            int pi = -1;
            for (int j = 0; j < int(ov.params.size()); ++j) if (ov.params[j].name == nm) { pi = j; break; }
            if (pi < 0) continue;
            auto &p = ov.params[pi];
            std::vector<float> orig(p.numel), grad(p.numel);
            gpuMemcpyD2H(orig.data(), p.masterF32, p.numel * 4, m_gpu.stream);
            gpuMemcpyD2H(grad.data(), p.gradF32, p.numel * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);

            // For BF16 weights, perturb top-16 coordinates so each moves by >=10 ULPs (cleanly above BF16 rounding);
            // for F32 parameters, perturb all coordinates with small eps so curvature is negligible.
            std::vector<size_t> idx(p.numel);
            std::iota(idx.begin(), idx.end(), 0);
            size_t kTop = p.paramBF16 ? std::min<size_t>(p.numel, 16) : p.numel;
            if (kTop < p.numel) {
                std::partial_sort(idx.begin(), idx.begin() + kTop, idx.end(),
                                  [&](size_t a, size_t b) { return std::fabs(grad[a]) > std::fabs(grad[b]); });
            }
            double subN2 = 0.0;
            for (size_t t = 0; t < kTop; ++t) subN2 += double(grad[idx[t]]) * grad[idx[t]];
            double subNorm = std::sqrt(subN2);
            std::vector<float> dir(p.numel, 0.0f);
            if (subNorm > 1e-12) {
                for (size_t t = 0; t < kTop; ++t) dir[idx[t]] = float(double(grad[idx[t]]) / subNorm);
            }
            float eps = (subNorm > 1e-5) ? std::clamp(float(0.080 / subNorm), 0.040f, 0.35f) : 0.15f;
            std::vector<float> baseW(p.numel);
            for (size_t j = 0; j < p.numel; ++j)
                baseW[j] = p.paramBF16 ? bf16ToFloat(floatToBf16(orig[j])) : orig[j];

            std::vector<float> rP(p.numel), rM(p.numel);
            auto ev = [&](float sgn, std::vector<float> &realized) {
                std::vector<float> pert(p.numel);
                for (size_t j = 0; j < p.numel; ++j) pert[j] = baseW[j] + sgn * eps * dir[j];
                gpuMemcpyH2D(p.masterF32, pert.data(), p.numel * 4, nullptr);
                if (p.paramBF16) {
                    kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));
                    for (size_t j = 0; j < p.numel; ++j) realized[j] = bf16ToFloat(floatToBf16(pert[j]));
                } else {
                    realized = pert;
                }
                return museChoirFwdBwd(m_gpu, bv, ov, ws, xIds, yIds, -1, 2, 2, 1, 0.25f, false);
            };
            double lP = ev(+1.0f, rP), lM = ev(-1.0f, rM);
            gpuMemcpyH2D(p.masterF32, orig.data(), p.numel * 4, nullptr);
            if (p.paramBF16) kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));

            double ad = 0.0;
            for (size_t j = 0; j < p.numel; ++j) ad += double(grad[j]) * double(rP[j] - rM[j]);
            report(nm.c_str(), ad / (2.0 * eps), (lP - lM) / (2.0 * eps), 0.05);
        }

        ws.freeAll();
        ov.freeAll();
        for (auto &L : layers) {
            gpuFree(L.attnNorm); gpuFree(L.ffnNorm); gpuFree(L.qNorm); gpuFree(L.kNorm);
            gpuFree(L.qProj); gpuFree(L.kProj); gpuFree(L.vProj); gpuFree(L.oProj);
            gpuFree(L.gateProj); gpuFree(L.upProj); gpuFree(L.downProj);
        }
        gpuFree(embedW); gpuFree(finalNormW); gpuFree(betaH); gpuFree(betaX);
        gpuFree(bridgeW); gpuFree(phaseProj); gpuFree(gateBase); gpuFree(gatePhase);
    }

    fprintf(stdout, "=== PHASE-2 MUSE GRADIENT VERIFICATION: %s ===\n\n", allPass ? "ALL PASSED" : "FAILURES DETECTED");
    fflush(stdout);
    return allPass;
}

} // namespace braid
