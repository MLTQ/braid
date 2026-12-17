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
#include <thread>
#include <unordered_map>
#include <vector>

namespace braid {

namespace {

// ── Binary Token Shard (.btok) Format ─────────────────────────────────────────
static constexpr uint32_t kBtokMagic = 0x4B4F5442u; // "BTOK"

struct BtokHeader {
    uint32_t magic = kBtokMagic;
    uint32_t version = 1;
    uint32_t vocabSize = 49152;
    uint32_t dtype = 2; // uint16_t
    uint64_t numTokens = 0;
    uint8_t reserved[40] = {};
};
static_assert(sizeof(BtokHeader) == 64, "BtokHeader must be 64 bytes");

struct MappedShard {
    std::string path;
    std::string tag;
    int fd = -1;
    void *map = nullptr;
    size_t fileSize = 0;
    const uint16_t *tokens = nullptr;
    uint64_t numTokens = 0;
    bool isVal = false;
    int tier = -1; // 0..4 for tier0_..tier4_ curriculum shards
};

static bool openSingleBtok(const std::string &fullPath, const std::string &tag, MappedShard &ms) {
    int fd = ::open(fullPath.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 64) { ::close(fd); return false; }
    void *mp = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED) { ::close(fd); return false; }
    const auto *hdr = static_cast<const BtokHeader *>(mp);
    if (hdr->magic != kBtokMagic || hdr->dtype != 2 || hdr->numTokens < 1024) {
        ::munmap(mp, size_t(st.st_size));
        ::close(fd);
        return false;
    }
    uint64_t maxAvail = (uint64_t(st.st_size) - 64) / sizeof(uint16_t);
    ms.path = fullPath;
    ms.tag = tag;
    ms.fd = fd;
    ms.map = mp;
    ms.fileSize = size_t(st.st_size);
    ms.tokens = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(mp) + 64);
    ms.numTokens = std::min(hdr->numTokens, maxAvail);
    return true;
}

static void closeSingleBtok(MappedShard &ms) {
    if (ms.map) ::munmap(ms.map, ms.fileSize);
    if (ms.fd >= 0) ::close(ms.fd);
    ms.map = nullptr;
    ms.fd = -1;
}

// Generic JSON-driven Curriculum Schedule (supports arbitrary named tracks like 7 Liberal Arts,
// piecewise-linear knot interpolation, canonical master-textbook upsampling, & per-knot max_passes).
struct CurriculumSchedule {
    std::string name;
    std::vector<std::string> tracks;
    double canonUpsample = 1.0;
    struct Knot {
        double p = 0.0;
        int maxPasses = 0; // 0 = no override
        std::vector<double> w;
    };
    std::vector<Knot> knots;

    bool loadJson(const std::string &path, std::string *err = nullptr) {
        QFile f(QString::fromStdString(path));
        if (!f.open(QIODevice::ReadOnly)) {
            if (err) *err = "Cannot open curriculum file: " + path;
            return false;
        }
        QJsonParseError pe{};
        QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &pe);
        if (pe.error != QJsonParseError::NoError || !doc.isObject()) {
            if (err) *err = "Invalid curriculum JSON: " + pe.errorString().toStdString();
            return false;
        }
        QJsonObject root = doc.object();
        name = root.value("name").toString("custom-curriculum").toStdString();
        canonUpsample = std::max(0.1, root.value("canon_upsample").toDouble(1.0));
        tracks.clear();
        for (const QJsonValue &v : root.value("tracks").toArray()) {
            tracks.push_back(v.toString().toStdString());
        }
        knots.clear();
        for (const QJsonValue &kv : root.value("knots").toArray()) {
            QJsonObject ko = kv.toObject();
            Knot k;
            k.p = ko.value("p").toDouble(0.0);
            k.maxPasses = ko.value("max_passes").toInt(0);
            for (const QJsonValue &wv : ko.value("w").toArray()) k.w.push_back(wv.toDouble(0.0));
            if (k.w.size() == tracks.size()) knots.push_back(std::move(k));
        }
        std::sort(knots.begin(), knots.end(), [](const Knot &a, const Knot &b) { return a.p < b.p; });
        if (tracks.empty() || knots.empty()) {
            if (err) *err = "Curriculum JSON requires non-empty 'tracks' and 'knots'";
            return false;
        }
        return true;
    }

    void evalAt(double prog, std::vector<double> &outW, int &outMaxPasses) const {
        const size_t T = tracks.size();
        outW.assign(T, 0.0);
        outMaxPasses = 0;
        if (knots.empty()) return;
        double p = std::clamp(prog, 0.0, 1.0);
        if (knots.size() == 1 || p <= knots.front().p) {
            outW = knots.front().w;
            outMaxPasses = knots.front().maxPasses;
            return;
        }
        if (p >= knots.back().p) {
            outW = knots.back().w;
            outMaxPasses = knots.back().maxPasses;
            return;
        }
        size_t seg = 0;
        while (seg + 1 < knots.size() && p > knots[seg + 1].p) ++seg;
        double span = std::max(1e-9, knots[seg + 1].p - knots[seg].p);
        double u = std::clamp((p - knots[seg].p) / span, 0.0, 1.0);
        for (size_t t = 0; t < T; ++t) {
            outW[t] = (1.0 - u) * knots[seg].w[t] + u * knots[seg + 1].w[t];
        }
        outMaxPasses = knots[seg].maxPasses;
    }
};

// Smooth piecewise-linear 5-tier Platonic Coarse-to-Fine Educational Curriculum with Replay Floor:
// T0 (Foundation/Elementary) -> T1 (General) -> T2 (Academic) -> T3 (Technical STEM) -> T4 (Deep Reasoning)
static void computeCurriculumWeights(double prog, double outW[5]) {
    static const double kKnots[5] = {0.00, 0.25, 0.55, 0.80, 1.00};
    static const double kW[5][5] = {
        {0.62, 0.28, 0.08, 0.02, 0.00}, // Stage 1 (0%): Coarse sculpting — simple everyday world & narrative
        {0.35, 0.38, 0.20, 0.06, 0.01}, // Stage 2 (25%): General language & accessible world knowledge
        {0.14, 0.26, 0.32, 0.20, 0.08}, // Stage 3 (55%): Broad academic & encyclopedic structure
        {0.08, 0.16, 0.24, 0.30, 0.22}, // Stage 4 (80%): Quantitative STEM & formal technical detail
        {0.06, 0.12, 0.18, 0.29, 0.35}, // Stage 5 (100%): Deep reasoning & fine sculpting (+ 36% general replay floor!)
    };
    double p = std::clamp(prog, 0.0, 1.0);
    int seg = 0;
    while (seg < 3 && p > kKnots[seg + 1]) ++seg;
    double span = std::max(1e-9, kKnots[seg + 1] - kKnots[seg]);
    double u = std::clamp((p - kKnots[seg]) / span, 0.0, 1.0);
    for (int t = 0; t < 5; ++t) {
        outW[t] = (1.0 - u) * kW[seg][t] + u * kW[seg + 1][t];
    }
}

class BtokDataset {
public:
    ~BtokDataset() { close(); }

    bool openDir(const std::string &dir, std::string *err = nullptr) {
        close();
        QDir qd(QString::fromStdString(dir));
        if (!qd.exists()) {
            if (err) *err = "Data directory not found: " + dir;
            return false;
        }
        QStringList files = qd.entryList({"*.btok"}, QDir::Files, QDir::Name);
        if (files.isEmpty()) {
            if (err) *err = "No .btok shards found in: " + dir;
            return false;
        }
        for (const QString &fn : files) {
            std::string full = (qd.filePath(fn)).toStdString();
            MappedShard ms;
            if (!openSingleBtok(full, fn.toStdString(), ms)) continue;
            ms.isVal = fn.startsWith("val");
            if (!ms.isVal && fn.startsWith("tier") && fn.size() >= 5 && fn[4] >= QChar('0') && fn[4] <= QChar('4')) {
                ms.tier = fn[4].unicode() - '0';
            }
            if (ms.isVal) {
                m_val.push_back(ms);
                m_valTokens += ms.numTokens;
            } else {
                m_train.push_back(ms);
                m_trainTokens += ms.numTokens;
            }
        }
        if (m_train.empty()) {
            if (err) *err = "No valid training .btok shards found in: " + dir;
            return false;
        }
        // Build cumulative token weights for uniform sampling + per-tier tables for curriculum sampling
        m_trainCum.clear();
        uint64_t acc = 0;
        for (int t = 0; t < 5; ++t) {
            m_tierShards[t].clear();
            m_tierCum[t].clear();
            m_tierTokens[t] = 0;
        }
        for (size_t i = 0; i < m_train.size(); ++i) {
            const auto &s = m_train[i];
            acc += s.numTokens;
            m_trainCum.push_back(acc);
            if (s.tier >= 0 && s.tier < 5) {
                m_tierShards[s.tier].push_back(i);
                m_tierTokens[s.tier] += s.numTokens;
                m_tierCum[s.tier].push_back(m_tierTokens[s.tier]);
            }
        }
        m_numPopulatedTiers = 0;
        for (int t = 0; t < 5; ++t) {
            if (m_tierTokens[t] > 0) m_numPopulatedTiers++;
        }
        return true;
    }

    void close() {
        auto rel = [](std::vector<MappedShard> &v) {
            for (auto &s : v) closeSingleBtok(s);
            v.clear();
        };
        rel(m_train);
        rel(m_val);
        m_trainCum.clear();
        for (int t = 0; t < 5; ++t) {
            m_tierShards[t].clear();
            m_tierCum[t].clear();
            m_tierTokens[t] = 0;
        }
        m_numPopulatedTiers = 0;
        m_schedShards.clear();
        m_schedCum.clear();
        m_schedEffTokens.clear();
        m_schedRawTokens.clear();
        m_schedCanonTokens.clear();
        m_trainTokens = 0;
        m_valTokens = 0;
    }

    uint64_t trainTokens() const { return m_trainTokens; }
    uint64_t valTokens() const { return m_valTokens; }
    int numTrainShards() const { return int(m_train.size()); }
    int numValShards() const { return int(m_val.size()); }
    bool hasCurriculumTiers() const { return m_numPopulatedTiers >= 2; }
    uint64_t tierTokens(int t) const { return (t >= 0 && t < 5) ? m_tierTokens[t] : 0; }

    bool attachSchedule(const CurriculumSchedule &sched) {
        const size_t T = sched.tracks.size();
        m_schedShards.assign(T, {});
        m_schedCum.assign(T, {});
        m_schedEffTokens.assign(T, 0.0);
        m_schedRawTokens.assign(T, 0);
        m_schedCanonTokens.assign(T, 0);
        for (size_t i = 0; i < m_train.size(); ++i) {
            const auto &s = m_train[i];
            for (size_t t = 0; t < T; ++t) {
                const std::string &tr = sched.tracks[t];
                bool isCanon = (s.tag.rfind("canon_" + tr, 0) == 0);
                bool isMain  = (s.tag.rfind(tr, 0) == 0);
                if (isCanon || isMain) {
                    double eff = isCanon ? (double(s.numTokens) * sched.canonUpsample) : double(s.numTokens);
                    m_schedShards[t].push_back(i);
                    m_schedEffTokens[t] += eff;
                    m_schedCum[t].push_back(m_schedEffTokens[t]);
                    m_schedRawTokens[t] += s.numTokens;
                    if (isCanon) m_schedCanonTokens[t] += s.numTokens;
                    break;
                }
            }
        }
        int pop = 0;
        for (size_t t = 0; t < T; ++t) if (m_schedRawTokens[t] > 0) pop++;
        return pop >= 2;
    }

    uint64_t schedRawTokens(size_t t) const { return (t < m_schedRawTokens.size()) ? m_schedRawTokens[t] : 0; }
    uint64_t schedCanonTokens(size_t t) const { return (t < m_schedCanonTokens.size()) ? m_schedCanonTokens[t] : 0; }

    void sampleTrainBatchSchedule(int B, int S, const std::vector<double> &trackW, std::mt19937_64 &rng,
                                  std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) const {
        const size_t T = m_schedShards.size();
        if (T == 0 || trackW.size() != T) {
            sampleTrainBatch(B, S, rng, xOut, yOut);
            return;
        }
        double wSum = 0.0;
        std::vector<double> cumW(T, 0.0);
        for (size_t t = 0; t < T; ++t) {
            double wt = (m_schedEffTokens[t] > 0.0) ? std::max(0.0, trackW[t]) : 0.0;
            wSum += wt;
            cumW[t] = wSum;
        }
        if (wSum <= 1e-12) {
            sampleTrainBatch(B, S, rng, xOut, yOut);
            return;
        }
        xOut.resize(size_t(B) * S);
        yOut.resize(size_t(B) * S);
        for (int b = 0; b < B; ++b) {
            double u = (double(rng() & 0xFFFFFFFFULL) / 4294967296.0) * wSum;
            size_t tr = 0;
            while (tr + 1 < T && u >= cumW[tr]) ++tr;
            while (tr > 0 && m_schedEffTokens[tr] <= 0.0) --tr;
            double r = (double(rng() & 0xFFFFFFFFULL) / 4294967296.0) * m_schedEffTokens[tr];
            const auto &tCum = m_schedCum[tr];
            size_t ti = 0;
            while (ti + 1 < tCum.size() && r >= tCum[ti]) ++ti;
            const auto &sh = m_train[m_schedShards[tr][ti]];
            uint64_t maxStart = (sh.numTokens > uint64_t(S + 1)) ? (sh.numTokens - uint64_t(S + 1)) : 0;
            uint64_t pos = maxStart ? (rng() % maxStart) : 0;
            const uint16_t *ptr = sh.tokens + pos;
            int32_t *xb = xOut.data() + size_t(b) * S;
            int32_t *yb = yOut.data() + size_t(b) * S;
            for (int s = 0; s < S; ++s) {
                xb[s] = int32_t(ptr[s]);
                yb[s] = int32_t(ptr[s + 1]);
            }
        }
    }

    void sampleTrainBatch(int B, int S, std::mt19937_64 &rng,
                          std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) const {
        xOut.resize(size_t(B) * S);
        yOut.resize(size_t(B) * S);
        for (int b = 0; b < B; ++b) {
            uint64_t r = rng() % m_trainTokens;
            size_t si = 0;
            while (si + 1 < m_trainCum.size() && r >= m_trainCum[si]) ++si;
            const auto &sh = m_train[si];
            uint64_t maxStart = (sh.numTokens > uint64_t(S + 1)) ? (sh.numTokens - uint64_t(S + 1)) : 0;
            uint64_t pos = maxStart ? (rng() % maxStart) : 0;
            const uint16_t *ptr = sh.tokens + pos;
            int32_t *xb = xOut.data() + size_t(b) * S;
            int32_t *yb = yOut.data() + size_t(b) * S;
            for (int s = 0; s < S; ++s) {
                xb[s] = int32_t(ptr[s]);
                yb[s] = int32_t(ptr[s + 1]);
            }
        }
    }

    void sampleTrainBatchCurriculum(int B, int S, const double tierW[5], std::mt19937_64 &rng,
                                    std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) const {
        double wSum = 0.0;
        double cumW[5] = {};
        for (int t = 0; t < 5; ++t) {
            double wt = (m_tierTokens[t] > 0) ? std::max(0.0, tierW[t]) : 0.0;
            wSum += wt;
            cumW[t] = wSum;
        }
        if (wSum <= 1e-12) {
            sampleTrainBatch(B, S, rng, xOut, yOut);
            return;
        }
        xOut.resize(size_t(B) * S);
        yOut.resize(size_t(B) * S);
        for (int b = 0; b < B; ++b) {
            double u = (double(rng() & 0xFFFFFFFFULL) / 4294967296.0) * wSum;
            int tier = 0;
            while (tier < 4 && u >= cumW[tier]) ++tier;
            while (tier > 0 && m_tierTokens[tier] == 0) --tier;
            uint64_t r = rng() % m_tierTokens[tier];
            const auto &tCum = m_tierCum[tier];
            size_t ti = 0;
            while (ti + 1 < tCum.size() && r >= tCum[ti]) ++ti;
            const auto &sh = m_train[m_tierShards[tier][ti]];
            uint64_t maxStart = (sh.numTokens > uint64_t(S + 1)) ? (sh.numTokens - uint64_t(S + 1)) : 0;
            uint64_t pos = maxStart ? (rng() % maxStart) : 0;
            const uint16_t *ptr = sh.tokens + pos;
            int32_t *xb = xOut.data() + size_t(b) * S;
            int32_t *yb = yOut.data() + size_t(b) * S;
            for (int s = 0; s < S; ++s) {
                xb[s] = int32_t(ptr[s]);
                yb[s] = int32_t(ptr[s + 1]);
            }
        }
    }

    static bool getBatchFromShard(const MappedShard &sh, int batchIdx, int B, int S,
                                  std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) {
        uint64_t stride = uint64_t(B) * S;
        uint64_t base = uint64_t(batchIdx) * stride;
        if (base + stride + 1 > sh.numTokens) return false;
        xOut.resize(size_t(B) * S);
        yOut.resize(size_t(B) * S);
        for (int b = 0; b < B; ++b) {
            const uint16_t *ptr = sh.tokens + base + uint64_t(b) * S;
            int32_t *xb = xOut.data() + size_t(b) * S;
            int32_t *yb = yOut.data() + size_t(b) * S;
            for (int s = 0; s < S; ++s) {
                xb[s] = int32_t(ptr[s]);
                yb[s] = int32_t(ptr[s + 1]);
            }
        }
        return true;
    }

    bool getValBatch(int batchIdx, int B, int S,
                     std::vector<int32_t> &xOut, std::vector<int32_t> &yOut) const {
        const auto &srcList = m_val.empty() ? m_train : m_val;
        return getBatchFromShard(srcList[0], batchIdx, B, S, xOut, yOut);
    }

private:
    std::vector<MappedShard> m_train;
    std::vector<MappedShard> m_val;
    std::vector<uint64_t> m_trainCum;
    std::vector<size_t> m_tierShards[5];
    std::vector<uint64_t> m_tierCum[5];
    uint64_t m_tierTokens[5] = {};
    int m_numPopulatedTiers = 0;
    std::vector<std::vector<size_t>> m_schedShards;
    std::vector<std::vector<double>> m_schedCum;
    std::vector<double> m_schedEffTokens;
    std::vector<uint64_t> m_schedRawTokens;
    std::vector<uint64_t> m_schedCanonTokens;
    uint64_t m_trainTokens = 0;
    uint64_t m_valTokens = 0;
};

static bool writeBtokFile(const std::string &path, const std::vector<uint16_t> &toks, int vocabSize) {
    std::string tmp = path + ".tmp";
    FILE *fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return false;
    BtokHeader hdr{};
    hdr.vocabSize = uint32_t(vocabSize);
    hdr.numTokens = uint64_t(toks.size());
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && !toks.empty()) {
        ok = (std::fwrite(toks.data(), sizeof(uint16_t), toks.size(), fp) == toks.size());
    }
    std::fclose(fp);
    if (!ok) { std::remove(tmp.c_str()); return false; }
    std::rename(tmp.c_str(), path.c_str());
    return true;
}

// ── Native Parameter Block (FP32 Master + BF16 Mirror + FP32 Grad/AdamW/Muon) ─
struct PParam {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype = "BF16"; // "BF16" | "F32"
    size_t numel = 0;
    float *masterF32 = nullptr;
    uint16_t *paramBF16 = nullptr;
    float *gradF32 = nullptr;
    float *mState = nullptr;
    float *vState = nullptr; // nullptr for Muon 2D params (saves 500+ MB VRAM & disk!)
    bool weightDecay = false;
    bool isGate = false;
    bool useMuon = false;
};

static void allocPParam(PParam &p, const std::string &name, const std::vector<int64_t> &shape,
                        const std::vector<float> &initF32, const std::string &dtype,
                        bool wd, bool isGate, bool useMuon, void *stream) {
    p.name = name;
    p.shape = shape;
    p.dtype = dtype;
    p.numel = initF32.size();
    p.weightDecay = wd;
    p.isGate = isGate;
    p.useMuon = useMuon;
    p.masterF32 = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    p.gradF32   = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    p.mState    = static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    p.vState    = useMuon ? nullptr : static_cast<float *>(gpuAlloc(p.numel * sizeof(float)));
    gpuMemcpyH2D(p.masterF32, initF32.data(), p.numel * sizeof(float), nullptr);
    if (dtype == "BF16") {
        p.paramBF16 = static_cast<uint16_t *>(gpuAlloc(p.numel * sizeof(uint16_t)));
        kF32ToBF16(stream, p.masterF32, p.paramBF16, int(p.numel));
    }
    gpuMemsetZero(p.gradF32, p.numel * sizeof(float), stream);
    gpuMemsetZero(p.mState,  p.numel * sizeof(float), stream);
    if (p.vState) gpuMemsetZero(p.vState, p.numel * sizeof(float), stream);
}

static void freePParam(PParam &p) {
    gpuFree(p.masterF32); p.masterF32 = nullptr;
    gpuFree(p.paramBF16); p.paramBF16 = nullptr;
    gpuFree(p.gradF32);   p.gradF32 = nullptr;
    gpuFree(p.mState);    p.mState = nullptr;
    gpuFree(p.vState);    p.vState = nullptr;
}

struct NatLayerRefs {
    int attnNorm = -1, ffnNorm = -1;
    int qProj = -1, kProj = -1, vProj = -1, oProj = -1;
    int qNorm = -1, kNorm = -1;
    int gateProj = -1, upProj = -1, downProj = -1;
};

struct NatModel {
    int V = 49152, D = 1024, Hq = 8, Hkv = 4, Dh = 128, FFN = 3072;
    int preL = 2, coreL = 6, codaL = 2, numL = 10, phaseDim = 16;
    float ropeTheta = 500000.0f, normEps = 1e-5f;

    std::vector<PParam> params;
    int embedIdx = -1, finalNormIdx = -1;
    int betaHIdx = -1, betaXIdx = -1, bridgeWIdx = -1, phaseProjIdx = -1;
    int gateBaseIdx = -1, gatePhaseIdx = -1;
    std::vector<NatLayerRefs> layers;

    // Host mirrors of tiny phase/gate tensors synced each step
    std::vector<float> hGateBase, hGatePhase, hPhaseProj;

    void initRandom(int vocabSize, int hiddenSize, int heads, int kvHeads, int headDim, int ffnSize,
                    int preludeLayers, int coreLayers, int codaLayers, int pDim,
                    uint64_t seed, void *stream, bool enableMuon = false) {
        V = vocabSize; D = hiddenSize; Hq = heads; Hkv = kvHeads; Dh = headDim; FFN = ffnSize;
        preL = preludeLayers; coreL = coreLayers; codaL = codaLayers;
        numL = preL + coreL + codaL; phaseDim = pDim;

        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto mkNorm = [&](size_t n, float stdv) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = nd(rng) * stdv;
            return v;
        };
        auto addP = [&](const std::string &nm, const std::vector<int64_t> &sh,
                        const std::vector<float> &vals, const std::string &dt,
                        bool wd, bool gate = false, bool muon = false) {
            int idx = int(params.size());
            PParam pp;
            allocPParam(pp, nm, sh, vals, dt, wd, gate, muon && enableMuon, stream);
            params.push_back(pp);
            return idx;
        };

        int inner = Hq * Dh;
        int kvInner = Hkv * Dh;
        float baseStd = 0.02f;
        // Residual scaling over effective depth (~preL + 4*coreL + codaL)
        float effL = float(preL + 4 * coreL + codaL);
        float resStd = baseStd / std::sqrt(2.0f * std::max(1.0f, effL));

        embedIdx = addP("embed_tokens.weight", {V, D}, mkNorm(size_t(V) * D, baseStd), "BF16", false, false, false);
        finalNormIdx = addP("norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16", false, false, false);

        layers.resize(numL);
        for (int i = 0; i < numL; ++i) {
            std::string pre = "layers." + std::to_string(i) + ".";
            auto &lr = layers[i];
            lr.attnNorm = addP(pre + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f), "BF16", false);
            lr.ffnNorm  = addP(pre + "ffn_norm.weight",  {D}, std::vector<float>(D, 1.0f), "BF16", false);
            lr.qNorm    = addP(pre + "attn.q_norm.weight", {Dh}, std::vector<float>(Dh, 1.0f), "BF16", false);
            lr.kNorm    = addP(pre + "attn.k_norm.weight", {Dh}, std::vector<float>(Dh, 1.0f), "BF16", false);
            lr.qProj    = addP(pre + "attn.q_proj.weight", {inner, D},   mkNorm(size_t(inner) * D, baseStd), "BF16", true, false, true);
            lr.kProj    = addP(pre + "attn.k_proj.weight", {kvInner, D}, mkNorm(size_t(kvInner) * D, baseStd), "BF16", true, false, true);
            lr.vProj    = addP(pre + "attn.v_proj.weight", {kvInner, D}, mkNorm(size_t(kvInner) * D, baseStd), "BF16", true, false, true);
            lr.oProj    = addP(pre + "attn.o_proj.weight", {D, inner},   mkNorm(size_t(D) * inner, resStd), "BF16", true, false, true);
            lr.gateProj = addP(pre + "ffn.gate_proj.weight", {FFN, D}, mkNorm(size_t(FFN) * D, baseStd), "BF16", true, false, true);
            lr.upProj   = addP(pre + "ffn.up_proj.weight",   {FFN, D}, mkNorm(size_t(FFN) * D, baseStd), "BF16", true, false, true);
            lr.downProj = addP(pre + "ffn.down_proj.weight", {D, FFN}, mkNorm(size_t(D) * FFN, resStd), "BF16", true, false, true);
        }

        // Anchored Toroid v2 Bridge & Per-Channel Contractive Gates
        betaHIdx     = addP("torus.nat.beta_h",     {D},            std::vector<float>(D, 0.5f), "BF16", false);
        betaXIdx     = addP("torus.nat.beta_x",     {D},            std::vector<float>(D, 0.5f), "BF16", false);
        bridgeWIdx   = addP("torus.nat.bridge_w",   {D},            std::vector<float>(D, 1.0f), "BF16", false);
        phaseProjIdx = addP("torus.nat.phase_proj", {D, phaseDim},  std::vector<float>(size_t(D) * phaseDim, 0.0f), "BF16", true);
        gateBaseIdx  = addP("torus.nat.gate_base",  {D},            std::vector<float>(D, 0.0f), "F32",  false, true);
        gatePhaseIdx = addP("torus.nat.gate_phase", {D, phaseDim},  std::vector<float>(size_t(D) * phaseDim, 0.0f), "F32",  false, true);

        hGateBase.resize(D);
        hGatePhase.resize(size_t(D) * phaseDim);
        hPhaseProj.resize(size_t(D) * phaseDim);
        gpuSync(stream);
        syncPhaseHost(stream);
    }

    void syncPhaseHost(void *stream) {
        gpuMemcpyD2H(hGateBase.data(),  params[gateBaseIdx].masterF32,  hGateBase.size() * sizeof(float), stream);
        gpuMemcpyD2H(hGatePhase.data(), params[gatePhaseIdx].masterF32, hGatePhase.size() * sizeof(float), stream);
        gpuMemcpyD2H(hPhaseProj.data(), params[phaseProjIdx].masterF32, hPhaseProj.size() * sizeof(float), stream);
        gpuSync(stream);
    }

    int64_t totalParams() const {
        int64_t tot = 0;
        for (const auto &p : params) tot += int64_t(p.numel);
        return tot;
    }

    void freeAll() {
        for (auto &p : params) freePParam(p);
        params.clear();
        layers.clear();
    }
};

// ── Reusable Per-Layer Activation Slot (eliminates recompute when cached!) ───
struct LayerActs {
    uint16_t *wAttnNorm = nullptr;  // [N, D]
    uint16_t *wQPre = nullptr;      // [N, inner]
    uint16_t *wKPre = nullptr;      // [N, kvInner]
    uint16_t *wQ = nullptr;         // [N, inner]
    uint16_t *wK = nullptr;         // [N, kvInner]
    uint16_t *wV = nullptr;         // [N, kvInner]
    uint16_t *wAttnOut = nullptr;   // [N, inner]
    uint16_t *wAfterAttn = nullptr; // [N, D]
    uint16_t *wFfnNorm = nullptr;   // [N, D]
    uint16_t *wGatePre = nullptr;   // [N, FFN]
    uint16_t *wUpPre = nullptr;     // [N, FFN]
    uint16_t *wSilu = nullptr;      // [N, FFN]
    float    *wLse = nullptr;       // [N * Hq]

    static size_t bytesPerSlot(int N, int D, int Hq, int Hkv, int Dh, int FFN) {
        size_t inner = size_t(Hq) * Dh;
        size_t kvInner = size_t(Hkv) * Dh;
        size_t bf = (3 * size_t(D) + 3 * inner + 3 * kvInner + 3 * size_t(FFN)) * size_t(N) * sizeof(uint16_t);
        size_t f32 = size_t(N) * Hq * sizeof(float);
        return bf + f32;
    }

    void alloc(int N, int D, int Hq, int Hkv, int Dh, int FFN) {
        size_t inner = size_t(Hq) * Dh;
        size_t kvInner = size_t(Hkv) * Dh;
        size_t ndBytes = size_t(N) * D * sizeof(uint16_t);
        wAttnNorm  = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        wQPre      = static_cast<uint16_t *>(gpuAlloc(size_t(N) * inner * sizeof(uint16_t)));
        wKPre      = static_cast<uint16_t *>(gpuAlloc(size_t(N) * kvInner * sizeof(uint16_t)));
        wQ         = static_cast<uint16_t *>(gpuAlloc(size_t(N) * inner * sizeof(uint16_t)));
        wK         = static_cast<uint16_t *>(gpuAlloc(size_t(N) * kvInner * sizeof(uint16_t)));
        wV         = static_cast<uint16_t *>(gpuAlloc(size_t(N) * kvInner * sizeof(uint16_t)));
        wAttnOut   = static_cast<uint16_t *>(gpuAlloc(size_t(N) * inner * sizeof(uint16_t)));
        wAfterAttn = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        wFfnNorm   = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        wGatePre   = static_cast<uint16_t *>(gpuAlloc(size_t(N) * FFN * sizeof(uint16_t)));
        wUpPre     = static_cast<uint16_t *>(gpuAlloc(size_t(N) * FFN * sizeof(uint16_t)));
        wSilu      = static_cast<uint16_t *>(gpuAlloc(size_t(N) * FFN * sizeof(uint16_t)));
        wLse       = static_cast<float *>(gpuAlloc(size_t(N) * Hq * sizeof(float)));
    }

    void freeAll() {
        gpuFree(wAttnNorm); gpuFree(wQPre); gpuFree(wKPre); gpuFree(wQ); gpuFree(wK); gpuFree(wV);
        gpuFree(wAttnOut); gpuFree(wAfterAttn); gpuFree(wFfnNorm);
        gpuFree(wGatePre); gpuFree(wUpPre); gpuFree(wSilu); gpuFree(wLse);
        wAttnNorm = wQPre = wKPre = wQ = wK = wV = wAttnOut = wAfterAttn = wFfnNorm = wGatePre = wUpPre = wSilu = nullptr;
        wLse = nullptr;
    }
};

// ── Pretrain Workspace (Auto-Cached Zero-Recompute or O(1)-VRAM Fallback) ────
struct PretrainWS {
    int B = 0, S = 0, N = 0, D = 0, Hq = 0, Hkv = 0, Dh = 0, FFN = 0, V = 0;
    int preL = 0, coreL = 0, codaL = 0, maxBptt = 0, chunkToks = 2048;
    bool useActCache = false;

    int32_t *dIds = nullptr;       // [N]
    int32_t *dTargets = nullptr;   // [N]

    // Saved boundary snapshots (BF16 [N, D])
    std::vector<uint16_t *> preIn;   // [preL] entry to prelude layer i
    uint16_t *x0 = nullptr;          // [N, D] immutable prelude output
    std::vector<uint16_t *> pass0In; // [coreL] entry to pass-0 core layer j
    uint16_t *h0 = nullptr;          // [N, D] output of pass 0 (used for aux pass-0 loss + lap 1)

    // Saved for the final maxBptt recurrent laps: slot s in [0 .. maxBptt-1]
    std::vector<uint16_t *> lapHPrev;     // [maxBptt] h^(p-1)
    std::vector<uint16_t *> lapCoreOut;   // [maxBptt] Core(tilde_h^(p))
    std::vector<std::vector<uint16_t *>> lapLayerIn; // [maxBptt][coreL] entry to core layer j
    std::vector<uint16_t *> codaIn;       // [codaL] entry to coda layer j
    uint16_t *hFinal = nullptr;           // [N, D] input to final RMSNorm
    uint16_t *hFinalNorm = nullptr;       // [N, D] output of final RMSNorm
    uint16_t *hCur = nullptr;             // [N, D] rolling forward state
    uint16_t *hPrevRoll = nullptr;        // [N, D] rolling hPrev for no-grad laps

    // Single reusable scratch slot (always allocated, used for no-grad laps / eval / recompute fallback)
    LayerActs scratchActs;
    // Cached per-active-layer forward intermediates (allocated when useActCache == true -> 0% recompute!)
    std::vector<LayerActs> preActs;               // [preL]
    std::vector<LayerActs> pass0Acts;             // [coreL]
    std::vector<std::vector<LayerActs>> lapActs;  // [maxBptt][coreL]
    std::vector<LayerActs> codaActs;              // [codaL]
    float    *wDRow = nullptr;      // [N * Hq]

    // Backward buffers
    float    *dHF32 = nullptr;      // [N, D] running gradient wrt active residual stream
    float    *dNextHF32 = nullptr;  // [N, D] lap-to-lap handoff
    float    *dX0F32 = nullptr;     // [N, D] accumulated gradient into immutable anchor x_0
    float    *dAlphaDF32 = nullptr; // [D]
    float    *dPhaseVecF32 = nullptr; // [D]
    float    *alphaDF32 = nullptr;  // [D]
    float    *sigDF32 = nullptr;    // [D]
    float    *phaseVecF32 = nullptr;// [D]
    uint16_t *dTmp1 = nullptr;      // [N, max(D, FFN, inner)]
    uint16_t *dTmp2 = nullptr;      // [N, max(D, FFN, inner)]
    uint16_t *dTmp3 = nullptr;      // [N, max(D, FFN, inner)]
    uint16_t *dTmp4 = nullptr;      // [N, D]
    uint16_t *dDQ = nullptr;        // [N, inner]
    uint16_t *dDK = nullptr;        // [N, kvInner]
    uint16_t *dDV = nullptr;        // [N, kvInner]

    // Chunked CE logits & scratch
    float    *cLogits = nullptr;    // [chunkToks, V] F32
    uint16_t *cDLogits = nullptr;   // [chunkToks, V] BF16
    float    *dLossSum = nullptr;   // [1]
    float    *dStepLossSum = nullptr; // [1]
    float    *dGradNormSq = nullptr;// [1]

    // Muon Newton-Schulz reusable scratch (tiny ~30 MB total for 176M model!)
    float    *muonU = nullptr;      // [maxMuonElems] F32
    uint16_t *muonX0 = nullptr;     // [maxMuonElems] BF16
    uint16_t *muonX1 = nullptr;     // [maxMuonElems] BF16
    uint16_t *muonA = nullptr;      // [maxMuonMinDim^2] BF16
    uint16_t *muonA2 = nullptr;     // [maxMuonMinDim^2] BF16
    uint16_t *muonB = nullptr;      // [maxMuonMinDim^2] BF16
    float    *dMuonNormSq = nullptr;// [1]

    // cuBLAS BF16 Tensor Core Batched GQA Attention shared scratch (~928 MB @ B=8, Hq=16, S=1024)
    bool      useTcAttn = false;
    uint16_t *tcQ = nullptr;        // [B*Hq, S, Dh] BF16
    uint16_t *tcK = nullptr;        // [B*Hq, S, Dh] BF16
    uint16_t *tcV = nullptr;        // [B*Hq, S, Dh] BF16
    uint16_t *tcO = nullptr;        // [B*Hq, S, Dh] BF16
    uint16_t *tcTmp = nullptr;      // [B*Hq, S, Dh] BF16
    float    *tcScoresF32 = nullptr;// [B*Hq, S, S] F32
    uint16_t *tcProbsBF16 = nullptr;// [B*Hq, S, S] BF16

    void alloc(GpuContext &gpu, const NatModel &m, int batchSize, int seqLen, int bpttK, bool wantActCache = true) {
        B = batchSize; S = seqLen; N = B * S;
        D = m.D; Hq = m.Hq; Hkv = m.Hkv; Dh = m.Dh; FFN = m.FFN; V = m.V;
        preL = m.preL; coreL = m.coreL; codaL = m.codaL;
        maxBptt = std::max(1, bpttK);
        chunkToks = std::min(N, 2048);

        size_t inner = size_t(Hq) * Dh;
        size_t kvInner = size_t(Hkv) * Dh;
        size_t maxW = std::max({size_t(D), size_t(FFN), inner});
        size_t ndBytes = size_t(N) * D * sizeof(uint16_t);
        size_t ndF32   = size_t(N) * D * sizeof(float);

        dIds     = static_cast<int32_t *>(gpuAlloc(size_t(N) * sizeof(int32_t)));
        dTargets = static_cast<int32_t *>(gpuAlloc(size_t(N) * sizeof(int32_t)));

        preIn.resize(preL);
        for (int i = 0; i < preL; ++i) preIn[i] = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        x0 = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        pass0In.resize(coreL);
        for (int j = 0; j < coreL; ++j) pass0In[j] = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        h0 = static_cast<uint16_t *>(gpuAlloc(ndBytes));

        lapHPrev.resize(maxBptt);
        lapCoreOut.resize(maxBptt);
        lapLayerIn.resize(maxBptt);
        for (int s = 0; s < maxBptt; ++s) {
            lapHPrev[s] = static_cast<uint16_t *>(gpuAlloc(ndBytes));
            lapCoreOut[s] = static_cast<uint16_t *>(gpuAlloc(ndBytes));
            lapLayerIn[s].resize(coreL);
            for (int j = 0; j < coreL; ++j) lapLayerIn[s][j] = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        }
        codaIn.resize(codaL);
        for (int j = 0; j < codaL; ++j) codaIn[j] = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        hFinal     = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        hFinalNorm = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        hCur       = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        hPrevRoll  = static_cast<uint16_t *>(gpuAlloc(ndBytes));

        scratchActs.alloc(N, D, Hq, Hkv, Dh, FFN);
        wDRow      = static_cast<float *>(gpuAlloc(size_t(N) * Hq * sizeof(float)));

        dHF32       = static_cast<float *>(gpuAlloc(ndF32));
        dNextHF32   = static_cast<float *>(gpuAlloc(ndF32));
        dX0F32      = static_cast<float *>(gpuAlloc(ndF32));
        dAlphaDF32  = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        dPhaseVecF32= static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        alphaDF32   = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        sigDF32     = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        phaseVecF32 = static_cast<float *>(gpuAlloc(size_t(D) * sizeof(float)));
        dTmp1       = static_cast<uint16_t *>(gpuAlloc(size_t(N) * maxW * sizeof(uint16_t)));
        dTmp2       = static_cast<uint16_t *>(gpuAlloc(size_t(N) * maxW * sizeof(uint16_t)));
        dTmp3       = static_cast<uint16_t *>(gpuAlloc(size_t(N) * maxW * sizeof(uint16_t)));
        dTmp4       = static_cast<uint16_t *>(gpuAlloc(ndBytes));
        dDQ         = static_cast<uint16_t *>(gpuAlloc(size_t(N) * inner * sizeof(uint16_t)));
        dDK         = static_cast<uint16_t *>(gpuAlloc(size_t(N) * kvInner * sizeof(uint16_t)));
        dDV         = static_cast<uint16_t *>(gpuAlloc(size_t(N) * kvInner * sizeof(uint16_t)));

        cLogits      = static_cast<float *>(gpuAlloc(size_t(chunkToks) * V * sizeof(float)));
        cDLogits     = static_cast<uint16_t *>(gpuAlloc(size_t(chunkToks) * V * sizeof(uint16_t)));
        dLossSum     = static_cast<float *>(gpuAlloc(sizeof(float)));
        dStepLossSum = static_cast<float *>(gpuAlloc(sizeof(float)));
        dGradNormSq  = static_cast<float *>(gpuAlloc(sizeof(float)));

        // Allocate Muon scratch if any param uses Muon
        size_t maxMuonElems = 0, maxMinDim = 0;
        for (const auto &p : m.params) {
            if (p.useMuon && p.shape.size() == 2) {
                maxMuonElems = std::max(maxMuonElems, p.numel);
                maxMinDim = std::max(maxMinDim, size_t(std::min(p.shape[0], p.shape[1])));
            }
        }
        if (maxMuonElems > 0) {
            muonU       = static_cast<float *>(gpuAlloc(maxMuonElems * sizeof(float)));
            muonX0      = static_cast<uint16_t *>(gpuAlloc(maxMuonElems * sizeof(uint16_t)));
            muonX1      = static_cast<uint16_t *>(gpuAlloc(maxMuonElems * sizeof(uint16_t)));
            muonA       = static_cast<uint16_t *>(gpuAlloc(maxMinDim * maxMinDim * sizeof(uint16_t)));
            muonA2      = static_cast<uint16_t *>(gpuAlloc(maxMinDim * maxMinDim * sizeof(uint16_t)));
            muonB       = static_cast<uint16_t *>(gpuAlloc(maxMinDim * maxMinDim * sizeof(uint16_t)));
            dMuonNormSq = static_cast<float *>(gpuAlloc(sizeof(float)));
        }

        // Auto-enable cuBLAS BF16 Tensor Core GQA Attention when S <= 2048 and VRAM has headroom!
        useTcAttn = false;
        if (S <= 2048 && Hkv > 0 && (Hq % Hkv) == 0 && Dh <= 256) {
            gpuQueryMem(gpu);
            size_t bh = size_t(B) * size_t(Hq);
            size_t bhsdBytes = bh * size_t(S) * size_t(Dh) * sizeof(uint16_t);
            size_t bhssF32   = bh * size_t(S) * size_t(S) * sizeof(float);
            size_t bhssBF16  = bh * size_t(S) * size_t(S) * sizeof(uint16_t);
            size_t tcNeed = 5 * bhsdBytes + bhssF32 + bhssBF16;
            size_t tcMargin = size_t(1024) * 1024ULL * 1024ULL;
            if (gpu.freeMemBytes > tcNeed + tcMargin) {
                useTcAttn   = true;
                tcQ         = static_cast<uint16_t *>(gpuAlloc(bhsdBytes));
                tcK         = static_cast<uint16_t *>(gpuAlloc(bhsdBytes));
                tcV         = static_cast<uint16_t *>(gpuAlloc(bhsdBytes));
                tcO         = static_cast<uint16_t *>(gpuAlloc(bhsdBytes));
                tcTmp       = static_cast<uint16_t *>(gpuAlloc(bhsdBytes));
                tcScoresF32 = static_cast<float *>(gpuAlloc(bhssF32));
                tcProbsBF16 = static_cast<uint16_t *>(gpuAlloc(bhssBF16));
            }
        }

        // Auto-enable zero-recompute activation cache if free VRAM has >= 1.5 GiB headroom!
        useActCache = false;
        if (wantActCache) {
            gpuQueryMem(gpu);
            size_t nSlots = size_t(preL) + size_t(coreL) + size_t(maxBptt) * size_t(coreL) + size_t(codaL);
            size_t needBytes = nSlots * LayerActs::bytesPerSlot(N, D, Hq, Hkv, Dh, FFN);
            size_t margin = size_t(1536) * 1024ULL * 1024ULL;
            if (gpu.freeMemBytes > needBytes + margin) {
                useActCache = true;
                preActs.resize(preL);
                for (int i = 0; i < preL; ++i) preActs[i].alloc(N, D, Hq, Hkv, Dh, FFN);
                pass0Acts.resize(coreL);
                for (int j = 0; j < coreL; ++j) pass0Acts[j].alloc(N, D, Hq, Hkv, Dh, FFN);
                lapActs.resize(maxBptt);
                for (int s = 0; s < maxBptt; ++s) {
                    lapActs[s].resize(coreL);
                    for (int j = 0; j < coreL; ++j) lapActs[s][j].alloc(N, D, Hq, Hkv, Dh, FFN);
                }
                codaActs.resize(codaL);
                for (int j = 0; j < codaL; ++j) codaActs[j].alloc(N, D, Hq, Hkv, Dh, FFN);
            }
        }
    }

    void freeAll() {
        gpuFree(dIds); gpuFree(dTargets);
        for (auto *p : preIn) gpuFree(p);
        gpuFree(x0);
        for (auto *p : pass0In) gpuFree(p);
        gpuFree(h0);
        for (auto *p : lapHPrev) gpuFree(p);
        for (auto *p : lapCoreOut) gpuFree(p);
        for (auto &v : lapLayerIn) for (auto *p : v) gpuFree(p);
        for (auto *p : codaIn) gpuFree(p);
        gpuFree(hFinal); gpuFree(hFinalNorm); gpuFree(hCur); gpuFree(hPrevRoll);
        scratchActs.freeAll();
        for (auto &a : preActs) a.freeAll();
        for (auto &a : pass0Acts) a.freeAll();
        for (auto &v : lapActs) for (auto &a : v) a.freeAll();
        for (auto &a : codaActs) a.freeAll();
        gpuFree(wDRow);
        gpuFree(dHF32); gpuFree(dNextHF32); gpuFree(dX0F32);
        gpuFree(dAlphaDF32); gpuFree(dPhaseVecF32); gpuFree(alphaDF32); gpuFree(sigDF32); gpuFree(phaseVecF32);
        gpuFree(dTmp1); gpuFree(dTmp2); gpuFree(dTmp3); gpuFree(dTmp4);
        gpuFree(dDQ); gpuFree(dDK); gpuFree(dDV);
        gpuFree(cLogits); gpuFree(cDLogits); gpuFree(dLossSum); gpuFree(dStepLossSum); gpuFree(dGradNormSq);
        gpuFree(muonU); gpuFree(muonX0); gpuFree(muonX1);
        gpuFree(muonA); gpuFree(muonA2); gpuFree(muonB); gpuFree(dMuonNormSq);
        gpuFree(tcQ); gpuFree(tcK); gpuFree(tcV); gpuFree(tcO); gpuFree(tcTmp);
        gpuFree(tcScoresF32); gpuFree(tcProbsBF16);
        tcQ = tcK = tcV = tcO = tcTmp = tcProbsBF16 = nullptr;
        tcScoresF32 = nullptr;
        useTcAttn = false;
    }
};

// ── Native CUDA Muon Step (Nesterov + 5-step BF16 Newton-Schulz, zero host sync) ─
static void muonStepParam(GpuContext &gpu, PretrainWS &ws, PParam &p,
                          float muonLr, float wdDecay, float clipScale, float mu = 0.95f) {
    int rows = int(p.shape[0]);
    int cols = int(p.shape[1]);
    bool tr = (rows > cols);
    int r = tr ? cols : rows;
    int c = tr ? rows : cols;

    gpuMemsetZero(ws.dMuonNormSq, sizeof(float), gpu.stream);
    kMuonMomentumNormF32(gpu.stream, p.gradF32, p.mState, ws.muonU, ws.dMuonNormSq,
                         rows * cols, mu, clipScale);
    kMuonNormalizeToBF16(gpu.stream, ws.muonU, ws.dMuonNormSq, ws.muonX0, rows, cols, tr);

    uint16_t *Xcur = ws.muonX0;
    uint16_t *Xnxt = ws.muonX1;
    const size_t xBytes = size_t(r) * c * sizeof(uint16_t);
    for (int it = 0; it < 5; ++it) {
        // A[r, r] = Xcur[r, c] @ Xcur[r, c]^T
        gpuGemmBF16(gpu, false, true, Xcur, Xcur, ws.muonA, r, r, c, 1.0f, 0.0f);
        // A2[r, r] = A @ A
        gpuGemmBF16(gpu, false, false, ws.muonA, ws.muonA, ws.muonA2, r, r, r, 1.0f, 0.0f);
        // B[r, r] = -4.7750 * A + 2.0315 * A2
        kMuonPolyB_BF16(gpu.stream, ws.muonA, ws.muonA2, ws.muonB, r * r, -4.7750f, 2.0315f);
        // Xnxt[r, c] = 3.4445 * Xcur + B @ Xcur
        gpuMemcpyD2D(Xnxt, Xcur, xBytes, gpu.stream);
        gpuGemmBF16(gpu, false, false, ws.muonB, Xcur, Xnxt, r, c, r, 1.0f, 3.4445f);
        std::swap(Xcur, Xnxt);
    }

    // Moonlight aspect-ratio-invariant RMS scaling: entrywise update RMS ~ 0.2 * muonLr
    float rmsScale = 0.2f * std::sqrt(float(std::max(rows, cols)));
    kMuonApplyUpdateF32(gpu.stream, p.masterF32, p.paramBF16, Xcur, rows, cols, tr,
                        muonLr * rmsScale, wdDecay);
}

// ── cuBLAS BF16 Tensor Core Batched GQA Attention Forward & Backward ─────────
static void tcAttnFwdBF16(GpuContext &gpu, PretrainWS &ws,
                          const uint16_t *q, const uint16_t *k, const uint16_t *v,
                          uint16_t *out, float *lseOut,
                          int B, int S, int Hq, int Hkv, int Dh) {
    const int BH = B * Hq;
    const long long sBhsd = (long long)S * Dh;
    const long long sBhss = (long long)S * S;
    const float scale = 1.0f / std::sqrt(float(Dh));

    kAttnPackQKV_BSHD_to_BHSD(gpu.stream, q, k, v, ws.tcQ, ws.tcK, ws.tcV, B, S, Hq, Hkv, Dh);
    gpuStridedBatchedGemmBF16ToF32(gpu, false, true,
                                   ws.tcQ, sBhsd, ws.tcK, sBhsd,
                                   ws.tcScoresF32, sBhss, S, S, Dh, BH, scale, 0.0f);
    kAttnCausalSoftmaxFwd(gpu.stream, ws.tcScoresF32, ws.tcProbsBF16, lseOut, B, S, Hq);
    gpuStridedBatchedGemmBF16(gpu, false, false,
                              ws.tcProbsBF16, sBhss, ws.tcV, sBhsd,
                              ws.tcO, sBhsd, S, Dh, S, BH, 1.0f, 0.0f);
    kAttnUnpackO_BHSD_to_BSHD(gpu.stream, ws.tcO, out, B, S, Hq, Dh);
}

static void tcAttnBwdBF16(GpuContext &gpu, PretrainWS &ws,
                          const uint16_t *q, const uint16_t *k, const uint16_t *v,
                          const uint16_t *out, const uint16_t *dOut, const float *lseIn,
                          uint16_t *dQ, uint16_t *dK, uint16_t *dV,
                          int B, int S, int Hq, int Hkv, int Dh) {
    const int BH = B * Hq;
    const long long sBhsd = (long long)S * Dh;
    const long long sBhss = (long long)S * S;
    const float scale = 1.0f / std::sqrt(float(Dh));

    kAttnPackQKV_BSHD_to_BHSD(gpu.stream, q, k, v, ws.tcQ, ws.tcK, ws.tcV, B, S, Hq, Hkv, Dh);
    kAttnBwdPrepDO(gpu.stream, out, dOut, ws.tcO, ws.wDRow, B, S, Hq, Dh);
    // Recompute S = scale * Q @ K^T -> P = exp(S - lse) (0 extra per-layer VRAM!)
    gpuStridedBatchedGemmBF16ToF32(gpu, false, true,
                                   ws.tcQ, sBhsd, ws.tcK, sBhsd,
                                   ws.tcScoresF32, sBhss, S, S, Dh, BH, scale, 0.0f);
    kAttnCausalExpFromLse(gpu.stream, ws.tcScoresF32, lseIn, ws.tcProbsBF16, B, S, Hq);
    // dVtExp = P^T @ dOt
    gpuStridedBatchedGemmBF16(gpu, true, false,
                              ws.tcProbsBF16, sBhss, ws.tcO, sBhsd,
                              ws.tcTmp, sBhsd, S, Dh, S, BH, 1.0f, 0.0f);
    // dP = dOt @ Vt^T (tcV dead after this; tcO dead after this)
    gpuStridedBatchedGemmBF16ToF32(gpu, false, true,
                                   ws.tcO, sBhsd, ws.tcV, sBhsd,
                                   ws.tcScoresF32, sBhss, S, S, Dh, BH, 1.0f, 0.0f);
    // dS = P * (dP - D) * scale (in-place into tcProbsBF16)
    kAttnCausalSoftmaxBwdInplace(gpu.stream, ws.tcProbsBF16, ws.tcScoresF32, ws.wDRow, scale, B, S, Hq);
    // dQt = dS @ Kt  (reuse tcO),  dKtExp = dS^T @ Qt (reuse tcV)
    gpuStridedBatchedGemmBF16(gpu, false, false,
                              ws.tcProbsBF16, sBhss, ws.tcK, sBhsd,
                              ws.tcO, sBhsd, S, Dh, S, BH, 1.0f, 0.0f);
    gpuStridedBatchedGemmBF16(gpu, true, false,
                              ws.tcProbsBF16, sBhss, ws.tcQ, sBhsd,
                              ws.tcV, sBhsd, S, Dh, S, BH, 1.0f, 0.0f);
    // Unpack dQ and group-reduce dK, dV (zero atomics!)
    kAttnUnpackO_BHSD_to_BSHD(gpu.stream, ws.tcO, dQ, B, S, Hq, Dh);
    kAttnUnpackDKV_BHSD_to_BSHD(gpu.stream, ws.tcV, ws.tcTmp, dK, dV, B, S, Hq, Hkv, Dh);
}

// ── Exact Single-Layer Forward & Backward for Native Pretraining ──────────────
static void natLayerForward(GpuContext &gpu, const NatModel &m, PretrainWS &ws,
                            int lyrIdx, uint16_t *hInOut, LayerActs &acts, bool saveForBwd) {
    const auto &lr = m.layers[lyrIdx];
    const int N = ws.N, D = m.D, Hq = m.Hq, Hkv = m.Hkv, Dh = m.Dh, FFN = m.FFN;
    const int inner = Hq * Dh, kvInner = Hkv * Dh;
    const float eps = m.normEps;

    kRmsNormBF16(gpu.stream, hInOut, m.params[lr.attnNorm].paramBF16, acts.wAttnNorm, N, D, eps);
    gpuLinearBF16(gpu, acts.wAttnNorm, m.params[lr.qProj].paramBF16, acts.wQ, N, inner, D);
    gpuLinearBF16(gpu, acts.wAttnNorm, m.params[lr.kProj].paramBF16, acts.wK, N, kvInner, D);
    gpuLinearBF16(gpu, acts.wAttnNorm, m.params[lr.vProj].paramBF16, acts.wV, N, kvInner, D);
    if (saveForBwd) {
        gpuMemcpyD2D(acts.wQPre, acts.wQ, size_t(N) * inner * sizeof(uint16_t), gpu.stream);
        gpuMemcpyD2D(acts.wKPre, acts.wK, size_t(N) * kvInner * sizeof(uint16_t), gpu.stream);
    }
    kQkNormRopeBF16(gpu.stream, acts.wQ, acts.wK, m.params[lr.qNorm].paramBF16, m.params[lr.kNorm].paramBF16,
                    nullptr, 0, ws.B, ws.S, Hq, Hkv, Dh, eps, m.ropeTheta);
    if (ws.useTcAttn) {
        tcAttnFwdBF16(gpu, ws, acts.wQ, acts.wK, acts.wV, acts.wAttnOut, saveForBwd ? acts.wLse : nullptr,
                      ws.B, ws.S, Hq, Hkv, Dh);
    } else {
        kFlashGqaFwdBF16(gpu.stream, acts.wQ, acts.wK, acts.wV, acts.wAttnOut, saveForBwd ? acts.wLse : nullptr,
                         ws.B, ws.S, Hq, Hkv, Dh);
    }
    gpuLinearBF16(gpu, acts.wAttnOut, m.params[lr.oProj].paramBF16, ws.dTmp4, N, D, inner);
    kAddInplaceBF16(gpu.stream, hInOut, ws.dTmp4, N * D);
    if (saveForBwd) {
        gpuMemcpyD2D(acts.wAfterAttn, hInOut, size_t(N) * D * sizeof(uint16_t), gpu.stream);
    }

    kRmsNormBF16(gpu.stream, hInOut, m.params[lr.ffnNorm].paramBF16, acts.wFfnNorm, N, D, eps);
    gpuLinearBF16(gpu, acts.wFfnNorm, m.params[lr.gateProj].paramBF16, acts.wGatePre, N, FFN, D);
    gpuLinearBF16(gpu, acts.wFfnNorm, m.params[lr.upProj].paramBF16,   acts.wUpPre,   N, FFN, D);
    kSiluMulBF16(gpu.stream, acts.wGatePre, acts.wUpPre, acts.wSilu, N * FFN);
    gpuLinearBF16(gpu, acts.wSilu, m.params[lr.downProj].paramBF16, ws.dTmp4, N, D, FFN);
    kAddInplaceBF16(gpu.stream, hInOut, ws.dTmp4, N * D);
}

static void natLayerBackward(GpuContext &gpu, NatModel &m, PretrainWS &ws,
                             int lyrIdx, const uint16_t *hEntry, const LayerActs *cachedActs, float *dHF32) {
    const auto &lr = m.layers[lyrIdx];
    const int N = ws.N, D = m.D, Hq = m.Hq, Hkv = m.Hkv, Dh = m.Dh, FFN = m.FFN;
    const int inner = Hq * Dh, kvInner = Hkv * Dh;
    const float eps = m.normEps;

    const LayerActs *actsPtr = cachedActs;
    if (!actsPtr) {
        // O(1)-VRAM fallback: recompute single layer forward intermediates into scratchActs
        gpuMemcpyD2D(ws.hCur, hEntry, size_t(N) * D * sizeof(uint16_t), gpu.stream);
        natLayerForward(gpu, m, ws, lyrIdx, ws.hCur, ws.scratchActs, true);
        actsPtr = &ws.scratchActs;
    }
    const LayerActs &acts = *actsPtr;

    // 1. MLP sublayer backward
    kF32ToBF16(gpu.stream, dHF32, ws.dTmp4, N * D); // dDownOut [N, D]
    gpuGemmBF16ToF32(gpu, true, false, ws.dTmp4, acts.wSilu, m.params[lr.downProj].gradF32, D, FFN, N, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dTmp4, m.params[lr.downProj].paramBF16, ws.dTmp1, N, FFN, D, 1.0f, 0.0f);
    kSiluMulBwdBF16(gpu.stream, acts.wGatePre, acts.wUpPre, ws.dTmp1, ws.dTmp2, ws.dTmp3, N * FFN);
    gpuGemmBF16ToF32(gpu, true, false, ws.dTmp2, acts.wFfnNorm, m.params[lr.gateProj].gradF32, FFN, D, N, 1.0f, 1.0f);
    gpuGemmBF16ToF32(gpu, true, false, ws.dTmp3, acts.wFfnNorm, m.params[lr.upProj].gradF32,   FFN, D, N, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dTmp2, m.params[lr.gateProj].paramBF16, ws.dTmp1, N, D, FFN, 1.0f, 0.0f);
    gpuGemmBF16(gpu, false, false, ws.dTmp3, m.params[lr.upProj].paramBF16,   ws.dTmp1, N, D, FFN, 1.0f, 1.0f);
    kRmsNormBwdBF16(gpu.stream, acts.wAfterAttn, m.params[lr.ffnNorm].paramBF16, ws.dTmp1,
                    ws.dTmp2, m.params[lr.ffnNorm].gradF32, N, D, eps);
    kAddBF16ToF32(gpu.stream, dHF32, ws.dTmp2, N * D, 1.0f);

    // 2. Attention sublayer backward (Flash GQA + QK-Norm+RoPE Full + QKV/O weight grads)
    kF32ToBF16(gpu.stream, dHF32, ws.dTmp4, N * D); // dOOut [N, D]
    gpuGemmBF16ToF32(gpu, true, false, ws.dTmp4, acts.wAttnOut, m.params[lr.oProj].gradF32, D, inner, N, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dTmp4, m.params[lr.oProj].paramBF16, ws.dTmp1, N, inner, D, 1.0f, 0.0f);
    if (ws.useTcAttn) {
        tcAttnBwdBF16(gpu, ws, acts.wQ, acts.wK, acts.wV, acts.wAttnOut, ws.dTmp1, acts.wLse,
                      ws.dDQ, ws.dDK, ws.dDV, ws.B, ws.S, Hq, Hkv, Dh);
    } else {
        kFlashGqaBwdBF16(gpu.stream, acts.wQ, acts.wK, acts.wV, acts.wAttnOut, ws.dTmp1, acts.wLse,
                         ws.dDQ, ws.dDK, ws.dDV, ws.wDRow, ws.B, ws.S, Hq, Hkv, Dh);
    }
    kQkNormRopeBwdFullBF16(gpu.stream, acts.wQPre, acts.wKPre,
                           m.params[lr.qNorm].paramBF16, m.params[lr.kNorm].paramBF16,
                           ws.dDQ, ws.dDK,
                           m.params[lr.qNorm].gradF32, m.params[lr.kNorm].gradF32,
                           nullptr, 0, ws.B, ws.S, Hq, Hkv, Dh, eps, m.ropeTheta);
    gpuGemmBF16ToF32(gpu, true, false, ws.dDQ, acts.wAttnNorm, m.params[lr.qProj].gradF32, inner, D, N, 1.0f, 1.0f);
    gpuGemmBF16ToF32(gpu, true, false, ws.dDK, acts.wAttnNorm, m.params[lr.kProj].gradF32, kvInner, D, N, 1.0f, 1.0f);
    gpuGemmBF16ToF32(gpu, true, false, ws.dDV, acts.wAttnNorm, m.params[lr.vProj].gradF32, kvInner, D, N, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dDQ, m.params[lr.qProj].paramBF16, ws.dTmp1, N, D, inner, 1.0f, 0.0f);
    gpuGemmBF16(gpu, false, false, ws.dDK, m.params[lr.kProj].paramBF16, ws.dTmp1, N, D, kvInner, 1.0f, 1.0f);
    gpuGemmBF16(gpu, false, false, ws.dDV, m.params[lr.vProj].paramBF16, ws.dTmp1, N, D, kvInner, 1.0f, 1.0f);
    kRmsNormBwdBF16(gpu.stream, hEntry, m.params[lr.attnNorm].paramBF16, ws.dTmp1,
                    ws.dTmp2, m.params[lr.attnNorm].gradF32, N, D, eps);
    kAddBF16ToF32(gpu.stream, dHF32, ws.dTmp2, N * D, 1.0f);
}

// Compute chunked LM Head + Cross-Entropy forward (and optionally exact backward into dHF32, finalNorm, embedW)
static double natHeadChunkedFwdBwd(GpuContext &gpu, NatModel &m, PretrainWS &ws,
                                   const uint16_t *hPreNorm, float lossWeight,
                                   bool runBackward, float *dHOutF32,
                                   bool syncLoss = true, float *dAccumLoss = nullptr) {
    const int N = ws.N, D = m.D, V = m.V;
    kRmsNormBF16(gpu.stream, hPreNorm, m.params[m.finalNormIdx].paramBF16, ws.hFinalNorm, N, D, m.normEps);
    gpuMemsetZero(ws.dLossSum, sizeof(float), gpu.stream);

    float gradScale = lossWeight / float(N);
    for (int off = 0; off < N; off += ws.chunkToks) {
        int nc = std::min(ws.chunkToks, N - off);
        const uint16_t *hSlice = ws.hFinalNorm + size_t(off) * D;
        gpuLinearBF16ToF32(gpu, hSlice, m.params[m.embedIdx].paramBF16, ws.cLogits, nc, V, D);
        kCrossEntropyChunkFwdBwd(gpu.stream, ws.cLogits, ws.dTargets + off,
                                 runBackward ? ws.cDLogits : nullptr,
                                 ws.dLossSum, nc, V, gradScale);
        if (runBackward) {
            // Tied LM head weight gradient: gEmbed[V, D] += cDLogits^T @ hSlice
            gpuGemmBF16ToF32(gpu, true, false, ws.cDLogits, hSlice, m.params[m.embedIdx].gradF32, V, D, nc, 1.0f, 1.0f);
            // Input gradient: dNorm[nc, D] = cDLogits @ embedW
            gpuGemmBF16(gpu, false, false, ws.cDLogits, m.params[m.embedIdx].paramBF16,
                        ws.dTmp1 + size_t(off) * D, nc, D, V, 1.0f, 0.0f);
        }
    }
    if (runBackward) {
        kRmsNormBwdBF16(gpu.stream, hPreNorm, m.params[m.finalNormIdx].paramBF16, ws.dTmp1,
                        ws.dTmp2, m.params[m.finalNormIdx].gradF32, N, D, m.normEps);
        kAddBF16ToF32(gpu.stream, dHOutF32, ws.dTmp2, N * D, 1.0f);
    }
    if (dAccumLoss) {
        kAddF32Inplace(gpu.stream, dAccumLoss, ws.dLossSum, 1, lossWeight / float(N));
    }
    if (!syncLoss) return 0.0;
    float lossHost = 0.0f;
    gpuMemcpyD2H(&lossHost, ws.dLossSum, sizeof(float), gpu.stream);
    gpuSync(gpu.stream);
    return double(lossHost) / double(N);
}

// Complete forward + truncated exact k-step BPTT (+ optional auxiliary Pass-0 supervision, ZERO host sync!)
static double natMicrostepFwdBwd(GpuContext &gpu, NatModel &m, PretrainWS &ws,
                                 const std::vector<int32_t> &xIds,
                                 const std::vector<int32_t> &yIds,
                                 int activePasses, int bpttSteps,
                                 float mainWeight, float auxPass0Weight,
                                 bool runBackward, bool syncLoss = true, float *dAccumLoss = nullptr) {
    const int N = ws.N, D = m.D;
    const size_t ndBytes = size_t(N) * D * sizeof(uint16_t);
    const size_t ndF32   = size_t(N) * D * sizeof(float);
    const bool doAux = (activePasses >= 2 && auxPass0Weight > 0.0f);
    const int bpttStart = (activePasses <= 1) ? 1 : std::max(1, activePasses - std::min(bpttSteps, ws.maxBptt));
    const int nBpttLaps = (activePasses >= 2) ? (activePasses - bpttStart) : 0;
    const bool fullBpttToPass0 = (activePasses == 1) || (bpttStart == 1);
    const bool needPass0Bwd = runBackward && (fullBpttToPass0 || doAux);
    const bool cached = ws.useActCache;

    gpuMemcpyH2D(ws.dIds,     xIds.data(), size_t(N) * sizeof(int32_t), gpu.stream);
    gpuMemcpyH2D(ws.dTargets, yIds.data(), size_t(N) * sizeof(int32_t), gpu.stream);

    // 1. Embeddings + Prelude -> immutable anchor x0
    kEmbedLookupBF16(gpu.stream, ws.dIds, m.params[m.embedIdx].paramBF16, ws.hCur, N, D);
    for (int i = 0; i < m.preL; ++i) {
        if (runBackward) gpuMemcpyD2D(ws.preIn[i], ws.hCur, ndBytes, gpu.stream);
        LayerActs &a = (cached && runBackward) ? ws.preActs[i] : ws.scratchActs;
        natLayerForward(gpu, m, ws, i, ws.hCur, a, cached && runBackward);
    }
    gpuMemcpyD2D(ws.x0, ws.hCur, ndBytes, gpu.stream);

    // 2. Recurrent Core Pass 0 -> h0
    for (int j = 0; j < m.coreL; ++j) {
        if (needPass0Bwd) gpuMemcpyD2D(ws.pass0In[j], ws.hCur, ndBytes, gpu.stream);
        LayerActs &a = (cached && needPass0Bwd) ? ws.pass0Acts[j] : ws.scratchActs;
        natLayerForward(gpu, m, ws, m.preL + j, ws.hCur, a, cached && needPass0Bwd);
    }
    gpuMemcpyD2D(ws.h0, ws.hCur, ndBytes, gpu.stream);

    // 3. Recurrent Core Laps p = 1 .. activePasses - 1
    const float dt = (activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
    if (activePasses >= 2) {
        gpuMemcpyD2D(ws.hPrevRoll, ws.h0, ndBytes, gpu.stream);
        for (int p = 1; p < activePasses; ++p) {
            float tPhase = std::clamp(float(p) * dt, 0.0f, 1.0f);
            kNatPhasePrepF32(gpu.stream,
                             m.params[m.gateBaseIdx].masterF32,
                             m.params[m.gatePhaseIdx].masterF32,
                             m.params[m.phaseProjIdx].paramBF16,
                             ws.alphaDF32, ws.sigDF32, ws.phaseVecF32,
                             D, m.phaseDim, dt, tPhase);
            bool saveLap = runBackward && (p >= bpttStart);
            int slot = p - bpttStart;
            if (saveLap) gpuMemcpyD2D(ws.lapHPrev[slot], ws.hPrevRoll, ndBytes, gpu.stream);

            kTorusInjectBF16(gpu.stream, ws.hPrevRoll, ws.x0,
                             m.params[m.betaHIdx].paramBF16, m.params[m.betaXIdx].paramBF16,
                             m.params[m.bridgeWIdx].paramBF16, ws.phaseVecF32,
                             ws.hCur, N, D, m.normEps);
            for (int j = 0; j < m.coreL; ++j) {
                if (saveLap) gpuMemcpyD2D(ws.lapLayerIn[slot][j], ws.hCur, ndBytes, gpu.stream);
                LayerActs &a = (cached && saveLap) ? ws.lapActs[slot][j] : ws.scratchActs;
                natLayerForward(gpu, m, ws, m.preL + j, ws.hCur, a, cached && saveLap);
            }
            if (saveLap) gpuMemcpyD2D(ws.lapCoreOut[slot], ws.hCur, ndBytes, gpu.stream);
            kLeakyBlendPerChanBF16(gpu.stream, ws.hPrevRoll, ws.hCur, ws.alphaDF32, ws.hPrevRoll, N, D);
        }
        gpuMemcpyD2D(ws.hCur, ws.hPrevRoll, ndBytes, gpu.stream);
    }

    // 4. Primary Coda + Final Norm + Chunked CE Loss
    for (int j = 0; j < m.codaL; ++j) {
        if (runBackward) gpuMemcpyD2D(ws.codaIn[j], ws.hCur, ndBytes, gpu.stream);
        LayerActs &a = (cached && runBackward) ? ws.codaActs[j] : ws.scratchActs;
        natLayerForward(gpu, m, ws, m.preL + m.coreL + j, ws.hCur, a, cached && runBackward);
    }
    gpuMemcpyD2D(ws.hFinal, ws.hCur, ndBytes, gpu.stream);

    if (runBackward) {
        gpuMemsetZero(ws.dHF32, ndF32, gpu.stream);
        gpuMemsetZero(ws.dX0F32, ndF32, gpu.stream);
    }
    double mainLoss = natHeadChunkedFwdBwd(gpu, m, ws, ws.hFinal, mainWeight, runBackward, ws.dHF32,
                                           syncLoss, dAccumLoss);
    double totalLoss = double(mainWeight) * mainLoss;

    if (!runBackward) {
        if (doAux) {
            gpuMemcpyD2D(ws.hCur, ws.h0, ndBytes, gpu.stream);
            for (int j = 0; j < m.codaL; ++j) {
                natLayerForward(gpu, m, ws, m.preL + m.coreL + j, ws.hCur, ws.scratchActs, false);
            }
            double auxLoss = natHeadChunkedFwdBwd(gpu, m, ws, ws.hCur, auxPass0Weight, false, nullptr,
                                                  syncLoss, dAccumLoss);
            totalLoss += double(auxPass0Weight) * auxLoss;
        }
        return totalLoss;
    }

    // 5. Primary Coda Backward -> ws.dHF32 = dL_main / d(h^(N-1))
    for (int j = m.codaL - 1; j >= 0; --j) {
        natLayerBackward(gpu, m, ws, m.preL + m.coreL + j, ws.codaIn[j],
                         cached ? &ws.codaActs[j] : nullptr, ws.dHF32);
    }

    // 6. Exact Multi-Lap BPTT through the last nBpttLaps recurrent laps (100% GPU, ZERO host sync!)
    for (int slot = nBpttLaps - 1; slot >= 0; --slot) {
        int p = bpttStart + slot;
        float tPhase = std::clamp(float(p) * dt, 0.0f, 1.0f);
        kNatPhasePrepF32(gpu.stream,
                         m.params[m.gateBaseIdx].masterF32,
                         m.params[m.gatePhaseIdx].masterF32,
                         m.params[m.phaseProjIdx].paramBF16,
                         ws.alphaDF32, ws.sigDF32, ws.phaseVecF32,
                         D, m.phaseDim, dt, tPhase);

        // Leaky-blend backward: splits ws.dHF32 into ws.dNextHF32 ((1-a)*dH) and ws.dTmp4 (a*dH -> core out) + dAlphaD
        gpuMemsetZero(ws.dNextHF32, ndF32, gpu.stream);
        gpuMemsetZero(ws.dAlphaDF32, size_t(D) * sizeof(float), gpu.stream);
        kLeakyBlendPerChanBwdBF16(gpu.stream, ws.lapHPrev[slot], ws.lapCoreOut[slot],
                                  ws.dHF32, ws.alphaDF32,
                                  ws.dNextHF32, ws.dTmp4, ws.dAlphaDF32, N, D);

        // GPU-side gate_base & gate_phase gradient accumulation (zero sync!)
        kNatPhaseGateBwdF32(gpu.stream, ws.dAlphaDF32, ws.alphaDF32, ws.sigDF32,
                            m.params[m.gateBaseIdx].gradF32, m.params[m.gatePhaseIdx].gradF32,
                            D, m.phaseDim, tPhase);

        // Core backward: L_{preL+coreL-1} .. L_{preL}
        kBF16ToF32(gpu.stream, ws.dTmp4, ws.dHF32, N * D);
        for (int j = m.coreL - 1; j >= 0; --j) {
            natLayerBackward(gpu, m, ws, m.preL + j, ws.lapLayerIn[slot][j],
                             cached ? &ws.lapActs[slot][j] : nullptr, ws.dHF32);
        }

        // Anchored Input-Injection Bridge backward -> accumulates into dNextHF32 (hPrev) AND dX0F32 (x0)!
        gpuMemsetZero(ws.dPhaseVecF32, size_t(D) * sizeof(float), gpu.stream);
        kTorusInjectBwdBF16(gpu.stream, ws.lapHPrev[slot], ws.x0,
                            m.params[m.betaHIdx].paramBF16, m.params[m.betaXIdx].paramBF16,
                            m.params[m.bridgeWIdx].paramBF16, ws.dHF32,
                            ws.dNextHF32, ws.dX0F32,
                            m.params[m.betaHIdx].gradF32, m.params[m.betaXIdx].gradF32,
                            m.params[m.bridgeWIdx].gradF32, ws.dPhaseVecF32,
                            N, D, m.normEps);

        // GPU-side phase_proj gradient accumulation (zero sync!)
        kNatPhaseProjBwdF32(gpu.stream, ws.dPhaseVecF32, m.params[m.phaseProjIdx].gradF32,
                            D, m.phaseDim, tPhase);

        // Hand off exact gradient to lap p - 1
        gpuMemcpyD2D(ws.dHF32, ws.dNextHF32, ndF32, gpu.stream);
    }

    // 7. Optional Auxiliary Pass-0 Supervision (reuses codaActs cleanly since primary Coda backward is done!)
    if (!fullBpttToPass0) {
        gpuMemsetZero(ws.dHF32, ndF32, gpu.stream); // stop gradient at h^(bpttStart-1)
    }
    if (doAux) {
        gpuMemcpyD2D(ws.hCur, ws.h0, ndBytes, gpu.stream);
        for (int j = 0; j < m.codaL; ++j) {
            gpuMemcpyD2D(ws.codaIn[j], ws.hCur, ndBytes, gpu.stream);
            LayerActs &a = cached ? ws.codaActs[j] : ws.scratchActs;
            natLayerForward(gpu, m, ws, m.preL + m.coreL + j, ws.hCur, a, cached);
        }
        gpuMemcpyD2D(ws.hFinal, ws.hCur, ndBytes, gpu.stream);
        gpuMemsetZero(ws.dNextHF32, ndF32, gpu.stream);
        double auxLoss = natHeadChunkedFwdBwd(gpu, m, ws, ws.hFinal, auxPass0Weight, true, ws.dNextHF32,
                                              syncLoss, dAccumLoss);
        totalLoss += double(auxPass0Weight) * auxLoss;
        for (int j = m.codaL - 1; j >= 0; --j) {
            natLayerBackward(gpu, m, ws, m.preL + m.coreL + j, ws.codaIn[j],
                             cached ? &ws.codaActs[j] : nullptr, ws.dNextHF32);
        }
        kAddF32Inplace(gpu.stream, ws.dHF32, ws.dNextHF32, N * D, 1.0f);
    }

    // 8. Core Pass-0 Backward -> adds into ws.dX0F32!
    if (needPass0Bwd) {
        for (int j = m.coreL - 1; j >= 0; --j) {
            natLayerBackward(gpu, m, ws, m.preL + j, ws.pass0In[j],
                             cached ? &ws.pass0Acts[j] : nullptr, ws.dHF32);
        }
        kAddF32Inplace(gpu.stream, ws.dX0F32, ws.dHF32, N * D, 1.0f);
    }

    // 9. Prelude Backward + Embedding Scatter-Add Backward (ALWAYS active via x0 anchor!)
    for (int i = m.preL - 1; i >= 0; --i) {
        natLayerBackward(gpu, m, ws, i, ws.preIn[i],
                         cached ? &ws.preActs[i] : nullptr, ws.dX0F32);
    }
    kEmbedLookupBwdF32(gpu.stream, ws.dIds, ws.dX0F32, m.params[m.embedIdx].gradF32, N, D);

    return totalLoss;
}

static bool saveNatCheckpoint(const std::string &dir, const NatModel &m,
                              const BraidEngine::PretrainConfig &pcfg,
                              int step, uint64_t tokensSeen, uint64_t rngSeed,
                              void *stream, bool saveOptim) {
    QDir().mkpath(QString::fromStdString(dir));

    std::vector<std::vector<uint16_t>> ownedBf;
    std::vector<std::vector<float>> ownedF32;
    std::vector<WriteTensor> wlist;
    ownedBf.reserve(m.params.size());
    ownedF32.reserve(4);

    for (const auto &p : m.params) {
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
    if (!writeSafeTensors(dir + "/model.safetensors", wlist, &wErr)) {
        fprintf(stderr, "[pretrain] Failed saving model.safetensors: %s\n", wErr.c_str());
        return false;
    }

    QJsonObject cfg;
    cfg["architectures"] = QJsonArray{"BraidToroidV2Native"};
    cfg["torus_arch"] = "toroid_v2_native";
    cfg["torus_mode"] = "native";
    cfg["torus_version"] = 2;
    cfg["torus_passes"] = 4;
    cfg["torus_start"] = m.preL;
    cfg["torus_end"] = m.preL + m.coreL;
    cfg["torus_phase_dim"] = m.phaseDim;
    cfg["torus_euler_scale"] = true;
    cfg["hidden_size"] = m.D;
    cfg["num_layers"] = m.numL;
    cfg["num_attention_heads"] = m.Hq;
    cfg["num_kv_heads"] = m.Hkv;
    cfg["head_dim"] = m.Dh;
    cfg["intermediate_size"] = m.FFN;
    cfg["vocab_size"] = m.V;
    cfg["max_position_embeddings"] = 4096;
    cfg["rope_theta"] = double(m.ropeTheta);
    cfg["norm_eps"] = double(m.normEps);
    cfg["qk_norm"] = true;
    cfg["tie_word_embeddings"] = true;
    cfg["attn_res"] = false;
    cfg["strand_k"] = 0;
    {
        QFile f(QString::fromStdString(dir + "/config.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(cfg).toJson(QJsonDocument::Indented));
    }
    {
        QJsonObject meta;
        meta["name"] = QString::fromStdString(pcfg.runName);
        meta["torus_arch"] = "toroid_v2_native";
        meta["torus_version"] = 2;
        meta["torus_mode"] = "native";
        meta["torus_passes"] = 4;
        meta["step"] = step;
        meta["tokens_seen"] = qint64(tokensSeen);
        meta["rng_seed"] = qint64(rngSeed);
        meta["unique_params"] = qint64(m.totalParams());
        QFile f(QString::fromStdString(dir + "/braid_meta.json"));
        if (f.open(QIODevice::WriteOnly)) f.write(QJsonDocument(meta).toJson(QJsonDocument::Indented));
    }

    if (saveOptim) {
        std::string tmpOpt = dir + "/optimizer.bin.tmp";
        FILE *fp = std::fopen(tmpOpt.c_str(), "wb");
        if (fp) {
            uint64_t hdr[4] = {0x54504F43ULL, uint64_t(step), tokensSeen, rngSeed};
            std::fwrite(hdr, sizeof(uint64_t), 4, fp);
            std::vector<float> buf;
            for (const auto &p : m.params) {
                buf.resize(p.numel);
                gpuMemcpyD2H(buf.data(), p.masterF32, p.numel * sizeof(float), stream); gpuSync(stream);
                std::fwrite(buf.data(), sizeof(float), p.numel, fp);
                gpuMemcpyD2H(buf.data(), p.mState,    p.numel * sizeof(float), stream); gpuSync(stream);
                std::fwrite(buf.data(), sizeof(float), p.numel, fp);
                if (p.vState) {
                    gpuMemcpyD2H(buf.data(), p.vState, p.numel * sizeof(float), stream); gpuSync(stream);
                    std::fwrite(buf.data(), sizeof(float), p.numel, fp);
                }
            }
            std::fclose(fp);
            std::rename(tmpOpt.c_str(), (dir + "/optimizer.bin").c_str());
        }
    }
    return true;
}

static bool loadNatOptimizerResume(const std::string &dir, NatModel &m,
                                   int &outStep, uint64_t &outTokens, uint64_t &outRngSeed, void *stream) {
    FILE *fp = std::fopen((dir + "/optimizer.bin").c_str(), "rb");
    if (!fp) return false;
    uint64_t hdr[4] = {};
    if (std::fread(hdr, sizeof(uint64_t), 4, fp) != 4 ||
        (hdr[0] != 0x54504F42ULL && hdr[0] != 0x54504F43ULL)) {
        std::fclose(fp);
        return false;
    }
    bool v2Format = (hdr[0] == 0x54504F43ULL);
    outStep = int(hdr[1]);
    outTokens = hdr[2];
    outRngSeed = hdr[3];
    std::vector<float> buf;
    for (auto &p : m.params) {
        buf.resize(p.numel);
        if (std::fread(buf.data(), sizeof(float), p.numel, fp) != p.numel) { std::fclose(fp); return false; }
        gpuMemcpyH2D(p.masterF32, buf.data(), p.numel * sizeof(float), nullptr);
        if (p.paramBF16) kF32ToBF16(stream, p.masterF32, p.paramBF16, int(p.numel));
        if (std::fread(buf.data(), sizeof(float), p.numel, fp) != p.numel) { std::fclose(fp); return false; }
        gpuMemcpyH2D(p.mState, buf.data(), p.numel * sizeof(float), nullptr);
        if (!v2Format || p.vState) {
            if (std::fread(buf.data(), sizeof(float), p.numel, fp) != p.numel) { std::fclose(fp); return false; }
            if (p.vState) gpuMemcpyH2D(p.vState, buf.data(), p.numel * sizeof(float), nullptr);
        }
    }
    std::fclose(fp);
    gpuSync(stream);
    m.syncPhaseHost(stream);
    return true;
}

} // namespace

// ── 12-Thread Native C++ Stream Tokenizer (stdin length-prefixed UTF-8 -> .btok) ─

bool BraidEngine::tokenizeStreamToShards(const std::string &outDir, const std::string &prefix,
                                         int64_t shardTokens, int64_t valTokens, int numThreads) {
    if (!m_tok.isLoaded()) {
        fprintf(stderr, "[tokenize] Tokenizer not loaded!\n");
        return false;
    }
    QDir().mkpath(QString::fromStdString(outDir));
    numThreads = std::clamp(numThreads, 1, 32);
    if (shardTokens < 100000) shardTokens = 100000000;

    auto t0 = std::chrono::steady_clock::now();
    uint16_t eos = uint16_t(m_tok.eosId());
    int V = m_tok.vocabSize();

    std::vector<uint16_t> valBuf;
    if (valTokens > 0) valBuf.reserve(size_t(valTokens) + 8192);
    bool valWritten = (valTokens <= 0);

    std::vector<uint16_t> curShard;
    curShard.reserve(size_t(shardTokens) + 65536);
    int shardIdx = 0;
    uint64_t totalDocs = 0, totalToks = 0, totalBytes = 0;

    auto flushShard = [&]() {
        if (curShard.empty()) return;
        char nameBuf[256];
        snprintf(nameBuf, sizeof(nameBuf), "%s/%s_%04d.btok", outDir.c_str(), prefix.c_str(), shardIdx++);
        if (writeBtokFile(nameBuf, curShard, V)) {
            fprintf(stderr, "[tokenize] Wrote %s (%zu tokens)\n", nameBuf, curShard.size());
        }
        curShard.clear();
    };

    const size_t kBatchDocs = 512;
    std::vector<std::string> batch;
    batch.reserve(kBatchDocs);

    while (true) {
        batch.clear();
        for (size_t i = 0; i < kBatchDocs; ++i) {
            uint32_t len = 0;
            if (std::fread(&len, sizeof(uint32_t), 1, stdin) != 1) break;
            if (len == 0 || len > 16 * 1024 * 1024) break;
            std::string doc(len, '\0');
            if (std::fread(doc.data(), 1, len, stdin) != len) break;
            totalBytes += len;
            batch.push_back(std::move(doc));
        }
        if (batch.empty()) break;

        size_t nDocs = batch.size();
        std::vector<std::vector<uint16_t>> encoded(nDocs);
        int nW = std::min(numThreads, int(nDocs));
        std::vector<std::thread> workers;
        workers.reserve(nW);
        for (int w = 0; w < nW; ++w) {
            workers.emplace_back([&, w]() {
                for (size_t i = size_t(w); i < nDocs; i += size_t(nW)) {
                    auto ids = m_tok.encode(batch[i]);
                    auto &dst = encoded[i];
                    dst.reserve(ids.size() + 1);
                    for (int32_t id : ids) {
                        if (id >= 0 && id < V) dst.push_back(uint16_t(id));
                    }
                    dst.push_back(eos);
                }
            });
        }
        for (auto &th : workers) th.join();

        for (size_t i = 0; i < nDocs; ++i) {
            const auto &ev = encoded[i];
            totalDocs++;
            totalToks += ev.size();
            if (!valWritten) {
                valBuf.insert(valBuf.end(), ev.begin(), ev.end());
                if (int64_t(valBuf.size()) >= valTokens) {
                    std::string vp = outDir + "/val.btok";
                    writeBtokFile(vp, valBuf, V);
                    fprintf(stderr, "[tokenize] Wrote %s (%zu tokens)\n", vp.c_str(), valBuf.size());
                    valBuf.clear();
                    valBuf.shrink_to_fit();
                    valWritten = true;
                }
            } else {
                curShard.insert(curShard.end(), ev.begin(), ev.end());
                if (int64_t(curShard.size()) >= shardTokens) flushShard();
            }
        }

        if (totalDocs % 10000 < kBatchDocs) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[tokenize] %llu docs · %.2fM tokens · %.1f MB/s · %.2fM tok/s\n",
                    (unsigned long long)totalDocs, double(totalToks) / 1e6,
                    (double(totalBytes) / 1e6) / std::max(0.01, sec),
                    (double(totalToks) / 1e6) / std::max(0.01, sec));
        }
    }

    if (!valWritten && !valBuf.empty()) {
        writeBtokFile(outDir + "/val.btok", valBuf, V);
    }
    flushShard();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[tokenize] Complete: %llu docs, %.2fM tokens in %.1fs (%.2fM tok/s)\n",
            (unsigned long long)totalDocs, double(totalToks) / 1e6, sec,
            (double(totalToks) / 1e6) / std::max(0.01, sec));
    return true;
}

// ── Pure C++ Latent-Reasoning Curriculum Generator (.btok) ────────────────────

bool BraidEngine::generateReasoningShard(const std::string &outPath, int64_t targetTokens, uint64_t seed) {
    if (!m_tok.isLoaded()) return false;
    QFileInfo fi(QString::fromStdString(outPath));
    QDir().mkpath(fi.absolutePath());

    static const char *kNames[] = {
        "Ada", "Bram", "Cleo", "Dante", "Elin", "Farah", "Gideon", "Hana", "Idris", "Juno",
        "Kael", "Lina", "Milo", "Noor", "Orin", "Petra", "Quinn", "Rhea", "Soren", "Talia",
        "Umar", "Vesper", "Wren", "Yara", "Zane", "Asha", "Cyrus", "Freya", "Hugo", "Iris"
    };
    static const char *kItems[] = {
        "key", "compass", "prism", "lantern", "scroll", "ring", "ledger", "crystal", "badge", "seal",
        "flute", "mirror", "clock", "coin", "tablet", "locket", "chalice", "blade", "quill", "globe"
    };
    static const char *kColors[] = {
        "amber", "cobalt", "crimson", "emerald", "ivory", "indigo", "ochre", "silver", "violet", "scarlet",
        "jade", "copper", "obsidian", "saffron", "azure", "bronze"
    };
    static const char *kPlaces[] = {
        "tower", "harbor", "vault", "library", "foundry", "chapel", "garden", "observatory", "bridge", "citadel",
        "market", "cavern", "gallery", "beacon", "courtyard", "archive"
    };

    std::mt19937_64 rng(seed);
    std::vector<uint16_t> out;
    out.reserve(size_t(targetTokens) + 16384);
    uint16_t eos = uint16_t(m_tok.eosId());
    int V = m_tok.vocabSize();

    auto sampleDistinct = [&](int maxN, int cnt) {
        std::vector<int> idx(maxN);
        std::iota(idx.begin(), idx.end(), 0);
        for (int i = 0; i < cnt; ++i) std::swap(idx[i], idx[i + int(rng() % (maxN - i))]);
        idx.resize(cnt);
        return idx;
    };

    int64_t episodes = 0;
    while (int64_t(out.size()) < targetTokens) {
        std::string txt;
        int kind = int(rng() % 6);

        if (kind == 0) {
            // 2-to-4 hop entity chain (shuffled order -> requires multi-hop latent composition!)
            int hops = 2 + int(rng() % 3);
            auto nm = sampleDistinct(30, hops + 2);
            auto col = sampleDistinct(16, 2);
            std::vector<std::string> facts;
            for (int h = 0; h < hops; ++h) {
                facts.push_back(std::string(kNames[nm[h]]) + " passes the parcel to " + kNames[nm[h + 1]] + ".");
            }
            facts.push_back(std::string(kNames[nm[hops]]) + " places the parcel in the " + kColors[col[0]] + " box.");
            facts.push_back(std::string(kNames[nm[hops + 1]]) + " guards the " + kColors[col[1]] + " box.");
            std::shuffle(facts.begin(), facts.end(), rng);
            txt = "Relay puzzle:\n";
            for (const auto &f : facts) txt += f + " ";
            txt += "\nQuestion: Starting from " + std::string(kNames[nm[0]]) + ", which box receives the parcel?\nAnswer: The " +
                   std::string(kColors[col[0]]) + " box.";
        } else if (kind == 1) {
            // Transitive ordering (3 to 5 items, shuffled)
            int n = 3 + int(rng() % 3);
            auto nm = sampleDistinct(30, n);
            std::vector<std::string> facts;
            for (int i = 0; i + 1 < n; ++i) {
                facts.push_back(std::string(kNames[nm[i]]) + " is taller than " + kNames[nm[i + 1]] + ".");
            }
            std::shuffle(facts.begin(), facts.end(), rng);
            bool askTall = (rng() % 2 == 0);
            txt = "Ordering puzzle:\n";
            for (const auto &f : facts) txt += f + " ";
            txt += "\nQuestion: Who is the " + std::string(askTall ? "tallest" : "shortest") + "?\nAnswer: " +
                   std::string(kNames[askTall ? nm[0] : nm[n - 1]]) + ".";
        } else if (kind == 2) {
            // Variable register state machine (3 to 5 steps)
            int a = 1 + int(rng() % 15);
            int b = 1 + int(rng() % 15);
            int c = 1 + int(rng() % 15);
            int steps = 3 + int(rng() % 3);
            txt = "State trace:\nStart with a = " + std::to_string(a) + ", b = " + std::to_string(b) +
                  ", c = " + std::to_string(c) + ".\n";
            for (int s = 0; s < steps; ++s) {
                int op = int(rng() % 5);
                int delta = 1 + int(rng() % 9);
                if (op == 0) { a += delta; txt += "Add " + std::to_string(delta) + " to a. "; }
                else if (op == 1) { b -= delta; txt += "Subtract " + std::to_string(delta) + " from b. "; }
                else if (op == 2) { std::swap(a, b); txt += "Swap a and b. "; }
                else if (op == 3) { c += a; txt += "Add a to c. "; }
                else { std::swap(b, c); txt += "Swap b and c. "; }
            }
            int qv = int(rng() % 3);
            const char *qName = (qv == 0) ? "a" : ((qv == 1) ? "b" : "c");
            int ans = (qv == 0) ? a : ((qv == 1) ? b : c);
            txt += "\nQuestion: What is the final value of " + std::string(qName) + "?\nAnswer: " + std::to_string(ans) + ".";
        } else if (kind == 3) {
            // Multi-step arithmetic
            int x = 10 + int(rng() % 90);
            int y = 2 + int(rng() % 30);
            int z = 2 + int(rng() % 12);
            int mode = int(rng() % 3);
            if (mode == 0) {
                int ans = (x + y) * z;
                txt = "Math problem:\nCompute (" + std::to_string(x) + " + " + std::to_string(y) + ") * " +
                      std::to_string(z) + ".\nStep 1: " + std::to_string(x) + " + " + std::to_string(y) + " = " +
                      std::to_string(x + y) + ".\nStep 2: " + std::to_string(x + y) + " * " + std::to_string(z) +
                      " = " + std::to_string(ans) + ".\nAnswer: " + std::to_string(ans) + ".";
            } else if (mode == 1) {
                int ans = x * z - y;
                txt = "Math problem:\nCompute " + std::to_string(x) + " * " + std::to_string(z) + " - " +
                      std::to_string(y) + ".\nAnswer: " + std::to_string(ans) + ".";
            } else {
                int ans = (x + y + z) % 7;
                txt = "Modular arithmetic:\nFind (" + std::to_string(x) + " + " + std::to_string(y) + " + " +
                      std::to_string(z) + ") mod 7.\nSum is " + std::to_string(x + y + z) +
                      ", remainder modulo 7 is " + std::to_string(ans) + ".\nAnswer: " + std::to_string(ans) + ".";
            }
        } else if (kind == 4) {
            // Stack / list manipulation
            auto items = sampleDistinct(20, 6);
            std::vector<std::string> st = {kItems[items[0]], kItems[items[1]]};
            txt = "List simulation:\nStart with [" + st[0] + ", " + st[1] + "]. ";
            int nextI = 2;
            int ops = 3 + int(rng() % 3);
            for (int o = 0; o < ops; ++o) {
                if (st.size() > 1 && rng() % 3 == 0) {
                    st.pop_back();
                    txt += "Remove the last item. ";
                } else if (nextI < 6 && rng() % 2 == 0) {
                    st.push_back(kItems[items[nextI++]]);
                    txt += "Append " + st.back() + ". ";
                } else {
                    std::reverse(st.begin(), st.end());
                    txt += "Reverse the list. ";
                }
            }
            bool askFirst = (rng() % 2 == 0);
            txt += "\nQuestion: What is the " + std::string(askFirst ? "first" : "last") + " item in the list?\nAnswer: " +
                   (askFirst ? st.front() : st.back()) + ".";
        } else {
            // Multi-hop location/container binding
            auto nm = sampleDistinct(30, 2);
            auto it = sampleDistinct(20, 2);
            auto pl = sampleDistinct(16, 2);
            auto col = sampleDistinct(16, 2);
            std::vector<std::string> facts = {
                std::string(kNames[nm[0]]) + " owns the " + kItems[it[0]] + ".",
                std::string(kNames[nm[1]]) + " owns the " + kItems[it[1]] + ".",
                std::string("The ") + kItems[it[0]] + " is stored in the " + kPlaces[pl[0]] + ".",
                std::string("The ") + kItems[it[1]] + " is stored in the " + kPlaces[pl[1]] + ".",
                std::string("The ") + kPlaces[pl[0]] + " has a " + kColors[col[0]] + " roof.",
                std::string("The ") + kPlaces[pl[1]] + " has a " + kColors[col[1]] + " roof."
            };
            std::shuffle(facts.begin(), facts.end(), rng);
            int target = int(rng() % 2);
            txt = "Deduction:\n";
            for (const auto &f : facts) txt += f + " ";
            txt += "\nQuestion: What roof color covers the building storing " + std::string(kNames[nm[target]]) +
                   "'s item?\nAnswer: " + std::string(kColors[col[target]]) + ".";
        }

        auto ids = m_tok.encode(txt);
        for (int32_t id : ids) {
            if (id >= 0 && id < V) out.push_back(uint16_t(id));
        }
        out.push_back(eos);
        episodes++;
    }

    bool ok = writeBtokFile(outPath, out, V);
    fprintf(stderr, "[reasoning-gen] Wrote %s (%zu tokens, %lld episodes)\n",
            outPath.c_str(), out.size(), (long long)episodes);
    return ok;
}

// ── Full From-Scratch Native C++/CUDA Toroid v2 Pretraining Loop ──────────────

QJsonObject BraidEngine::pretrainToroidFromScratch(const PretrainConfig &pcfg,
                                                   std::atomic<bool> &cancelFlag) {
    QJsonObject res;
    if (!m_tok.isLoaded()) {
        res["ok"] = false;
        res["error"] = "Tokenizer not loaded";
        return res;
    }

    BtokDataset ds;
    std::string dsErr;
    if (!ds.openDir(pcfg.dataDir, &dsErr)) {
        res["ok"] = false;
        res["error"] = QString::fromStdString(dsErr);
        return res;
    }

    std::lock_guard<std::mutex> lk(m_mutex);
    // Free any previously loaded inference model so 100% of VRAM is free for pretraining!
    freeModelWeights();
    freeScratchAndCache();

    const int V = m_tok.vocabSize();
    NatModel model;
    model.initRandom(V, pcfg.hiddenSize, pcfg.numHeads, pcfg.numKvHeads, pcfg.headDim,
                     pcfg.intermediateSize, pcfg.preludeLayers, pcfg.coreLayers, pcfg.codaLayers,
                     pcfg.phaseDim, pcfg.seed, m_gpu.stream, pcfg.useMuon);

    PretrainWS ws;
    ws.alloc(m_gpu, model, pcfg.batchSize, pcfg.seqLen, pcfg.bpttSteps, pcfg.cacheActivations);
    gpuSync(m_gpu.stream);
    gpuQueryMem(m_gpu);

    std::string outDir = pcfg.runDir + "/" + pcfg.runName;
    QDir().mkpath(QString::fromStdString(outDir));

    int startStep = 0;
    uint64_t tokensSeen = 0;
    uint64_t rngSeed = pcfg.seed;
    if (pcfg.resume && loadNatOptimizerResume(outDir, model, startStep, tokensSeen, rngSeed, m_gpu.stream)) {
        emitLog("[pretrain] Resumed '" + pcfg.runName + "' from step " + std::to_string(startStep) +
                " (" + std::to_string(double(tokensSeen) / 1e6) + "M tokens)");
    }

    std::mt19937_64 rng(rngSeed);
    int64_t nParams = model.totalParams();
    int64_t tokPerStep = int64_t(pcfg.batchSize) * pcfg.seqLen * pcfg.gradAccum;
    double vramUsedGB = double(m_gpu.totalMemBytes - m_gpu.freeMemBytes) / (1024.0 * 1024.0 * 1024.0);
    int auxEvery = std::max(1, std::min(pcfg.auxPass0Every, std::max(1, pcfg.gradAccum)));

    CurriculumSchedule customSched;
    bool customSchedActive = false;
    if (!pcfg.curriculumFile.empty()) {
        std::string sErr;
        if (!customSched.loadJson(pcfg.curriculumFile, &sErr)) {
            res["ok"] = false;
            res["error"] = QString::fromStdString(sErr);
            ws.freeAll(); model.freeAll();
            return res;
        }
        if (!ds.attachSchedule(customSched)) {
            res["ok"] = false;
            res["error"] = "Curriculum file tracks did not match >=2 shard groups in dataDir";
            ws.freeAll(); model.freeAll();
            return res;
        }
        customSchedActive = true;
    }
    const bool curriculumActive = customSchedActive || (pcfg.useCurriculum && ds.hasCurriculumTiers());
    const int curriculumDenom = (pcfg.curriculumSteps > 0) ? pcfg.curriculumSteps : std::max(1, pcfg.totalSteps);

    // Optional multi-tier held-out validation suite (val_*.btok in pcfg.evalSuiteDir)
    std::vector<MappedShard> suiteShards;
    if (!pcfg.evalSuiteDir.empty()) {
        QDir sqd(QString::fromStdString(pcfg.evalSuiteDir));
        for (const QString &fn : sqd.entryList({"val_*.btok"}, QDir::Files, QDir::Name)) {
            QString tag = fn.mid(4);
            if (tag.endsWith(".btok")) tag.chop(5);
            MappedShard ms;
            if (openSingleBtok(sqd.filePath(fn).toStdString(), tag.toStdString(), ms)) {
                suiteShards.push_back(ms);
            }
        }
    }

    fprintf(stdout,
            "\n=== BRAID NATIVE TOROID v2 FROM-SCRATCH PRETRAINING ===\n"
            "  Run        : %s -> %s\n"
            "  Model      : %.2fM unique params (D=%d, Hq=%d, Hkv=%d, Dh=%d, FFN=%d, %d+%d×N+%dL, V=%d)\n"
            "  Recurrence : N in [1..%d] (%s), truncated BPTT k=%d, auxPass0=%.2f (1/%d microsteps)\n"
            "  Curriculum : %s%s\n"
            "  Optimizer  : %s | ActCache: %s | Attn: %s (chunkToks=%d)\n"
            "  Batch      : B=%d × S=%d × accum=%d = %lld tok/step\n"
            "  Dataset    : %.2fM train tokens (%d shards) | %.2fM val tokens (%d shards) | suite=%zu buckets\n"
            "  VRAM Used  : %.2f / %.2f GB on %s\n"
            "========================================================\n",
            pcfg.runName.c_str(), outDir.c_str(),
            double(nParams) / 1e6, model.D, model.Hq, model.Hkv, model.Dh, model.FFN,
            model.preL, model.coreL, model.codaL, model.V,
            pcfg.maxPasses, pcfg.depthCurriculum ? "DEPTH CURRICULUM 1..2 -> 1..4 -> 1..N" : "fixed range",
            pcfg.bpttSteps, pcfg.auxPass0Weight, auxEvery,
            customSchedActive ? customSched.name.c_str()
                              : (curriculumActive ? "5-TIER COARSE-TO-FINE (T0..T4 + replay floor)" : "OFF (flat uniform mix)"),
            curriculumActive ? (" [span=" + std::to_string(curriculumDenom) + " steps]").c_str() : "",
            pcfg.useMuon ? "Muon (2D hidden, 5-step BF16 NS) + AdamW (embed/norm/gates)" : "AdamW (all params)",
            ws.useActCache ? "ON (zero recompute)" : "OFF (O(1) recompute)",
            ws.useTcAttn ? "TensorCore-cuBLAS" : "SIMT-FlashGQA", ws.chunkToks,
            pcfg.batchSize, pcfg.seqLen, pcfg.gradAccum, (long long)tokPerStep,
            double(ds.trainTokens()) / 1e6, ds.numTrainShards(),
            double(ds.valTokens()) / 1e6, ds.numValShards(), suiteShards.size(),
            vramUsedGB, double(m_gpu.totalMemBytes) / (1024.0 * 1024.0 * 1024.0),
            m_gpu.deviceName.c_str());
    if (customSchedActive) {
        fprintf(stdout, "  Tracks (M) :");
        for (size_t t = 0; t < customSched.tracks.size(); ++t) {
            fprintf(stdout, " %s=%.1f(c:%.2f)", customSched.tracks[t].c_str(),
                    double(ds.schedRawTokens(t)) / 1e6, double(ds.schedCanonTokens(t)) / 1e6);
        }
        fprintf(stdout, " | canonUpsample=%.1fx\n", customSched.canonUpsample);
    } else if (curriculumActive) {
        fprintf(stdout, "  Tiers (M)  : T0=%.1f | T1=%.1f | T2=%.1f | T3=%.1f | T4=%.1f\n",
                double(ds.tierTokens(0)) / 1e6, double(ds.tierTokens(1)) / 1e6,
                double(ds.tierTokens(2)) / 1e6, double(ds.tierTokens(3)) / 1e6,
                double(ds.tierTokens(4)) / 1e6);
    }
    fflush(stdout);

    auto evalValMultiPass = [&](int stepNow) {
        std::vector<int> evalPasses = {1, 2, 4, 8};
        std::vector<double> ppls;
        std::vector<int32_t> vx, vy;
        const int nValBatches = 8;
        for (int p : evalPasses) {
            double lossSum = 0.0;
            int cnt = 0;
            for (int bi = 0; bi < nValBatches; ++bi) {
                if (!ds.getValBatch(bi, pcfg.batchSize, pcfg.seqLen, vx, vy)) break;
                lossSum += natMicrostepFwdBwd(m_gpu, model, ws, vx, vy, p, pcfg.bpttSteps, 1.0f, 0.0f, false, true);
                cnt++;
            }
            double meanL = cnt ? (lossSum / cnt) : 0.0;
            ppls.push_back(std::exp(std::min(20.0, meanL)));
        }
        // Compute mean/min/max contractive gate sigmoid(gate_base)
        double gSum = 0.0, gMin = 1.0, gMax = 0.0;
        for (float g : model.hGateBase) {
            double sg = 1.0 / (1.0 + std::exp(-double(g)));
            gSum += sg; gMin = std::min(gMin, sg); gMax = std::max(gMax, sg);
        }
        fprintf(stdout,
                "  [EVAL step %d | %.2fM tok] Val PPL: N=1: %.2f | N=2: %.2f | N=4: %.2f | N=8: %.2f  "
                "(sig(g) mean=%.3f [%.3f..%.3f])\n",
                stepNow, double(tokensSeen) / 1e6,
                ppls[0], ppls[1], ppls[2], ppls[3],
                gSum / double(model.D), gMin, gMax);
        if (!suiteShards.empty()) {
            fprintf(stdout, "  [SUITE step %d (N=1 -> N=4)]", stepNow);
            for (const auto &sh : suiteShards) {
                double l1 = 0.0, l4 = 0.0;
                int c1 = 0, c4 = 0;
                for (int bi = 0; bi < nValBatches; ++bi) {
                    if (!BtokDataset::getBatchFromShard(sh, bi, pcfg.batchSize, pcfg.seqLen, vx, vy)) break;
                    l1 += natMicrostepFwdBwd(m_gpu, model, ws, vx, vy, 1, pcfg.bpttSteps, 1.0f, 0.0f, false, true);
                    c1++;
                    l4 += natMicrostepFwdBwd(m_gpu, model, ws, vx, vy, 4, pcfg.bpttSteps, 1.0f, 0.0f, false, true);
                    c4++;
                }
                double p1 = c1 ? std::exp(std::min(20.0, l1 / c1)) : 0.0;
                double p4 = c4 ? std::exp(std::min(20.0, l4 / c4)) : 0.0;
                fprintf(stdout, " | %s: %.2f->%.2f", sh.tag.c_str(), p1, p4);
            }
            fprintf(stdout, "\n");
        }
        fflush(stdout);
        return ppls;
    };

    auto exportSymlinkFn = [&]() {
        if (!pcfg.exportSymlink) return;
        std::string linkDir = m_repoRoot + "/checkpoints";
        QDir().mkpath(QString::fromStdString(linkDir));
        std::string linkPath = linkDir + "/" + pcfg.runName;
        ::unlink(linkPath.c_str());
        if (::symlink(outDir.c_str(), linkPath.c_str()) != 0) {
            fprintf(stderr, "[pretrain] Warning: symlink %s -> %s failed\n", linkPath.c_str(), outDir.c_str());
        }
    };

    // Randomized depth sampler: 10% N=1, rest across 2..curMaxP (supports Toroidal Depth Curriculum!)
    auto sampleDepth = [&](bool forceMultiPass, int curMaxP) -> int {
        if (curMaxP <= 1) return 1;
        if (!forceMultiPass && (rng() % 100) < 10) return 1;
        return 2 + int(rng() % uint64_t(curMaxP - 1));
    };

    double emaLoss = 0.0;
    double lastValPpl1 = 0.0, lastValPpl4 = 0.0, lastValPpl8 = 0.0;
    auto tRun0 = std::chrono::steady_clock::now();
    auto tWin0 = tRun0;
    uint64_t winTokens = 0;

    std::vector<int32_t> bx, by;
    int endStep = (pcfg.stopStep > 0) ? std::min(pcfg.totalSteps, pcfg.stopStep) : pcfg.totalSteps;
    int lastDoneStep = startStep;
    bool savedLast = false;
    for (int step = startStep + 1; step <= endStep; ++step) {
        if (cancelFlag.load()) {
            fprintf(stdout, "\n[pretrain] Graceful stop requested — saving resumable checkpoint at step %d...\n", lastDoneStep);
            fflush(stdout);
            break;
        }

        double curProg = std::clamp(double(step) / double(curriculumDenom), 0.0, 1.0);
        double curW[5] = {};
        std::vector<double> schedW;
        int schedMaxP = 0;
        if (customSchedActive) {
            customSched.evalAt(curProg, schedW, schedMaxP);
        } else if (curriculumActive) {
            computeCurriculumWeights(curProg, curW);
        }
        int curMaxP = pcfg.maxPasses;
        if (pcfg.depthCurriculum && pcfg.maxPasses >= 2) {
            if (customSchedActive && schedMaxP > 0) {
                curMaxP = std::clamp(schedMaxP, 1, pcfg.maxPasses);
            } else if (curProg < 0.25) {
                curMaxP = std::min(2, pcfg.maxPasses);
            } else if (curProg < 0.60) {
                curMaxP = std::min(4, pcfg.maxPasses);
            } else {
                curMaxP = pcfg.maxPasses;
            }
        }

        for (auto &p : model.params) gpuMemsetZero(p.gradF32, p.numel * sizeof(float), m_gpu.stream);
        gpuMemsetZero(ws.dStepLossSum, sizeof(float), m_gpu.stream);

        int passSum = 0;
        for (int acc = 0; acc < pcfg.gradAccum; ++acc) {
            if (customSchedActive) {
                ds.sampleTrainBatchSchedule(pcfg.batchSize, pcfg.seqLen, schedW, rng, bx, by);
            } else if (curriculumActive) {
                ds.sampleTrainBatchCurriculum(pcfg.batchSize, pcfg.seqLen, curW, rng, bx, by);
            } else {
                ds.sampleTrainBatch(pcfg.batchSize, pcfg.seqLen, rng, bx, by);
            }
            bool runAux = (curMaxP >= 2 && pcfg.auxPass0Weight > 0.0f && (acc % auxEvery == 0));
            int activeP = sampleDepth(runAux, curMaxP);
            passSum += activeP;
            float mainW = (activeP >= 2 && pcfg.auxPass0Weight > 0.0f) ? (1.0f - pcfg.auxPass0Weight) : 1.0f;
            float auxW  = runAux ? (pcfg.auxPass0Weight * float(auxEvery)) : 0.0f;
            natMicrostepFwdBwd(m_gpu, model, ws, bx, by, activeP, pcfg.bpttSteps,
                               mainW, auxW, true, false, ws.dStepLossSum);
        }
        if (pcfg.gradAccum > 1) {
            float invA = 1.0f / float(pcfg.gradAccum);
            for (auto &p : model.params) kScaleInplaceF32(m_gpu.stream, p.gradF32, invA, int(p.numel));
        }

        // Single sync per step: read back global grad norm AND accumulated step loss together!
        gpuMemsetZero(ws.dGradNormSq, sizeof(float), m_gpu.stream);
        for (const auto &p : model.params) kGradNormSqF32(m_gpu.stream, p.gradF32, ws.dGradNormSq, int(p.numel));
        float gNormSq = 0.0f, stepLossSumF32 = 0.0f;
        gpuMemcpyD2H(&gNormSq, ws.dGradNormSq, sizeof(float), m_gpu.stream);
        gpuMemcpyD2H(&stepLossSumF32, ws.dStepLossSum, sizeof(float), m_gpu.stream);
        gpuSync(m_gpu.stream);
        double stepLoss = double(stepLossSumF32) / double(pcfg.gradAccum);
        float gNorm = std::sqrt(std::max(0.0f, gNormSq));
        float clipScale = (gNorm > pcfg.gradClip) ? (pcfg.gradClip / gNorm) : 1.0f;

        // Cosine LR with linear warmup
        float lr = pcfg.maxLr;
        if (step <= pcfg.warmupSteps) {
            lr = pcfg.maxLr * (float(step) / float(std::max(1, pcfg.warmupSteps)));
        } else {
            float prog = float(step - pcfg.warmupSteps) / float(std::max(1, pcfg.totalSteps - pcfg.warmupSteps));
            prog = std::clamp(prog, 0.0f, 1.0f);
            lr = pcfg.minLr + 0.5f * (pcfg.maxLr - pcfg.minLr) * (1.0f + std::cos(3.14159265f * prog));
        }
        float bc1 = 1.0f - std::pow(0.9f, float(step));
        float bc2 = 1.0f - std::pow(0.95f, float(step));
        float muonLr = lr * pcfg.muonLrMult;

        for (auto &p : model.params) {
            if (p.useMuon) {
                float wdDecay = p.weightDecay ? (lr * pcfg.weightDecay) : 0.0f;
                muonStepParam(m_gpu, ws, p, muonLr, wdDecay, clipScale, 0.95f);
            } else {
                float pLr = p.isGate ? (lr * 3.0f) : lr;
                float wd = p.weightDecay ? pcfg.weightDecay : 0.0f;
                kAdamWStepF32(m_gpu.stream, p.masterF32, p.paramBF16, p.gradF32, p.mState, p.vState,
                              int(p.numel), pLr, 0.9f, 0.95f, 1e-8f, wd, bc1, bc2, clipScale);
            }
        }
        // Only sync on log/eval/save steps so the next step pipelines straight onto the GPU!
        if (step == startStep + 1 || step % 10 == 0 || step == endStep) {
            gpuSync(m_gpu.stream);
        }

        tokensSeen += uint64_t(tokPerStep);
        winTokens += uint64_t(tokPerStep);
        emaLoss = (emaLoss == 0.0) ? stepLoss : (0.95 * emaLoss + 0.05 * stepLoss);
        lastDoneStep = step;
        savedLast = false;

        if (step == startStep + 1 || step % 10 == 0 || step == endStep) {
            auto now = std::chrono::steady_clock::now();
            double winSec = std::chrono::duration<double>(now - tWin0).count();
            double totSec = std::chrono::duration<double>(now - tRun0).count();
            double tps = double(winTokens) / std::max(0.01, winSec);
            fprintf(stdout,
                    "step %5d/%d | %.2fM tok | loss %.4f (ema %.4f) | avgN %.1f | gnorm %.3f | lr %.2e | %.0f tok/s | %.0fs\n",
                    step, pcfg.totalSteps, double(tokensSeen) / 1e6, stepLoss, emaLoss,
                    double(passSum) / double(pcfg.gradAccum), gNorm, lr, tps, totSec);
            if ((curriculumActive || pcfg.depthCurriculum) && (step == startStep + 1 || step % 100 == 0 || step == endStep)) {
                if (customSchedActive) {
                    fprintf(stdout, "  [CURR %.1f%%] maxN=%d |", 100.0 * curProg, curMaxP);
                    for (size_t t = 0; t < schedW.size(); ++t) {
                        fprintf(stdout, " A%zu=%.0f%%", t, 100.0 * schedW[t]);
                    }
                    fprintf(stdout, "\n");
                } else {
                    fprintf(stdout, "  [CURR %.1f%%] maxN=%d | T0=%.0f%% T1=%.0f%% T2=%.0f%% T3=%.0f%% T4=%.0f%%\n",
                            100.0 * curProg, curMaxP,
                            100.0 * curW[0], 100.0 * curW[1], 100.0 * curW[2], 100.0 * curW[3], 100.0 * curW[4]);
                }
            }
            fflush(stdout);
            if (step % 50 == 0) { tWin0 = now; winTokens = 0; }
        }

        if (pcfg.evalEvery > 0 && (step % pcfg.evalEvery == 0 || step == endStep)) {
            model.syncPhaseHost(m_gpu.stream);
            auto ppls = evalValMultiPass(step);
            lastValPpl1 = ppls[0]; lastValPpl4 = ppls[2]; lastValPpl8 = ppls[3];
        }

        if (pcfg.saveEvery > 0 && (step % pcfg.saveEvery == 0 || step == endStep)) {
            saveNatCheckpoint(outDir, model, pcfg, step, tokensSeen, rng(), m_gpu.stream, true);
            exportSymlinkFn();
            savedLast = true;
            fprintf(stdout, "  [CKPT] Saved resumable checkpoint to %s%s\n",
                    outDir.c_str(),
                    pcfg.exportSymlink ? (" (symlinked as local:" + pcfg.runName + ")").c_str() : "");
            fflush(stdout);
        }
    }
    if (!savedLast && lastDoneStep > startStep) {
        saveNatCheckpoint(outDir, model, pcfg, lastDoneStep, tokensSeen, rng(), m_gpu.stream, true);
        exportSymlinkFn();
        fprintf(stdout, "  [CKPT] Saved resumable checkpoint at step %d to %s\n", lastDoneStep, outDir.c_str());
        fflush(stdout);
    }

    for (auto &sh : suiteShards) closeSingleBtok(sh);
    double totSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tRun0).count();
    ws.freeAll();
    model.freeAll();

    res["ok"] = true;
    res["run_name"] = QString::fromStdString(pcfg.runName);
    res["out_dir"] = QString::fromStdString(outDir);
    res["tokens_seen"] = qint64(tokensSeen);
    res["elapsed_s"] = std::round(totSec * 10.0) / 10.0;
    res["ema_loss"] = std::round(emaLoss * 10000.0) / 10000.0;
    res["val_ppl_1"] = std::round(lastValPpl1 * 100.0) / 100.0;
    res["val_ppl_4"] = std::round(lastValPpl4 * 100.0) / 100.0;
    res["val_ppl_8"] = std::round(lastValPpl8 * 100.0) / 100.0;
    return res;
}

// ── Standalone Multi-Tier Validation Suite Evaluator (Easy/General/Math/Reasoning) ─

QJsonObject BraidEngine::evalToroidSuite(const std::string &ckptRev, const std::string &suiteDir,
                                         const std::vector<int> &passList, int batchSize, int seqLen, int numBatches) {
    QJsonObject res;
    std::string modelDir, err;
    if (!resolveModelDir(ckptRev, modelDir, &err, [this](const std::string &s) { emitLog(s); })) {
        res["ok"] = false;
        res["error"] = QString::fromStdString("Resolve failed: " + err);
        return res;
    }

    QFile cf(QString::fromStdString(modelDir + "/config.json"));
    if (!cf.open(QIODevice::ReadOnly)) {
        res["ok"] = false;
        res["error"] = "Missing config.json in " + QString::fromStdString(modelDir);
        return res;
    }
    QJsonObject cfg = QJsonDocument::fromJson(cf.readAll()).object();
    const int V     = cfg.value("vocab_size").toInt(49152);
    const int D     = cfg.value("hidden_size").toInt(1024);
    const int Hq    = cfg.value("num_attention_heads").toInt(8);
    const int Hkv   = cfg.value("num_kv_heads").toInt(4);
    const int Dh    = cfg.value("head_dim").toInt(128);
    const int FFN   = cfg.value("intermediate_size").toInt(3072);
    const int numL  = cfg.value("num_layers").toInt(10);
    const int preL  = cfg.value("torus_start").toInt(2);
    const int coreE = cfg.value("torus_end").toInt(8);
    const int coreL = std::max(1, coreE - preL);
    const int codaL = std::max(1, numL - coreE);
    const int pDim  = cfg.value("torus_phase_dim").toInt(16);

    SafeTensorsFile sf;
    if (!sf.open(modelDir + "/model.safetensors", &err)) {
        res["ok"] = false;
        res["error"] = QString::fromStdString("Failed opening model.safetensors: " + err);
        return res;
    }

    std::vector<MappedShard> buckets;
    QDir sqd(QString::fromStdString(suiteDir));
    for (const QString &fn : sqd.entryList({"val_*.btok"}, QDir::Files, QDir::Name)) {
        QString tag = fn.mid(4);
        if (tag.endsWith(".btok")) tag.chop(5);
        MappedShard ms;
        if (openSingleBtok(sqd.filePath(fn).toStdString(), tag.toStdString(), ms)) {
            buckets.push_back(ms);
        }
    }
    if (buckets.empty()) {
        res["ok"] = false;
        res["error"] = "No val_*.btok shards found in " + QString::fromStdString(suiteDir);
        return res;
    }

    std::lock_guard<std::mutex> lk(m_mutex);
    freeModelWeights();
    freeScratchAndCache();

    NatModel model;
    model.initRandom(V, D, Hq, Hkv, Dh, FFN, preL, coreL, codaL, pDim, 1, m_gpu.stream, false);
    model.ropeTheta = float(cfg.value("rope_theta").toDouble(500000.0));
    model.normEps   = float(cfg.value("norm_eps").toDouble(1e-5));
    int loadedCount = 0;
    for (auto &p : model.params) {
        const TensorMeta *tm = sf.meta(p.name);
        if (!tm) continue;
        const void *ptr = sf.dataPtr(p.name);
        if (tm->dtype == "F32") {
            gpuMemcpyH2D(p.masterF32, ptr, p.numel * sizeof(float), m_gpu.stream);
            if (p.paramBF16) kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));
        } else if (tm->dtype == "BF16") {
            if (p.paramBF16) gpuMemcpyH2D(p.paramBF16, ptr, p.numel * sizeof(uint16_t), m_gpu.stream);
            const auto *bf = static_cast<const uint16_t *>(ptr);
            std::vector<float> f32(p.numel);
            for (size_t i = 0; i < p.numel; ++i) f32[i] = bf16ToFloat(bf[i]);
            gpuMemcpyH2D(p.masterF32, f32.data(), p.numel * sizeof(float), m_gpu.stream);
        }
        loadedCount++;
    }
    gpuSync(m_gpu.stream);
    model.syncPhaseHost(m_gpu.stream);
    sf.close();

    PretrainWS ws;
    ws.alloc(m_gpu, model, batchSize, seqLen, 1, false);
    gpuSync(m_gpu.stream);

    fprintf(stdout, "\n=== TOROID v2 MULTI-TIER VALIDATION SUITE (%s | %d tensors | %d batches × %dx%d) ===\n",
            ckptRev.c_str(), loadedCount, numBatches, batchSize, seqLen);
    QJsonObject byBucket;
    std::vector<int32_t> vx, vy;
    for (const auto &sh : buckets) {
        QJsonObject bp;
        fprintf(stdout, "  %-12s :", sh.tag.c_str());
        for (int p : passList) {
            double lossSum = 0.0;
            int cnt = 0;
            for (int bi = 0; bi < numBatches; ++bi) {
                if (!BtokDataset::getBatchFromShard(sh, bi, batchSize, seqLen, vx, vy)) break;
                lossSum += natMicrostepFwdBwd(m_gpu, model, ws, vx, vy, p, 1, 1.0f, 0.0f, false, true);
                cnt++;
            }
            double ppl = cnt ? std::exp(std::min(20.0, lossSum / cnt)) : 0.0;
            bp[QString::number(p)] = std::round(ppl * 100.0) / 100.0;
            fprintf(stdout, "  N=%d: %6.2f", p, ppl);
        }
        fprintf(stdout, "\n");
        fflush(stdout);
        byBucket[QString::fromStdString(sh.tag)] = bp;
    }

    for (auto &sh : buckets) closeSingleBtok(sh);
    ws.freeAll();
    model.freeAll();

    res["ok"] = true;
    res["revision"] = QString::fromStdString(ckptRev);
    res["buckets"] = byBucket;
    return res;
}

// ── Native Platonic Representation Stability & Compositional Reasoning Probe ──

namespace {

// Exact Jacobi symmetric eigensolver for small [N x N] centered Gram matrices (returns descending eigenvalues)
static std::vector<double> symEigenvaluesJacobi(std::vector<double> A, int N) {
    for (int iter = 0; iter < 120 * N; ++iter) {
        int p = 0, q = 1;
        double maxOff = 0.0;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double v = std::fabs(A[i * N + j]);
                if (v > maxOff) { maxOff = v; p = i; q = j; }
            }
        }
        if (maxOff < 1e-12) break;
        double app = A[p * N + p], aqq = A[q * N + q], apq = A[p * N + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        for (int k = 0; k < N; ++k) {
            if (k == p || k == q) continue;
            double akp = A[k * N + p], akq = A[k * N + q];
            A[k * N + p] = A[p * N + k] = c * akp - s * akq;
            A[k * N + q] = A[q * N + k] = s * akp + c * akq;
        }
        A[p * N + p] = app - t * apq;
        A[q * N + q] = aqq + t * apq;
        A[p * N + q] = A[q * N + p] = 0.0;
    }
    std::vector<double> evals(N);
    for (int i = 0; i < N; ++i) evals[i] = std::max(0.0, A[i * N + i]);
    std::sort(evals.begin(), evals.end(), std::greater<double>());
    return evals;
}

static double vecCosine(const std::vector<float> &a, const std::vector<float> &b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return dot / std::sqrt(std::max(1e-18, na * nb));
}

} // namespace

QJsonObject BraidEngine::probePlatonicRepresentations(const std::string &ckptRev, const std::string &outJsonPath) {
    QJsonObject res;
    std::string err;
    if (!loadModel(ckptRev, &err)) {
        res["ok"] = false;
        res["error"] = QString::fromStdString("Load failed: " + err);
        return res;
    }

    // 20 Platonic anchor concepts across 4 macro-categories (5 each)
    static const char *kConcepts[20] = {
        // Cat 0: Physical / Nature
        "water", "light", "heat", "gravity", "orbit",
        // Cat 1: Mathematical / Formal
        "number", "ratio", "triangle", "symmetry", "proof",
        // Cat 2: Cognitive / Abstract
        "logic", "truth", "memory", "cause", "language",
        // Cat 3: Artistic / Harmonic
        "music", "rhythm", "harmony", "story", "voice"
    };
    static const char *kContexts[6] = {
        "Once upon a time, a curious child paused to think carefully about ",
        "In a clear textbook definition, the fundamental nature of ",
        "To formulate the exact mathematical equation describing ",
        "When the underlying cause shifts, the resulting interaction changes ",
        "Just as a river steadily shapes stone across centuries, so too does ",
        "Ancient Greek philosophers and modern scientists alike carefully studied "
    };

    const int nC = 20, nCtx = 6, D = m_cfg.hiddenSize;
    std::vector<int> passList = {1, 2, 4, 8};

    // Pre-tokenize all 120 concept-in-context prompts
    std::vector<std::vector<int32_t>> prompts(nC * nCtx);
    for (int c = 0; c < nC; ++c) {
        for (int k = 0; k < nCtx; ++k) {
            prompts[c * nCtx + k] = m_tok.encode(std::string(kContexts[k]) + kConcepts[c]);
        }
    }

    // Extract hidden representations at the final (concept) token for N=1,2,4,8
    // vecs[pIdx][c * nCtx + k] = vector<float>(D)
    std::vector<std::vector<std::vector<float>>> vecs(passList.size(),
        std::vector<std::vector<float>>(nC * nCtx, std::vector<float>(D, 0.0f)));

    int savedPasses = m_ctrl.loopPasses;
    ForwardOptions fo;
    fo.useStrands = false;
    fo.mergeMid = false;
    fo.useKvCache = false;
    ForwardOutput fOut;

    for (size_t pi = 0; pi < passList.size(); ++pi) {
        m_ctrl.loopPasses = passList[pi];
        for (int idx = 0; idx < nC * nCtx; ++idx) {
            const auto &ids = prompts[idx];
            int S = int(ids.size());
            if (S < 2) continue;
            if (!forward(ids, 1, S, {}, {}, fo, fOut)) continue;
            // Final token hidden state from hiddenLast [S * D]
            const float *hLast = fOut.hiddenLast.data() + size_t(S - 1) * D;
            vecs[pi][idx].assign(hLast, hLast + D);
        }
    }

    fprintf(stdout, "\n=== PLATONIC REPRESENTATION STABILITY PROBE (%s | D=%d | 20 concepts × 6 contexts) ===\n",
            ckptRev.c_str(), D);

    QJsonObject byPass;
    QJsonArray gramN1Arr, gramN4Arr;
    for (size_t pi = 0; pi < passList.size(); ++pi) {
        const auto &V = vecs[pi];
        // 1. Cross-Context Concept Stability S_concept
        double withinSum = 0.0, betweenSum = 0.0;
        int withinCnt = 0, betweenCnt = 0;
        for (int c = 0; c < nC; ++c) {
            for (int i = 0; i < nCtx; ++i) {
                for (int j = i + 1; j < nCtx; ++j) {
                    withinSum += vecCosine(V[c * nCtx + i], V[c * nCtx + j]);
                    withinCnt++;
                }
            }
        }
        for (int c1 = 0; c1 < nC; ++c1) {
            for (int c2 = c1 + 1; c2 < nC; ++c2) {
                // Compare matching and mismatched contexts across different concepts
                for (int i = 0; i < nCtx; ++i) {
                    int j = (i + 1) % nCtx;
                    betweenSum += vecCosine(V[c1 * nCtx + i], V[c2 * nCtx + j]);
                    betweenCnt++;
                }
            }
        }
        double withinCos  = withinSum / std::max(1, withinCnt);
        double betweenCos = betweenSum / std::max(1, betweenCnt);
        double stabRatio  = (withinCos - betweenCos) / std::max(1e-6, 1.0 - betweenCos);

        // 2. Concept Centroids [20 x D] -> Macro-Category Separation + Centered Gram + Spectral RankMe
        std::vector<std::vector<float>> cent(nC, std::vector<float>(D, 0.0f));
        std::vector<double> meanAll(D, 0.0);
        for (int c = 0; c < nC; ++c) {
            for (int k = 0; k < nCtx; ++k) {
                for (int d = 0; d < D; ++d) cent[c][d] += V[c * nCtx + k][d] / float(nCtx);
            }
            for (int d = 0; d < D; ++d) meanAll[d] += double(cent[c][d]) / double(nC);
        }
        double sameCat = 0.0, diffCat = 0.0;
        int sameCnt = 0, diffCnt = 0;
        for (int c1 = 0; c1 < nC; ++c1) {
            for (int c2 = c1 + 1; c2 < nC; ++c2) {
                double cs = vecCosine(cent[c1], cent[c2]);
                if ((c1 / 5) == (c2 / 5)) { sameCat += cs; sameCnt++; }
                else                      { diffCat += cs; diffCnt++; }
            }
        }
        double sameCatCos = sameCat / std::max(1, sameCnt);
        double diffCatCos = diffCat / std::max(1, diffCnt);
        double catSep = (sameCatCos - diffCatCos) / std::max(1e-6, 1.0 - diffCatCos);

        // Centered [20 x 20] Gram matrix G = H_c @ H_c^T
        std::vector<double> G(nC * nC, 0.0);
        for (int i = 0; i < nC; ++i) {
            for (int j = i; j < nC; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += (double(cent[i][d]) - meanAll[d]) * (double(cent[j][d]) - meanAll[d]);
                }
                G[i * nC + j] = G[j * nC + i] = dot;
            }
        }
        auto evals = symEigenvaluesJacobi(G, nC);
        double sumSig = 0.0, sumLam = 0.0;
        for (double ev : evals) { sumLam += ev; sumSig += std::sqrt(std::max(0.0, ev)); }
        double ent = 0.0;
        for (double ev : evals) {
            double p = std::sqrt(std::max(0.0, ev)) / std::max(1e-12, sumSig);
            if (p > 1e-12) ent -= p * std::log(p);
        }
        double rankMe = std::exp(ent);
        double top4E = 0.0, top8E = 0.0;
        for (int i = 0; i < std::min(4, nC); ++i) top4E += evals[i] / std::max(1e-12, sumLam);
        for (int i = 0; i < std::min(8, nC); ++i) top8E += evals[i] / std::max(1e-12, sumLam);

        if (passList[pi] == 1) {
            for (double v : G) gramN1Arr.append(std::round(v * 10000.0) / 10000.0);
        } else if (passList[pi] == 4) {
            for (double v : G) gramN4Arr.append(std::round(v * 10000.0) / 10000.0);
        }

        fprintf(stdout,
                "  N=%d | S_concept=%.4f (in=%.3f out=%.3f) | S_cat=%.4f | RankMe=%.2f (top4=%.1f%% top8=%.1f%%)\n",
                passList[pi], stabRatio, withinCos, betweenCos, catSep, rankMe, 100.0 * top4E, 100.0 * top8E);
        fflush(stdout);

        QJsonObject po;
        po["concept_stability"] = std::round(stabRatio * 10000.0) / 10000.0;
        po["within_cos"]        = std::round(withinCos * 10000.0) / 10000.0;
        po["between_cos"]       = std::round(betweenCos * 10000.0) / 10000.0;
        po["category_sep"]      = std::round(catSep * 10000.0) / 10000.0;
        po["rankme"]            = std::round(rankMe * 1000.0) / 1000.0;
        po["top4_energy"]       = std::round(top4E * 10000.0) / 10000.0;
        po["top8_energy"]       = std::round(top8E * 10000.0) / 10000.0;
        byPass[QString::number(passList[pi])] = po;
    }

    // 3. Toroidal Pass Contraction & Refinement Stability (N=1->2, 2->4, 4->8)
    auto stepMetrics = [&](size_t a, size_t b) {
        double relSum = 0.0, cosSum = 0.0;
        for (int idx = 0; idx < nC * nCtx; ++idx) {
            double d2 = 0.0, n2 = 0.0;
            for (int d = 0; d < D; ++d) {
                double df = double(vecs[b][idx][d]) - double(vecs[a][idx][d]);
                d2 += df * df;
                n2 += double(vecs[a][idx][d]) * double(vecs[a][idx][d]);
            }
            relSum += std::sqrt(d2 / std::max(1e-12, n2));
            cosSum += vecCosine(vecs[a][idx], vecs[b][idx]);
        }
        return std::make_pair(relSum / double(nC * nCtx), cosSum / double(nC * nCtx));
    };
    auto m12 = stepMetrics(0, 1), m24 = stepMetrics(1, 2), m48 = stepMetrics(2, 3), m14 = stepMetrics(0, 2);
    fprintf(stdout,
            "  Toroid Contraction : relStep(1->2)=%.4f  relStep(2->4)=%.4f  relStep(4->8)=%.4f  cos(1,4)=%.4f\n",
            m12.first, m24.first, m48.first, m14.second);

    // 4. Compositional Multi-Hop Concept Interaction Accuracy (60 synthetic 2-hop/3-hop binding + 20 analogies)
    struct CompItem { std::string prompt; int32_t goodTok; int32_t badTok; bool isMultiHop; };
    std::vector<CompItem> compItems;
    std::mt19937_64 prng(202607);
    static const char *kNms[]  = {"Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry"};
    static const char *kItms[] = {"lantern", "compass", "scroll", "chalice", "crystal", "astrolabe"};
    static const char *kPlcs[] = {"garden", "harbor", "library", "temple", "tower", "market"};
    static const char *kCols[] = {"red", "blue", "green", "gold", "white", "black"};
    for (int i = 0; i < 60; ++i) {
        int n0 = int(prng() % 8), n1 = (n0 + 1 + int(prng() % 7)) % 8;
        int it0 = int(prng() % 6), it1 = (it0 + 1 + int(prng() % 5)) % 6;
        int p0 = int(prng() % 6), p1 = (p0 + 1 + int(prng() % 5)) % 6;
        int c0 = int(prng() % 6), c1 = (c0 + 1 + int(prng() % 5)) % 6;
        bool ask0 = (i % 2 == 0);
        std::string txt;
        std::string ans, dist;
        if (i < 30) {
            // 2-hop binding: person -> item -> place
            txt = std::string("Facts: ") + kNms[n0] + " carries the " + kItms[it0] + ". " +
                  kNms[n1] + " carries the " + kItms[it1] + ". The " + kItms[it0] + " belongs in the " + kPlcs[p0] +
                  ". The " + kItms[it1] + " belongs in the " + kPlcs[p1] + ". Question: Where does " +
                  (ask0 ? kNms[n0] : kNms[n1]) + "'s item belong? Answer: the";
            ans = ask0 ? kPlcs[p0] : kPlcs[p1];
            dist = ask0 ? kPlcs[p1] : kPlcs[p0];
        } else {
            // 3-hop binding: person -> item -> place -> roof color
            txt = std::string("Deduction: ") + kNms[n0] + " owns the " + kItms[it0] + ". " +
                  kNms[n1] + " owns the " + kItms[it1] + ". The " + kItms[it0] + " is stored in the " + kPlcs[p0] +
                  ". The " + kItms[it1] + " is stored in the " + kPlcs[p1] + ". The " + kPlcs[p0] + " has a " + kCols[c0] +
                  " roof. The " + kPlcs[p1] + " has a " + kCols[c1] + " roof. Question: What roof color covers " +
                  (ask0 ? kNms[n0] : kNms[n1]) + "'s item? Answer:";
            ans = ask0 ? kCols[c0] : kCols[c1];
            dist = ask0 ? kCols[c1] : kCols[c0];
        }
        auto tG = m_tok.encode(" " + ans), tB = m_tok.encode(" " + dist);
        if (!tG.empty() && !tB.empty() && tG[0] != tB[0]) compItems.push_back({txt, tG[0], tB[0], true});
    }
    // 20 conceptual analogy / world-law interaction items
    static const char *kAnalogy[20][3] = {
        {"Hot is to cold as light is to", "dark", "bright"},
        {"Water is to liquid as ice is to", "solid", "gas"},
        {"Sun is to day as moon is to", "night", "morning"},
        {"Bird is to sky as fish is to", "water", "land"},
        {"Eye is to see as ear is to", "hear", "speak"},
        {"Triangle is to three as square is to", "four", "two"},
        {"King is to queen as prince is to", "princess", "knight"},
        {"Fire is to heat as snow is to", "cold", "warm"},
        {"Pen is to write as knife is to", "cut", "paint"},
        {"Seed is to tree as egg is to", "bird", "stone"},
        {"Winter is to cold as summer is to", "hot", "wet"},
        {"North is to south as east is to", "west", "north"},
        {"Cause is to effect as question is to", "answer", "problem"},
        {"Music is to ear as painting is to", "eye", "hand"},
        {"Fast is to slow as heavy is to", "light", "hard"},
        {"Book is to read as song is to", "sing", "write"},
        {"Earth orbits the sun and the moon orbits the", "earth", "mars"},
        {"If Alice is taller than Bob and Bob is taller than Clara, the shortest is", "Clara", "Alice"},
        {"If all squares are rectangles and a shape is a square, it must be a", "rectangle", "circle"},
        {"Adding two even numbers always gives a number that is", "even", "odd"},
    };
    for (int i = 0; i < 20; ++i) {
        auto tG = m_tok.encode(std::string(" ") + kAnalogy[i][1]);
        auto tB = m_tok.encode(std::string(" ") + kAnalogy[i][2]);
        if (!tG.empty() && !tB.empty() && tG[0] != tB[0]) compItems.push_back({kAnalogy[i][0], tG[0], tB[0], false});
    }

    QJsonObject compByPass;
    for (int p : passList) {
        m_ctrl.loopPasses = p;
        int mhOk = 0, mhTot = 0, anOk = 0, anTot = 0;
        double mhMargin = 0.0, anMargin = 0.0;
        for (const auto &ci : compItems) {
            auto ids = m_tok.encode(ci.prompt);
            if (!forward(ids, 1, int(ids.size()), {}, {}, fo, fOut)) continue;
            float mg = fOut.logitsLast[ci.goodTok] - fOut.logitsLast[ci.badTok];
            if (ci.isMultiHop) { mhTot++; if (mg > 0.0f) mhOk++; mhMargin += mg; }
            else               { anTot++; if (mg > 0.0f) anOk++; anMargin += mg; }
        }
        double mhAcc = 100.0 * mhOk / std::max(1, mhTot);
        double anAcc = 100.0 * anOk / std::max(1, anTot);
        fprintf(stdout, "  Compositional N=%d | MultiHop=%.1f%% (margin=%+.2f) | Analogy/World=%.1f%% (margin=%+.2f)\n",
                p, mhAcc, mhMargin / std::max(1, mhTot), anAcc, anMargin / std::max(1, anTot));
        fflush(stdout);
        QJsonObject co;
        co["multihop_acc"]    = std::round(mhAcc * 10.0) / 10.0;
        co["multihop_margin"] = std::round((mhMargin / std::max(1, mhTot)) * 1000.0) / 1000.0;
        co["analogy_acc"]     = std::round(anAcc * 10.0) / 10.0;
        co["analogy_margin"]  = std::round((anMargin / std::max(1, anTot)) * 1000.0) / 1000.0;
        compByPass[QString::number(p)] = co;
    }

    m_ctrl.loopPasses = savedPasses;

    QJsonObject contr;
    contr["rel_step_1_2"] = std::round(m12.first * 10000.0) / 10000.0;
    contr["rel_step_2_4"] = std::round(m24.first * 10000.0) / 10000.0;
    contr["rel_step_4_8"] = std::round(m48.first * 10000.0) / 10000.0;
    contr["cos_1_4"]      = std::round(m14.second * 10000.0) / 10000.0;
    contr["cos_4_8"]      = std::round(m48.second * 10000.0) / 10000.0;

    res["ok"] = true;
    res["revision"] = QString::fromStdString(ckptRev);
    res["hidden_size"] = D;
    res["by_pass"] = byPass;
    res["contraction"] = contr;
    res["compositional"] = compByPass;
    res["gram_n1"] = gramN1Arr;
    res["gram_n4"] = gramN4Arr;

    if (!outJsonPath.empty()) {
        QFile of(QString::fromStdString(outJsonPath));
        if (of.open(QIODevice::WriteOnly)) {
            of.write(QJsonDocument(res).toJson(QJsonDocument::Indented));
        }
    }
    return res;
}

// ── Exhaustive Pretrain Kernel & Full-Model Finite-Difference GradCheck ───────

bool BraidEngine::verifyPretrainGradients() {
    std::lock_guard<std::mutex> lk(m_mutex);
    fprintf(stdout, "\n=== BRAID FROM-SCRATCH TOROID v2 PRETRAIN GRADIENT VERIFICATION ===\n");
    bool allPass = true;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto randBF16 = [&](int n, float stdv = 0.5f) {
        std::vector<uint16_t> v(n);
        for (int i = 0; i < n; ++i) v[i] = floatToBf16(nd(rng) * (stdv / 0.5f));
        return v;
    };
    auto randF32 = [&](int n, float stdv = 0.5f) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) v[i] = nd(rng) * (stdv / 0.5f);
        return v;
    };
    auto report = [&](const char *name, double a, double num, double tol) {
        double denom = std::max({1e-6, std::fabs(a), std::fabs(num)});
        double rel = std::fabs(a - num) / denom;
        bool ok = (rel <= tol) && (a * num > 0.0 || std::fabs(a) < 1e-6);
        if (!ok) allPass = false;
        fprintf(stdout, "  [%s] %-32s analytic=%+11.5f  numeric=%+11.5f  relErr=%.4f\n",
                ok ? "PASS" : "FAIL", name, a, num, rel);
        fflush(stdout);
    };

    // 1. Tiled Flash GQA Forward + Backward (dQ, dK, dV) for Dh = 128 AND S = 37 (non-multiple of 16!)
    {
        const int B = 2, S = 37, Hq = 4, Hkv = 2, Dh = 128;
        auto hQ = randBF16(B * S * Hq * Dh), hK = randBF16(B * S * Hkv * Dh), hV = randBF16(B * S * Hkv * Dh);
        auto hW = randBF16(B * S * Hq * Dh);
        uint16_t *dQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dV = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        uint16_t *dO = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dW = static_cast<uint16_t *>(gpuAlloc(hW.size() * 2));
        uint16_t *dGQ = static_cast<uint16_t *>(gpuAlloc(hQ.size() * 2));
        uint16_t *dGK = static_cast<uint16_t *>(gpuAlloc(hK.size() * 2));
        uint16_t *dGV = static_cast<uint16_t *>(gpuAlloc(hV.size() * 2));
        float *dLse = static_cast<float *>(gpuAlloc(B * S * Hq * 4));
        float *dDr  = static_cast<float *>(gpuAlloc(B * S * Hq * 4));
        gpuMemcpyH2D(dQ, hQ.data(), hQ.size() * 2, nullptr);
        gpuMemcpyH2D(dK, hK.data(), hK.size() * 2, nullptr);
        gpuMemcpyH2D(dV, hV.data(), hV.size() * 2, nullptr);
        gpuMemcpyH2D(dW, hW.data(), hW.size() * 2, nullptr);

        kFlashGqaFwdBF16(m_gpu.stream, dQ, dK, dV, dO, dLse, B, S, Hq, Hkv, Dh);
        kFlashGqaBwdBF16(m_gpu.stream, dQ, dK, dV, dO, dW, dLse, dGQ, dGK, dGV, dDr, B, S, Hq, Hkv, Dh);
        std::vector<uint16_t> hGQ(hQ.size()), hGK(hK.size()), hGV(hV.size());
        gpuMemcpyD2H(hGQ.data(), dGQ, hQ.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(hGK.data(), dGK, hK.size() * 2, m_gpu.stream);
        gpuMemcpyD2H(hGV.data(), dGV, hV.size() * 2, m_gpu.stream);
        gpuSync(m_gpu.stream);

        auto chk = [&](const char *lbl, int which) {
            auto mkUnit = [&](const std::vector<uint16_t> &g) {
                std::vector<float> u(g.size());
                double n2 = 0.0;
                for (uint16_t x : g) { float f = bf16ToFloat(x); n2 += double(f) * f; }
                double inv = 1.0 / std::sqrt(std::max(1e-12, n2));
                for (size_t i = 0; i < g.size(); ++i) u[i] = float(double(bf16ToFloat(g[i])) * inv);
                return u;
            };
            std::vector<float> uQ(hQ.size(), 0.0f), uK(hK.size(), 0.0f), uV(hV.size(), 0.0f);
            double dotA = 0.0;
            if (which == 0) { uQ = mkUnit(hGQ); for (size_t i = 0; i < hQ.size(); ++i) dotA += double(bf16ToFloat(hGQ[i])) * uQ[i]; }
            else if (which == 1) { uK = mkUnit(hGK); for (size_t i = 0; i < hK.size(); ++i) dotA += double(bf16ToFloat(hGK[i])) * uK[i]; }
            else { uV = mkUnit(hGV); for (size_t i = 0; i < hV.size(); ++i) dotA += double(bf16ToFloat(hGV[i])) * uV[i]; }
            float eps = 1.0f;
            auto ev = [&](float sgn) {
                std::vector<uint16_t> pQ(hQ.size()), pK(hK.size()), pV(hV.size()), ho(hQ.size());
                for (size_t i = 0; i < hQ.size(); ++i) pQ[i] = floatToBf16(bf16ToFloat(hQ[i]) + sgn * eps * uQ[i]);
                for (size_t i = 0; i < hK.size(); ++i) {
                    pK[i] = floatToBf16(bf16ToFloat(hK[i]) + sgn * eps * uK[i]);
                    pV[i] = floatToBf16(bf16ToFloat(hV[i]) + sgn * eps * uV[i]);
                }
                gpuMemcpyH2D(dQ, pQ.data(), pQ.size() * 2, nullptr);
                gpuMemcpyH2D(dK, pK.data(), pK.size() * 2, nullptr);
                gpuMemcpyH2D(dV, pV.data(), pV.size() * 2, nullptr);
                kFlashGqaFwdBF16(m_gpu.stream, dQ, dK, dV, dO, nullptr, B, S, Hq, Hkv, Dh);
                gpuMemcpyD2H(ho.data(), dO, ho.size() * 2, m_gpu.stream);
                gpuSync(m_gpu.stream);
                double l = 0.0;
                for (size_t i = 0; i < ho.size(); ++i) l += double(bf16ToFloat(ho[i])) * double(bf16ToFloat(hW[i]));
                return l;
            };
            report(lbl, dotA, (ev(+1.0f) - ev(-1.0f)) / (2.0 * eps), 0.03);
        };
        chk("kFlashGqaBwd(dQ, Dh=128, S=37)", 0);
        chk("kFlashGqaBwd(dK, Dh=128, S=37)", 1);
        chk("kFlashGqaBwd(dV, Dh=128, S=37)", 2);
        gpuFree(dQ); gpuFree(dK); gpuFree(dV); gpuFree(dO); gpuFree(dW);
        gpuFree(dGQ); gpuFree(dGK); gpuFree(dGV); gpuFree(dLse); gpuFree(dDr);
    }

    // 2. Anchored Input-Injection Bridge (kTorusInjectBwdBF16)
    {
        const int N = 16, D = 128;
        auto hH = randBF16(N * D), hX = randBF16(N * D), hBH = randBF16(D), hBX = randBF16(D), hBW = randBF16(D);
        auto hPV = randF32(D, 0.2f), hDY = randF32(N * D, 0.5f);
        uint16_t *dH = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        uint16_t *dX = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        uint16_t *dBH = static_cast<uint16_t *>(gpuAlloc(D * 2));
        uint16_t *dBX = static_cast<uint16_t *>(gpuAlloc(D * 2));
        uint16_t *dBW = static_cast<uint16_t *>(gpuAlloc(D * 2));
        uint16_t *dO  = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        float *dPV = static_cast<float *>(gpuAlloc(D * 4));
        float *dDY = static_cast<float *>(gpuAlloc(N * D * 4));
        float *gH = static_cast<float *>(gpuAlloc(N * D * 4));
        float *gX = static_cast<float *>(gpuAlloc(N * D * 4));
        float *gBH = static_cast<float *>(gpuAlloc(D * 4));
        float *gBX = static_cast<float *>(gpuAlloc(D * 4));
        float *gBW = static_cast<float *>(gpuAlloc(D * 4));
        float *gPV = static_cast<float *>(gpuAlloc(D * 4));
        gpuMemcpyH2D(dH, hH.data(), N * D * 2, nullptr);
        gpuMemcpyH2D(dX, hX.data(), N * D * 2, nullptr);
        gpuMemcpyH2D(dBH, hBH.data(), D * 2, nullptr);
        gpuMemcpyH2D(dBX, hBX.data(), D * 2, nullptr);
        gpuMemcpyH2D(dBW, hBW.data(), D * 2, nullptr);
        gpuMemcpyH2D(dPV, hPV.data(), D * 4, nullptr);
        gpuMemcpyH2D(dDY, hDY.data(), N * D * 4, nullptr);
        gpuMemsetZero(gH, N * D * 4, m_gpu.stream); gpuMemsetZero(gX, N * D * 4, m_gpu.stream);
        gpuMemsetZero(gBH, D * 4, m_gpu.stream); gpuMemsetZero(gBX, D * 4, m_gpu.stream);
        gpuMemsetZero(gBW, D * 4, m_gpu.stream); gpuMemsetZero(gPV, D * 4, m_gpu.stream);

        kTorusInjectBwdBF16(m_gpu.stream, dH, dX, dBH, dBX, dBW, dDY, gH, gX, gBH, gBX, gBW, gPV, N, D, 1e-5f);
        std::vector<float> vGH(N * D), vGX(N * D), vGBH(D), vGBX(D), vGBW(D), vGPV(D);
        gpuMemcpyD2H(vGH.data(), gH, N * D * 4, m_gpu.stream);
        gpuMemcpyD2H(vGX.data(), gX, N * D * 4, m_gpu.stream);
        gpuMemcpyD2H(vGBH.data(), gBH, D * 4, m_gpu.stream);
        gpuMemcpyD2H(vGBX.data(), gBX, D * 4, m_gpu.stream);
        gpuMemcpyD2H(vGBW.data(), gBW, D * 4, m_gpu.stream);
        gpuMemcpyD2H(vGPV.data(), gPV, D * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);

        double n2 = 0.0;
        for (float v : vGH) n2 += double(v) * v;
        for (float v : vGX) n2 += double(v) * v;
        for (float v : vGBH) n2 += double(v) * v;
        for (float v : vGBX) n2 += double(v) * v;
        for (float v : vGBW) n2 += double(v) * v;
        for (float v : vGPV) n2 += double(v) * v;
        double inv = 1.0 / std::sqrt(std::max(1e-12, n2));
        double dotA = std::sqrt(n2);
        float eps = 0.35f;
        auto ev = [&](float sgn) {
            std::vector<uint16_t> pH(N * D), pX(N * D), pBH(D), pBX(D), pBW(D), ho(N * D);
            std::vector<float> pPV(D);
            for (int i = 0; i < N * D; ++i) {
                pH[i] = floatToBf16(bf16ToFloat(hH[i]) + sgn * eps * float(vGH[i] * inv));
                pX[i] = floatToBf16(bf16ToFloat(hX[i]) + sgn * eps * float(vGX[i] * inv));
            }
            for (int i = 0; i < D; ++i) {
                pBH[i] = floatToBf16(bf16ToFloat(hBH[i]) + sgn * eps * float(vGBH[i] * inv));
                pBX[i] = floatToBf16(bf16ToFloat(hBX[i]) + sgn * eps * float(vGBX[i] * inv));
                pBW[i] = floatToBf16(bf16ToFloat(hBW[i]) + sgn * eps * float(vGBW[i] * inv));
                pPV[i] = hPV[i] + sgn * eps * float(vGPV[i] * inv);
            }
            gpuMemcpyH2D(dH, pH.data(), N * D * 2, nullptr); gpuMemcpyH2D(dX, pX.data(), N * D * 2, nullptr);
            gpuMemcpyH2D(dBH, pBH.data(), D * 2, nullptr);   gpuMemcpyH2D(dBX, pBX.data(), D * 2, nullptr);
            gpuMemcpyH2D(dBW, pBW.data(), D * 2, nullptr);   gpuMemcpyH2D(dPV, pPV.data(), D * 4, nullptr);
            kTorusInjectBF16(m_gpu.stream, dH, dX, dBH, dBX, dBW, dPV, dO, N, D, 1e-5f);
            gpuMemcpyD2H(ho.data(), dO, N * D * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double l = 0.0;
            for (int i = 0; i < N * D; ++i) l += double(bf16ToFloat(ho[i])) * double(hDY[i]);
            return l;
        };
        report("kTorusInjectBwdBF16 (all 6)", dotA, (ev(+1.0f) - ev(-1.0f)) / (2.0 * eps), 0.03);
        gpuFree(dH); gpuFree(dX); gpuFree(dBH); gpuFree(dBX); gpuFree(dBW); gpuFree(dO);
        gpuFree(dPV); gpuFree(dDY); gpuFree(gH); gpuFree(gX); gpuFree(gBH); gpuFree(gBX); gpuFree(gBW); gpuFree(gPV);
    }

    // 3. Per-Channel Contractive Leaky Blend (kLeakyBlendPerChanBwdBF16)
    {
        const int N = 24, D = 128;
        auto hP = randBF16(N * D), hT = randBF16(N * D);
        auto hA = randF32(D, 0.15f);
        for (float &v : hA) v = std::clamp(0.35f + v, 0.05f, 0.95f);
        auto hDY = randF32(N * D, 0.5f);
        uint16_t *dP = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        uint16_t *dT = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        uint16_t *dO = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        uint16_t *dGT = static_cast<uint16_t *>(gpuAlloc(N * D * 2));
        float *dA = static_cast<float *>(gpuAlloc(D * 4));
        float *dDY = static_cast<float *>(gpuAlloc(N * D * 4));
        float *gP = static_cast<float *>(gpuAlloc(N * D * 4));
        float *gA = static_cast<float *>(gpuAlloc(D * 4));
        gpuMemcpyH2D(dP, hP.data(), N * D * 2, nullptr); gpuMemcpyH2D(dT, hT.data(), N * D * 2, nullptr);
        gpuMemcpyH2D(dA, hA.data(), D * 4, nullptr);     gpuMemcpyH2D(dDY, hDY.data(), N * D * 4, nullptr);
        gpuMemsetZero(gP, N * D * 4, m_gpu.stream); gpuMemsetZero(gA, D * 4, m_gpu.stream);
        kLeakyBlendPerChanBwdBF16(m_gpu.stream, dP, dT, dDY, dA, gP, dGT, gA, N, D);
        std::vector<float> vGP(N * D), vGA(D);
        std::vector<uint16_t> vGT(N * D);
        gpuMemcpyD2H(vGP.data(), gP, N * D * 4, m_gpu.stream);
        gpuMemcpyD2H(vGT.data(), dGT, N * D * 2, m_gpu.stream);
        gpuMemcpyD2H(vGA.data(), gA, D * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);
        double n2 = 0.0;
        for (float v : vGP) n2 += double(v) * v;
        for (uint16_t x : vGT) { float v = bf16ToFloat(x); n2 += double(v) * v; }
        for (float v : vGA) n2 += double(v) * v;
        double inv = 1.0 / std::sqrt(std::max(1e-12, n2));
        double dotA = std::sqrt(n2);
        float eps = 0.4f;
        auto ev = [&](float sgn) {
            std::vector<uint16_t> pP(N * D), pT(N * D), ho(N * D);
            std::vector<float> pA(D);
            for (int i = 0; i < N * D; ++i) {
                pP[i] = floatToBf16(bf16ToFloat(hP[i]) + sgn * eps * float(vGP[i] * inv));
                pT[i] = floatToBf16(bf16ToFloat(hT[i]) + sgn * eps * float(bf16ToFloat(vGT[i]) * inv));
            }
            for (int i = 0; i < D; ++i) pA[i] = hA[i] + sgn * eps * float(vGA[i] * inv);
            gpuMemcpyH2D(dP, pP.data(), N * D * 2, nullptr);
            gpuMemcpyH2D(dT, pT.data(), N * D * 2, nullptr);
            gpuMemcpyH2D(dA, pA.data(), D * 4, nullptr);
            kLeakyBlendPerChanBF16(m_gpu.stream, dP, dT, dA, dO, N, D);
            gpuMemcpyD2H(ho.data(), dO, N * D * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double l = 0.0;
            for (int i = 0; i < N * D; ++i) l += double(bf16ToFloat(ho[i])) * double(hDY[i]);
            return l;
        };
        report("kLeakyBlendPerChanBwdBF16", dotA, (ev(+1.0f) - ev(-1.0f)) / (2.0 * eps), 0.03);
        gpuFree(dP); gpuFree(dT); gpuFree(dO); gpuFree(dGT); gpuFree(dA); gpuFree(dDY); gpuFree(gP); gpuFree(gA);
    }

    // 3b. Standalone QK-Norm + RoPE Full Backward (dQ, dK, dQNormW, dKNormW)
    {
        const int B = 2, S = 17, Hq = 4, Hkv = 2, Dh = 128;
        const int nQ = B * S * Hq * Dh, nK = B * S * Hkv * Dh;
        auto hQ = randBF16(nQ, 0.6f), hK = randBF16(nK, 0.6f);
        auto hQW = randBF16(Dh, 0.3f), hKW = randBF16(Dh, 0.3f);
        for (int i = 0; i < Dh; ++i) {
            hQW[i] = floatToBf16(1.0f + bf16ToFloat(hQW[i]));
            hKW[i] = floatToBf16(1.0f + bf16ToFloat(hKW[i]));
        }
        auto hDQO = randBF16(nQ, 0.5f), hDKO = randBF16(nK, 0.5f);

        uint16_t *dQ = static_cast<uint16_t *>(gpuAlloc(nQ * 2));
        uint16_t *dK = static_cast<uint16_t *>(gpuAlloc(nK * 2));
        uint16_t *dQW = static_cast<uint16_t *>(gpuAlloc(Dh * 2));
        uint16_t *dKW = static_cast<uint16_t *>(gpuAlloc(Dh * 2));
        uint16_t *dDQ = static_cast<uint16_t *>(gpuAlloc(nQ * 2));
        uint16_t *dDK = static_cast<uint16_t *>(gpuAlloc(nK * 2));
        float *gQW = static_cast<float *>(gpuAlloc(Dh * 4));
        float *gKW = static_cast<float *>(gpuAlloc(Dh * 4));
        gpuMemcpyH2D(dQ, hQ.data(), nQ * 2, nullptr);
        gpuMemcpyH2D(dK, hK.data(), nK * 2, nullptr);
        gpuMemcpyH2D(dQW, hQW.data(), Dh * 2, nullptr);
        gpuMemcpyH2D(dKW, hKW.data(), Dh * 2, nullptr);
        gpuMemcpyH2D(dDQ, hDQO.data(), nQ * 2, nullptr);
        gpuMemcpyH2D(dDK, hDKO.data(), nK * 2, nullptr);
        gpuMemsetZero(gQW, Dh * 4, m_gpu.stream);
        gpuMemsetZero(gKW, Dh * 4, m_gpu.stream);

        kQkNormRopeBwdFullBF16(m_gpu.stream, dQ, dK, dQW, dKW, dDQ, dDK, gQW, gKW,
                               nullptr, 0, B, S, Hq, Hkv, Dh, 1e-5f, 10000.0f);
        std::vector<uint16_t> vGQ(nQ), vGK(nK);
        std::vector<float> vGQW(Dh), vGKW(Dh);
        gpuMemcpyD2H(vGQ.data(), dDQ, nQ * 2, m_gpu.stream);
        gpuMemcpyD2H(vGK.data(), dDK, nK * 2, m_gpu.stream);
        gpuMemcpyD2H(vGQW.data(), gQW, Dh * 4, m_gpu.stream);
        gpuMemcpyD2H(vGKW.data(), gKW, Dh * 4, m_gpu.stream);
        gpuSync(m_gpu.stream);

        double n2 = 0.0;
        for (uint16_t x : vGQ) { float v = bf16ToFloat(x); n2 += double(v) * v; }
        for (uint16_t x : vGK) { float v = bf16ToFloat(x); n2 += double(v) * v; }
        for (float v : vGQW) n2 += double(v) * v;
        for (float v : vGKW) n2 += double(v) * v;
        double inv = 1.0 / std::sqrt(std::max(1e-12, n2));
        float eps = 0.4f;
        auto ev = [&](float sgn, std::vector<float> &rQ, std::vector<float> &rK,
                      std::vector<float> &rQW, std::vector<float> &rKW) {
            std::vector<uint16_t> pQ(nQ), pK(nK), pQW(Dh), pKW(Dh);
            rQ.resize(nQ); rK.resize(nK); rQW.resize(Dh); rKW.resize(Dh);
            for (int i = 0; i < nQ; ++i) {
                pQ[i] = floatToBf16(bf16ToFloat(hQ[i]) + sgn * eps * float(bf16ToFloat(vGQ[i]) * inv));
                rQ[i] = bf16ToFloat(pQ[i]);
            }
            for (int i = 0; i < nK; ++i) {
                pK[i] = floatToBf16(bf16ToFloat(hK[i]) + sgn * eps * float(bf16ToFloat(vGK[i]) * inv));
                rK[i] = bf16ToFloat(pK[i]);
            }
            for (int i = 0; i < Dh; ++i) {
                pQW[i] = floatToBf16(bf16ToFloat(hQW[i]) + sgn * eps * float(vGQW[i] * inv));
                pKW[i] = floatToBf16(bf16ToFloat(hKW[i]) + sgn * eps * float(vGKW[i] * inv));
                rQW[i] = bf16ToFloat(pQW[i]);
                rKW[i] = bf16ToFloat(pKW[i]);
            }
            gpuMemcpyH2D(dQ, pQ.data(), nQ * 2, nullptr);
            gpuMemcpyH2D(dK, pK.data(), nK * 2, nullptr);
            gpuMemcpyH2D(dQW, pQW.data(), Dh * 2, nullptr);
            gpuMemcpyH2D(dKW, pKW.data(), Dh * 2, nullptr);
            kQkNormRopeBF16(m_gpu.stream, dQ, dK, dQW, dKW, nullptr, 0, B, S, Hq, Hkv, Dh, 1e-5f, 10000.0f);
            std::vector<uint16_t> oQ(nQ), oK(nK);
            gpuMemcpyD2H(oQ.data(), dQ, nQ * 2, m_gpu.stream);
            gpuMemcpyD2H(oK.data(), dK, nK * 2, m_gpu.stream);
            gpuSync(m_gpu.stream);
            double l = 0.0;
            for (int i = 0; i < nQ; ++i) l += double(bf16ToFloat(oQ[i])) * double(bf16ToFloat(hDQO[i]));
            for (int i = 0; i < nK; ++i) l += double(bf16ToFloat(oK[i])) * double(bf16ToFloat(hDKO[i]));
            return l;
        };
        std::vector<float> rQp, rKp, rQWp, rKWp, rQm, rKm, rQWm, rKWm;
        double lP = ev(+1.0f, rQp, rKp, rQWp, rKWp);
        double lM = ev(-1.0f, rQm, rKm, rQWm, rKWm);
        double ad = 0.0;
        for (int i = 0; i < nQ; ++i) ad += double(bf16ToFloat(vGQ[i])) * double(rQp[i] - rQm[i]);
        for (int i = 0; i < nK; ++i) ad += double(bf16ToFloat(vGK[i])) * double(rKp[i] - rKm[i]);
        for (int i = 0; i < Dh; ++i) ad += double(vGQW[i]) * double(rQWp[i] - rQWm[i]);
        for (int i = 0; i < Dh; ++i) ad += double(vGKW[i]) * double(rKWp[i] - rKWm[i]);
        report("kQkNormRopeBwdFull (all 4)", ad / (2.0 * eps), (lP - lM) / (2.0 * eps), 0.03);
        gpuFree(dQ); gpuFree(dK); gpuFree(dQW); gpuFree(dKW);
        gpuFree(dDQ); gpuFree(dDK); gpuFree(gQW); gpuFree(gKW);
    }

    // 4. End-to-End Miniature From-Scratch Toroid v2 Model (2+3×N+2, N=3, auxPass0=0.20, ActCache=ON + Muon)
    {
        NatModel m;
        m.initRandom(256, 256, 4, 2, 64, 512, 2, 3, 2, 8, 777, m_gpu.stream, true);
        // Non-zero phase_proj & gate_phase so every single path is active!
        {
            auto pp = randF32(int(m.params[m.phaseProjIdx].numel), 0.05f);
            gpuMemcpyH2D(m.params[m.phaseProjIdx].masterF32, pp.data(), pp.size() * 4, nullptr);
            kF32ToBF16(m_gpu.stream, m.params[m.phaseProjIdx].masterF32, m.params[m.phaseProjIdx].paramBF16, int(pp.size()));
            auto gp = randF32(int(m.params[m.gatePhaseIdx].numel), 0.15f);
            gpuMemcpyH2D(m.params[m.gatePhaseIdx].masterF32, gp.data(), gp.size() * 4, nullptr);
            gpuSync(m_gpu.stream);
        }
        PretrainWS ws;
        ws.alloc(m_gpu, m, 2, 32, 3, true);
        std::vector<int32_t> xIds(64), yIds(64);
        for (int i = 0; i < 64; ++i) { xIds[i] = int32_t(rng() % 256); yIds[i] = int32_t(rng() % 256); }

        for (auto &p : m.params) gpuMemsetZero(p.gradF32, p.numel * sizeof(float), m_gpu.stream);
        double loss0 = natMicrostepFwdBwd(m_gpu, m, ws, xIds, yIds, 3, 3, 0.80f, 0.20f, true, true);
        fprintf(stdout, "  --- End-to-End Native Toroid v2 [2+3×3+2, D=256, aux=0.20, ActCache=%s, loss=%.5f] ---\n",
                ws.useActCache ? "ON" : "OFF", loss0);

        std::vector<std::string> targets = {
            "embed_tokens.weight",
            "norm.weight",
            "layers.0.attn.q_norm.weight",
            "layers.0.attn.o_proj.weight",
            "layers.0.ffn.down_proj.weight",
            "layers.2.attn.q_proj.weight",
            "layers.2.attn.k_norm.weight",
            "layers.2.attn.o_proj.weight",
            "layers.4.ffn.down_proj.weight",
            "layers.6.attn.o_proj.weight",
            "torus.nat.beta_h",
            "torus.nat.beta_x",
            "torus.nat.bridge_w",
            "torus.nat.phase_proj",
            "torus.nat.gate_base",
            "torus.nat.gate_phase"
        };
        for (const auto &nm : targets) {
            int pi = -1;
            for (int j = 0; j < int(m.params.size()); ++j) if (m.params[j].name == nm) { pi = j; break; }
            if (pi < 0) continue;
            auto &p = m.params[pi];
            std::vector<float> orig(p.numel), grad(p.numel);
            gpuMemcpyD2H(orig.data(), p.masterF32, p.numel * 4, m_gpu.stream);
            gpuMemcpyD2H(grad.data(), p.gradF32, p.numel * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);

            double n2 = 0.0;
            for (float v : grad) n2 += double(v) * v;
            double gNorm = std::sqrt(n2);
            std::vector<float> dir(p.numel, 0.0f);
            if (gNorm > 1e-12) for (size_t j = 0; j < p.numel; ++j) dir[j] = float(double(grad[j]) / gNorm);
            float eps = (gNorm > 1e-5) ? std::clamp(float(0.035 / gNorm), 0.012f, 0.80f) : 0.20f;

            std::vector<float> realizedP(p.numel), realizedM(p.numel);
            auto ev = [&](float sgn, std::vector<float> &realized) {
                std::vector<float> pert(p.numel);
                for (size_t j = 0; j < p.numel; ++j) pert[j] = orig[j] + sgn * eps * dir[j];
                gpuMemcpyH2D(p.masterF32, pert.data(), p.numel * 4, nullptr);
                if (p.paramBF16) {
                    kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));
                    for (size_t j = 0; j < p.numel; ++j) realized[j] = bf16ToFloat(floatToBf16(pert[j]));
                } else {
                    realized = pert;
                }
                return natMicrostepFwdBwd(m_gpu, m, ws, xIds, yIds, 3, 3, 0.80f, 0.20f, false, true);
            };
            double lP = ev(+1.0f, realizedP), lM = ev(-1.0f, realizedM);
            gpuMemcpyH2D(p.masterF32, orig.data(), p.numel * 4, nullptr);
            if (p.paramBF16) kF32ToBF16(m_gpu.stream, p.masterF32, p.paramBF16, int(p.numel));

            double analyticDelta = 0.0;
            for (size_t j = 0; j < p.numel; ++j) analyticDelta += double(grad[j]) * double(realizedP[j] - realizedM[j]);
            double tol = (std::fabs(analyticDelta) < 0.01) ? 0.07 : 0.04;
            report(nm.c_str(), analyticDelta / (2.0 * eps), (lP - lM) / (2.0 * eps), tol);
        }

        // 5. Muon 5-step BF16 Newton-Schulz Orthogonality Check (both wide [256, 512] and tall [512, 256])
        for (int tid : {m.layers[0].downProj, m.layers[0].gateProj}) {
            auto &p = m.params[tid];
            int rows = int(p.shape[0]), cols = int(p.shape[1]);
            auto gHost = randF32(rows * cols, 0.5f);
            std::vector<float> zeroW(rows * cols, 0.0f);
            gpuMemcpyH2D(p.masterF32, zeroW.data(), rows * cols * 4, nullptr);
            gpuMemcpyH2D(p.mState,    zeroW.data(), rows * cols * 4, nullptr);
            gpuMemcpyH2D(p.gradF32,   gHost.data(), rows * cols * 4, nullptr);
            // Step with lr = 1.0 / (0.2 * sqrt(max(rows, cols))) so -masterF32 == exact orthogonal O!
            float lrUnit = 1.0f / (0.2f * std::sqrt(float(std::max(rows, cols))));
            muonStepParam(m_gpu, ws, p, lrUnit, 0.0f, 1.0f, 0.0f);
            std::vector<float> oHost(rows * cols);
            gpuMemcpyD2H(oHost.data(), p.masterF32, rows * cols * 4, m_gpu.stream);
            gpuSync(m_gpu.stream);
            // Check Frobenius norm of O (for 5-step quintic NS, singular values lie in ~[0.7, 1.15],
            // so ||O||_F / sqrt(min(rows, cols)) should be close to 0.90..1.05 and off-diag Gram near 0!)
            int r = std::min(rows, cols);
            double diagMean = 0.0, offSq = 0.0;
            for (int i = 0; i < r; ++i) {
                for (int j = 0; j < r; ++j) {
                    double dot = 0.0;
                    if (rows <= cols) {
                        for (int k = 0; k < cols; ++k) dot += double(oHost[i * cols + k]) * double(oHost[j * cols + k]);
                    } else {
                        for (int k = 0; k < rows; ++k) dot += double(oHost[k * cols + i]) * double(oHost[k * cols + j]);
                    }
                    if (i == j) diagMean += dot;
                    else offSq += dot * dot;
                }
            }
            diagMean /= double(r);
            double offRms = std::sqrt(offSq / double(r * (r - 1)));
            bool ok = (diagMean > 0.70 && diagMean < 1.15 && offRms < 0.06);
            if (!ok) allPass = false;
            fprintf(stdout, "  [%s] Muon NS-5 [%dx%d]             gramDiag=%.4f  offDiagRms=%.4f\n",
                    ok ? "PASS" : "FAIL", rows, cols, diagMean, offRms);
            fflush(stdout);
        }

        ws.freeAll();
        m.freeAll();
    }

    fprintf(stdout, "=== PRETRAIN GRADIENT VERIFICATION: %s ===\n\n", allPass ? "ALL PASSED" : "FAILURES DETECTED");
    fflush(stdout);
    return allPass;
}

} // namespace braid
