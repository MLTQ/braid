#include "braid_engine.h"

#include <QDir>
#include <QEventLoop>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QStandardPaths>
#include <QUrl>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

namespace braid {

namespace {

static std::string homeDir() {
    const char *h = std::getenv("HOME");
    return h ? std::string(h) : std::string("/tmp");
}

static std::vector<std::string> defaultAliases(const std::string &rev, int k) {
    if (k == 5 && rev == "main") return {"Atlas", "Lyra", "Corvus", "Wren", "Nova"};
    if (k == 4) return {"Atlas", "Lyra", "Corvus", "Wren"};
    static const char *pool[] = {"Atlas", "Lyra", "Corvus", "Wren", "Nova", "Vesper", "Orion", "Caelum", "Sable", "Lumen"};
    std::vector<std::string> out;
    for (int i = 0; i < k; ++i) {
        if (i < 10) out.push_back(pool[i]);
        else out.push_back("Self-" + std::to_string(i));
    }
    return out;
}

static bool downloadFileHttps(const std::string &url, const std::string &destPath,
                              std::string *err, std::function<void(const std::string &)> logCb) {
    QFileInfo fi(QString::fromStdString(destPath));
    QDir().mkpath(fi.absolutePath());
    std::string tmpPath = destPath + ".part";

    if (logCb) logCb("Downloading " + url + " ...");

    QNetworkAccessManager nam;
    QNetworkRequest req(QUrl(QString::fromStdString(url)));
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::NoLessSafeRedirectPolicy);
    req.setRawHeader("User-Agent", "Braid/2.0-CUDA");

    QNetworkReply *reply = nam.get(req);
    QFile outFile(QString::fromStdString(tmpPath));
    if (!outFile.open(QIODevice::WriteOnly)) {
        if (err) *err = "Cannot create " + tmpPath;
        reply->abort();
        reply->deleteLater();
        return false;
    }

    int lastPct = -10;
    QObject::connect(reply, &QNetworkReply::readyRead, [&]() {
        outFile.write(reply->readAll());
    });
    QObject::connect(reply, &QNetworkReply::downloadProgress, [&](qint64 rec, qint64 tot) {
        if (tot > 0 && logCb) {
            int pct = int((rec * 100) / tot);
            if (pct >= lastPct + 10) {
                lastPct = pct;
                logCb("  " + fi.fileName().toStdString() + ": " + std::to_string(pct) + "% (" +
                      std::to_string(rec / (1024 * 1024)) + "/" + std::to_string(tot / (1024 * 1024)) + " MB)");
            }
        }
    });

    QEventLoop loop;
    QObject::connect(reply, &QNetworkReply::finished, &loop, &QEventLoop::quit);
    loop.exec();

    outFile.write(reply->readAll());
    outFile.close();

    bool ok = (reply->error() == QNetworkReply::NoError);
    if (!ok) {
        if (err) *err = "HTTP download failed (" + url + "): " + reply->errorString().toStdString();
        QFile::remove(QString::fromStdString(tmpPath));
    } else {
        QFile::remove(QString::fromStdString(destPath));
        QFile::rename(QString::fromStdString(tmpPath), QString::fromStdString(destPath));
    }
    reply->deleteLater();
    return ok;
}

static uint16_t *uploadTensorBF16(const SafeTensorsFile &st, const std::string &key,
                                  GpuContext &gpu, size_t expectedElems = 0) {
    const TensorMeta *m = st.meta(key);
    if (!m) return nullptr;
    const void *src = st.dataPtr(key);
    if (!src) return nullptr;
    size_t n = size_t(m->numel());
    if (expectedElems > 0 && n != expectedElems) {
        fprintf(stderr, "[braid] Shape mismatch for %s: got %zu, expected %zu\n", key.c_str(), n, expectedElems);
    }
    uint16_t *dst = static_cast<uint16_t *>(gpuAlloc(n * sizeof(uint16_t)));
    if (m->dtype == "BF16") {
        gpuMemcpyH2D(dst, src, n * sizeof(uint16_t), gpu.stream);
    } else if (m->dtype == "F32") {
        std::vector<uint16_t> tmp(n);
        const float *fp = static_cast<const float *>(src);
        for (size_t i = 0; i < n; ++i) tmp[i] = floatToBf16(fp[i]);
        gpuMemcpyH2D(dst, tmp.data(), n * sizeof(uint16_t), gpu.stream);
    } else {
        gpuMemsetZero(dst, n * sizeof(uint16_t), gpu.stream);
    }
    return dst;
}

static uint16_t *uploadConcatBF16(const SafeTensorsFile &st, const std::string &baseKey,
                                  const std::string &growKey, GpuContext &gpu) {
    const TensorMeta *mb = st.meta(baseKey);
    if (!mb) return nullptr;
    const TensorMeta *mg = st.meta(growKey);
    size_t nb = size_t(mb->numel());
    size_t ng = mg ? size_t(mg->numel()) : 0;
    std::vector<uint16_t> buf(nb + ng);

    auto copyPart = [](const SafeTensorsFile &f, const TensorMeta *m, uint16_t *out) {
        const void *p = f.dataPtr(m->name);
        size_t n = size_t(m->numel());
        if (m->dtype == "BF16") {
            std::memcpy(out, p, n * sizeof(uint16_t));
        } else if (m->dtype == "F32") {
            const float *fp = static_cast<const float *>(p);
            for (size_t i = 0; i < n; ++i) out[i] = floatToBf16(fp[i]);
        }
    };

    copyPart(st, mb, buf.data());
    if (mg) copyPart(st, mg, buf.data() + nb);

    uint16_t *dst = static_cast<uint16_t *>(gpuAlloc(buf.size() * sizeof(uint16_t)));
    gpuMemcpyH2D(dst, buf.data(), buf.size() * sizeof(uint16_t), gpu.stream);
    return dst;
}

static float readScalar(const SafeTensorsFile &st, const std::string &key, float defVal = 0.0f) {
    const TensorMeta *m = st.meta(key);
    if (!m) return defVal;
    const void *p = st.dataPtr(key);
    if (!p) return defVal;
    if (m->dtype == "BF16") return bf16ToFloat(*static_cast<const uint16_t *>(p));
    if (m->dtype == "F32") return *static_cast<const float *>(p);
    return defVal;
}

static uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float randUniform01(uint64_t &state) {
    return float((splitmix64(state) >> 11) * (1.0 / 9007199254740992.0));
}

} // namespace

// ── Lifecycle ─────────────────────────────────────────────────────────────────

BraidEngine::BraidEngine() = default;

BraidEngine::~BraidEngine() {
    shutdown();
}

void BraidEngine::emitLog(const std::string &msg) {
    if (m_logCb) m_logCb(msg);
}

bool BraidEngine::init(const std::string &repoRoot, int preferredGpu, std::string *err) {
    m_repoRoot = repoRoot;
    if (!gpuInit(m_gpu, preferredGpu, err)) {
        return false;
    }
    emitLog("CUDA initialized on GPU " + std::to_string(m_gpu.deviceId) + ": " + m_gpu.deviceName +
            " (" + std::to_string(m_gpu.freeMemBytes / (1024 * 1024)) + " / " +
            std::to_string(m_gpu.totalMemBytes / (1024 * 1024)) + " MiB free)");

    std::string tokPath;
    if (!resolveTokenizerPath(tokPath, err, [this](const std::string &s) { emitLog(s); })) {
        return false;
    }
    if (!m_tok.load(tokPath, err)) {
        return false;
    }
    emitLog("Loaded native SmolLM2 BPE tokenizer (" + std::to_string(m_tok.vocabSize()) + " tokens)");
    return true;
}

void BraidEngine::shutdown() {
    std::lock_guard<std::mutex> lk(m_mutex);
    freeModelWeights();
    freeScratchAndCache();
    for (auto &kv : m_dAffectBias) gpuFree(kv.second);
    m_dAffectBias.clear();
    gpuFree(m_dEgvCombined);
    m_dEgvCombined = nullptr;
    gpuFree(m_dHearMat);
    m_dHearMat = nullptr;
    gpuFree(m_dValScaleMat);
    m_dValScaleMat = nullptr;
    gpuShutdown(m_gpu);
    m_loaded = false;
}

void BraidEngine::freeModelWeights() {
    gpuFree(m_embedW); m_embedW = nullptr;
    gpuFree(m_finalNormW); m_finalNormW = nullptr;
    gpuFree(m_finalResQw); m_finalResQw = nullptr;
    gpuFree(m_finalResWU); m_finalResWU = nullptr;
    gpuFree(m_finalResSigma); m_finalResSigma = nullptr;
    gpuFree(m_energyU); m_energyU = nullptr;
    gpuFree(m_strandEmbed); m_strandEmbed = nullptr;

    for (auto &l : m_layers) {
        gpuFree(l.attnNorm); gpuFree(l.ffnNorm);
        gpuFree(l.qProj); gpuFree(l.kProj); gpuFree(l.vProj); gpuFree(l.oProj);
        gpuFree(l.qNorm); gpuFree(l.kNorm);
        gpuFree(l.gateProj); gpuFree(l.upProj); gpuFree(l.downProj);
        gpuFree(l.attnResQw); gpuFree(l.attnResWU); gpuFree(l.attnResSigma);
        gpuFree(l.mlpResQw); gpuFree(l.mlpResWU); gpuFree(l.mlpResSigma);
        gpuFree(l.dO.A); gpuFree(l.dO.B);
        gpuFree(l.dGate.A); gpuFree(l.dGate.B);
        gpuFree(l.dUp.A); gpuFree(l.dUp.B);
        gpuFree(l.dDown.A); gpuFree(l.dDown.B);
    }
    m_layers.clear();

    for (auto &kv : m_links) {
        auto &w = kv.second;
        gpuFree(w.qNorm); gpuFree(w.kvNorm);
        gpuFree(w.qProj); gpuFree(w.kProj); gpuFree(w.vProj); gpuFree(w.oProj);
        gpuFree(w.gateW); gpuFree(w.gateB);
        gpuFree(w.nullK); gpuFree(w.trunkK); gpuFree(w.srcK);
    }
    m_links.clear();

    gpuFree(m_merge.upW); m_merge.upW = nullptr;
    gpuFree(m_merge.downW); m_merge.downW = nullptr;
    m_merge.present = false;

    gpuFree(m_torus.passEmbed); m_torus.passEmbed = nullptr;
    gpuFree(m_torus.passGate); m_torus.passGate = nullptr;
    gpuFree(m_torus.bridgeNorm); m_torus.bridgeNorm = nullptr;
    gpuFree(m_torus.outA); m_torus.outA = nullptr;
    gpuFree(m_torus.outB); m_torus.outB = nullptr;
    for (auto &kv : m_torus.layerDeltas) {
        gpuFree(kv.second.oA); gpuFree(kv.second.oB);
        gpuFree(kv.second.downA); gpuFree(kv.second.downB);
    }
    m_torus.layerDeltas.clear();
    m_torus.passGateHost.clear();
    m_torus.present = false;
    m_torus.maxPasses = 1;

    m_loaded = false;
}

void BraidEngine::freeScratchAndCache() {
    gpuFree(m_dIds); m_dIds = nullptr;
    gpuFree(m_dTicks); m_dTicks = nullptr;
    for (int i = 0; i < 8; ++i) {
        gpuFree(m_dCommitted[i]); m_dCommitted[i] = nullptr;
        gpuFree(m_dSavedCommitted[i]); m_dSavedCommitted[i] = nullptr;
    }
    gpuFree(m_dTorusPrevPartial); m_dTorusPrevPartial = nullptr;
    gpuFree(m_dTorusEntry); m_dTorusEntry = nullptr;
    gpuFree(m_dTorusReentry); m_dTorusReentry = nullptr;
    gpuFree(m_dTorusMerged); m_dTorusMerged = nullptr;
    gpuFree(m_dTorusDeltaTmp); m_dTorusDeltaTmp = nullptr;
    gpuFree(m_dDefaultPassGate); m_dDefaultPassGate = nullptr;
    gpuFree(m_dPartial); m_dPartial = nullptr;
    gpuFree(m_dPartial2); m_dPartial2 = nullptr;
    gpuFree(m_dH); m_dH = nullptr;
    gpuFree(m_dNorm); m_dNorm = nullptr;
    gpuFree(m_dQ); m_dQ = nullptr;
    gpuFree(m_dK); m_dK = nullptr;
    gpuFree(m_dV); m_dV = nullptr;
    gpuFree(m_dAttnOut); m_dAttnOut = nullptr;
    gpuFree(m_dProjOut); m_dProjOut = nullptr;
    gpuFree(m_dGate); m_dGate = nullptr;
    gpuFree(m_dUp); m_dUp = nullptr;
    gpuFree(m_dDeltaTmp); m_dDeltaTmp = nullptr;
    gpuFree(m_dStateSum); m_dStateSum = nullptr;
    gpuFree(m_dLinkQ); m_dLinkQ = nullptr;
    gpuFree(m_dLinkK); m_dLinkK = nullptr;
    gpuFree(m_dLinkV); m_dLinkV = nullptr;
    gpuFree(m_dLinkHk); m_dLinkHk = nullptr;
    gpuFree(m_dLinkKin); m_dLinkKin = nullptr;
    gpuFree(m_dLinkOut); m_dLinkOut = nullptr;
    gpuFree(m_dLinkMass); m_dLinkMass = nullptr;
    gpuFree(m_dMergeZ); m_dMergeZ = nullptr;
    gpuFree(m_dMergeMid); m_dMergeMid = nullptr;
    gpuFree(m_dMergeLogits); m_dMergeLogits = nullptr;
    gpuFree(m_dMergeUpSubset); m_dMergeUpSubset = nullptr;
    gpuFree(m_dMergeDownSubset); m_dMergeDownSubset = nullptr;
    gpuFree(m_dPresentIdx); m_dPresentIdx = nullptr;
    gpuFree(m_dMergeW); m_dMergeW = nullptr;
    gpuFree(m_dLogits); m_dLogits = nullptr;
    m_scratchMaxB = 0;
    m_scratchMaxS = 0;

    for (auto *p : m_kvK) gpuFree(p);
    for (auto *p : m_kvV) gpuFree(p);
    m_kvK.clear();
    m_kvV.clear();
    for (auto &mp : m_linkKvK) for (auto &kv : mp) gpuFree(kv.second);
    for (auto &mp : m_linkKvV) for (auto &kv : mp) gpuFree(kv.second);
    m_linkKvK.clear();
    m_linkKvV.clear();
    gpuFree(m_dLinkTicksCache); m_dLinkTicksCache = nullptr;
    gpuFree(m_dLinkValidCache); m_dLinkValidCache = nullptr;
    m_kvMaxB = 0;
    m_kvMaxSeq = 0;
    m_kvMaxPasses = 0;
}

// ── HF Cache & Local Checkpoint Resolution ────────────────────────────────────

bool BraidEngine::resolveTokenizerPath(std::string &outPath, std::string *err,
                                       std::function<void(const std::string &)> logCb) {
    // 1. Check HF hub cache for SmolLM2-135M
    std::string hubBase = homeDir() + "/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M";
    QFile refFile(QString::fromStdString(hubBase + "/refs/main"));
    if (refFile.open(QIODevice::ReadOnly)) {
        std::string hash = QString::fromUtf8(refFile.readAll()).trimmed().toStdString();
        std::string cand = hubBase + "/snapshots/" + hash + "/tokenizer.json";
        if (QFileInfo::exists(QString::fromStdString(cand))) {
            outPath = cand;
            return true;
        }
    }
    // Check any snapshot dir
    QDir snaps(QString::fromStdString(hubBase + "/snapshots"));
    for (const QString &d : snaps.entryList(QDir::Dirs | QDir::NoDotAndDotDot)) {
        std::string cand = snaps.filePath(d + "/tokenizer.json").toStdString();
        if (QFileInfo::exists(QString::fromStdString(cand))) {
            outPath = cand;
            return true;
        }
    }
    // 2. Check Braid local cache
    std::string localTok = m_repoRoot + "/tokenizer.json";
    if (QFileInfo::exists(QString::fromStdString(localTok))) {
        outPath = localTok;
        return true;
    }
    // 3. Download from HuggingFace directly via HTTPS
    std::string dlPath = hubBase + "/snapshots/main/tokenizer.json";
    if (!downloadFileHttps("https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/tokenizer.json",
                           dlPath, err, logCb)) {
        return false;
    }
    outPath = dlPath;
    return true;
}

bool BraidEngine::resolveModelDir(const std::string &rev, std::string &outDir, std::string *err,
                                  std::function<void(const std::string &)> logCb) {
    // 1. Direct local path or local:<name>
    if (rev.rfind("local:", 0) == 0) {
        std::string name = rev.substr(6);
        std::string dir = m_repoRoot + "/checkpoints/" + name;
        if (QFileInfo::exists(QString::fromStdString(dir + "/model.safetensors"))) {
            outDir = dir;
            return true;
        }
        if (err) *err = "Local checkpoint not found: " + dir;
        return false;
    }
    if (QFileInfo::exists(QString::fromStdString(rev + "/model.safetensors"))) {
        outDir = rev;
        return true;
    }
    std::string ckptCand = m_repoRoot + "/checkpoints/" + rev;
    if (QFileInfo::exists(QString::fromStdString(ckptCand + "/model.safetensors"))) {
        outDir = ckptCand;
        return true;
    }

    // 2. HF local hub cache
    std::string hubBase = homeDir() + "/.cache/huggingface/hub/models--LuxiaSL--kotodama-strands-500m";
    QFile refFile(QString::fromStdString(hubBase + "/refs/" + rev));
    if (refFile.open(QIODevice::ReadOnly)) {
        std::string hash = QString::fromUtf8(refFile.readAll()).trimmed().toStdString();
        std::string snap = hubBase + "/snapshots/" + hash;
        if (QFileInfo::exists(QString::fromStdString(snap + "/model.safetensors"))) {
            outDir = snap;
            return true;
        }
    }
    std::string snapRev = hubBase + "/snapshots/" + rev;
    if (QFileInfo::exists(QString::fromStdString(snapRev + "/model.safetensors"))) {
        outDir = snapRev;
        return true;
    }

    // 3. Auto-download from HuggingFace HTTPS directly into HF cache
    std::string baseUrl = "https://huggingface.co/LuxiaSL/kotodama-strands-500m/resolve/" + rev;
    if (!downloadFileHttps(baseUrl + "/config.json", snapRev + "/config.json", err, logCb)) return false;
    if (!downloadFileHttps(baseUrl + "/model.safetensors", snapRev + "/model.safetensors", err, logCb)) return false;
    outDir = snapRev;
    return true;
}

QJsonArray BraidEngine::listAvailableModels() const {
    QJsonArray out;
    auto addEntry = [&](const QString &id, const QString &label, const QString &kind, int k, const QString &role) {
        QJsonObject o;
        o["id"] = id;
        o["label"] = label;
        o["kind"] = kind;
        o["strand_k"] = k;
        o["role"] = role;
        out.append(o);
    };
    addEntry("main", "main (5S grown)", "hf", 5, "shared");
    addEntry("shared", "shared (4S)", "hf", 4, "shared");
    addEntry("private", "private (4S)", "hf", 4, "private");
    addEntry("trunk", "trunk (4S)", "hf", 4, "trunk");
    addEntry("ctrl", "ctrl (4S)", "hf", 4, "ctrl");

    QDir ckptDir(QString::fromStdString(m_repoRoot + "/checkpoints"));
    if (ckptDir.exists()) {
        for (const QString &name : ckptDir.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            QString cfgPath = ckptDir.filePath(name + "/config.json");
            QString stPath = ckptDir.filePath(name + "/model.safetensors");
            if (!QFileInfo::exists(cfgPath) || !QFileInfo::exists(stPath)) continue;
            int k = 0;
            QString role = "local";
            QFile cf(cfgPath);
            if (cf.open(QIODevice::ReadOnly)) {
                QJsonObject c = QJsonDocument::fromJson(cf.readAll()).object();
                k = c["strand_k"].toInt();
            }
            QFile mf(ckptDir.filePath(name + "/braid_meta.json"));
            if (mf.open(QIODevice::ReadOnly)) {
                QJsonObject m = QJsonDocument::fromJson(mf.readAll()).object();
                if (!m["role"].toString().isEmpty()) role = m["role"].toString();
                else if (m["strands"].isArray() && !m["strands"].toArray().isEmpty()) {
                    role = m["strands"].toArray().first().toObject()["role"].toString("local");
                }
            }
            QString tag = role.startsWith("priv") ? "PRIV" : (role.startsWith("char") ? "CHAR" : "SHR");
            addEntry("local:" + name, name + " (" + QString::number(k) + "S " + tag + ")", "local", k, role);
        }
    }
    return out;
}

// ── Model Loader ──────────────────────────────────────────────────────────────

bool BraidEngine::loadModel(const std::string &revisionOrLocal, std::string *err,
                            std::function<void(const std::string &)> logCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    auto t0 = std::chrono::steady_clock::now();

    std::string dir;
    if (!resolveModelDir(revisionOrLocal, dir, err, logCb)) {
        return false;
    }

    QFile cfgFile(QString::fromStdString(dir + "/config.json"));
    if (!cfgFile.open(QIODevice::ReadOnly)) {
        if (err) *err = "Cannot read " + dir + "/config.json";
        return false;
    }
    QJsonObject cj = QJsonDocument::fromJson(cfgFile.readAll()).object();

    SafeTensorsFile st;
    if (!st.open(dir + "/model.safetensors", err)) {
        return false;
    }

    freeModelWeights();
    freeScratchAndCache();
    m_affectLoaded = false;
    m_affectActive = false;
    m_egvLoaded = false;
    m_egvActive = false;

    m_cfg = ModelConfig{};
    m_cfg.rawJson = cj;
    m_cfg.hiddenSize = cj.value("hidden_size").toInt(1024);
    m_cfg.numLayers = cj.value("num_layers").toInt(40);
    m_cfg.numHeads = cj.value("num_attention_heads").toInt(8);
    m_cfg.numKvHeads = cj.value("num_kv_heads").toInt(4);
    m_cfg.headDim = cj.value("head_dim").toInt(128);
    m_cfg.intermediateSize = cj.value("intermediate_size").toInt(2816);
    m_cfg.vocabSize = cj.value("vocab_size").toInt(49152);
    m_cfg.maxPos = cj.value("max_position_embeddings").toInt(4096);
    m_cfg.ropeTheta = float(cj.value("rope_theta").toDouble(500000.0));
    m_cfg.normEps = float(cj.value("norm_eps").toDouble(1e-5));
    m_cfg.qkNorm = cj.value("qk_norm").toBool(true);
    m_cfg.tieEmbeddings = cj.value("tie_word_embeddings").toBool(true);
    m_cfg.attnRes = cj.value("attn_res").toBool(true);
    m_cfg.energySteps = cj.value("attn_res_energy_steps").toInt(2);
    m_cfg.energyRank = cj.value("attn_res_energy_rank").toInt(32);
    m_cfg.strandK = cj.value("strand_k").toInt(0);
    m_cfg.strandKGrown = cj.value("strand_k_grown").toInt(0);
    m_cfg.strandBandStart = cj.value("strand_band_start").toInt(0);
    m_cfg.strandMergeLayer = cj.value("strand_merge_layer").toInt(0);
    m_cfg.strandDeltaRank = cj.value("strand_delta_rank").toInt(96);
    m_cfg.strandLinkPartners = cj.value("strand_link_partners").toString("all").toStdString();
    m_cfg.strandBandEmbedScale = cj.value("strand_band_embed_scale").toString("abs").toStdString();
    m_cfg.strandTeam = cj.value("strand_team").toBool(true);

    // Toroidal config (backwards-compatible defaults)
    m_cfg.torusMode = cj.value("torus_mode").toString("none").toStdString();
    m_cfg.torusPasses = std::clamp(cj.value("torus_passes").toInt(1), 1, 12);
    m_cfg.torusStart = cj.value("torus_start").toInt(m_cfg.torusMode == "torus" ? m_cfg.strandBandStart : 18);
    m_cfg.torusEnd = cj.value("torus_end").toInt(m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : 30);
    m_cfg.torusDeltaRank = cj.value("torus_delta_rank").toInt(32);
    m_cfg.torusEulerScale = cj.value("torus_euler_scale").toBool(false);

    m_cfg.attnResBoundaries.clear();
    for (const QJsonValue &v : cj.value("attn_res_boundaries").toArray()) {
        m_cfg.attnResBoundaries.push_back(v.toInt());
    }
    if (m_cfg.attnResBoundaries.empty()) m_cfg.attnResBoundaries = {0, 4, 10, 18, 30, 36};

    m_cfg.strandLinkLayers.clear();
    for (const QJsonValue &v : cj.value("strand_link_layers").toArray()) {
        m_cfg.strandLinkLayers.push_back(v.toInt());
    }

    const int D = m_cfg.hiddenSize;
    const int rEnergy = m_cfg.energyRank;
    const int K = m_cfg.strandK;

    // Upload global tensors
    m_embedW = uploadTensorBF16(st, "embed_tokens.weight", m_gpu);
    m_finalNormW = uploadTensorBF16(st, "norm.weight", m_gpu);
    m_energyU = uploadTensorBF16(st, "attn_res_energy_U", m_gpu);

    // Precompute final routing terms
    {
        uint16_t *qTmp = uploadTensorBF16(st, "final_res_query", m_gpu);
        uint16_t *nTmp = uploadTensorBF16(st, "final_res_norm.weight", m_gpu);
        m_finalResSigma = uploadTensorBF16(st, "final_res_energy_sigma", m_gpu);
        if (qTmp && nTmp) {
            m_finalResQw = static_cast<uint16_t *>(gpuAlloc(D * sizeof(uint16_t)));
            m_finalResWU = m_energyU ? static_cast<uint16_t *>(gpuAlloc(size_t(D) * rEnergy * sizeof(uint16_t))) : nullptr;
            kPrecomputeRouteTermsBF16(m_gpu.stream, qTmp, nTmp, m_energyU, m_finalResQw, m_finalResWU, D, rEnergy);
            gpuSync(m_gpu.stream);
        }
        gpuFree(qTmp);
        gpuFree(nTmp);
    }

    if (K > 0) {
        m_strandEmbed = uploadConcatBF16(st, "strand_embed", "strand_embed_grow", m_gpu);
    }

    // Upload 40 transformer layers + precompute AttnRes terms + StrandDeltas
    m_layers.resize(m_cfg.numLayers);
    for (int i = 0; i < m_cfg.numLayers; ++i) {
        auto &L = m_layers[i];
        std::string p = "layers." + std::to_string(i) + ".";
        L.attnNorm = uploadTensorBF16(st, p + "attn_norm.weight", m_gpu);
        L.ffnNorm = uploadTensorBF16(st, p + "ffn_norm.weight", m_gpu);
        L.qProj = uploadTensorBF16(st, p + "attn.q_proj.weight", m_gpu);
        L.kProj = uploadTensorBF16(st, p + "attn.k_proj.weight", m_gpu);
        L.vProj = uploadTensorBF16(st, p + "attn.v_proj.weight", m_gpu);
        L.oProj = uploadTensorBF16(st, p + "attn.o_proj.weight", m_gpu);
        L.qNorm = uploadTensorBF16(st, p + "attn.q_norm.weight", m_gpu);
        L.kNorm = uploadTensorBF16(st, p + "attn.k_norm.weight", m_gpu);
        L.gateProj = uploadTensorBF16(st, p + "ffn.gate_proj.weight", m_gpu);
        L.upProj = uploadTensorBF16(st, p + "ffn.up_proj.weight", m_gpu);
        L.downProj = uploadTensorBF16(st, p + "ffn.down_proj.weight", m_gpu);

        auto precompSite = [&](const std::string &prefix, uint16_t *&qw, uint16_t *&wU, uint16_t *&sig) {
            uint16_t *qt = uploadTensorBF16(st, prefix + "_query", m_gpu);
            uint16_t *nt = uploadTensorBF16(st, prefix + "_norm.weight", m_gpu);
            sig = uploadTensorBF16(st, prefix + "_energy_sigma", m_gpu);
            if (qt && nt) {
                qw = static_cast<uint16_t *>(gpuAlloc(D * sizeof(uint16_t)));
                wU = m_energyU ? static_cast<uint16_t *>(gpuAlloc(size_t(D) * rEnergy * sizeof(uint16_t))) : nullptr;
                kPrecomputeRouteTermsBF16(m_gpu.stream, qt, nt, m_energyU, qw, wU, D, rEnergy);
                gpuSync(m_gpu.stream);
            }
            gpuFree(qt);
            gpuFree(nt);
        };
        precompSite(p + "attn_res", L.attnResQw, L.attnResWU, L.attnResSigma);
        precompSite(p + "mlp_res", L.mlpResQw, L.mlpResWU, L.mlpResSigma);

        if (st.has(p + "attn.o_proj.strand_delta.A")) {
            L.hasDelta = true;
            auto loadDelta = [&](const std::string &sub, int inD, int outD, DeltaWeights &dw) {
                dw.inDim = inD;
                dw.outDim = outD;
                dw.rank = m_cfg.strandDeltaRank;
                dw.A = uploadConcatBF16(st, p + sub + ".strand_delta.A", p + sub + ".strand_delta.A_grow", m_gpu);
                dw.B = uploadConcatBF16(st, p + sub + ".strand_delta.B", p + sub + ".strand_delta.B_grow", m_gpu);
            };
            loadDelta("attn.o_proj", m_cfg.numHeads * m_cfg.headDim, D, L.dO);
            loadDelta("ffn.gate_proj", D, m_cfg.intermediateSize, L.dGate);
            loadDelta("ffn.up_proj", D, m_cfg.intermediateSize, L.dUp);
            loadDelta("ffn.down_proj", m_cfg.intermediateSize, D, L.dDown);
        }
    }

    // Upload StrandLinks
    for (int lyr : m_cfg.strandLinkLayers) {
        std::string p = "strand_links." + std::to_string(lyr) + ".";
        if (!st.has(p + "q.weight")) continue;
        LinkWeights lw{};
        lw.layerIdx = lyr;
        lw.qNorm = uploadTensorBF16(st, p + "q_norm", m_gpu);
        lw.kvNorm = uploadTensorBF16(st, p + "kv_norm", m_gpu);
        lw.qProj = uploadTensorBF16(st, p + "q.weight", m_gpu);
        lw.kProj = uploadTensorBF16(st, p + "k.weight", m_gpu);
        lw.vProj = uploadTensorBF16(st, p + "v.weight", m_gpu);
        lw.oProj = uploadTensorBF16(st, p + "o.weight", m_gpu);
        lw.gateW = uploadTensorBF16(st, p + "gate.weight", m_gpu);
        lw.gateB = uploadTensorBF16(st, p + "gate.bias", m_gpu);
        lw.nullK = uploadTensorBF16(st, p + "null_k", m_gpu);
        lw.trunkK = uploadTensorBF16(st, p + "trunk_k", m_gpu);
        lw.srcK = uploadTensorBF16(st, p + "src_k", m_gpu);
        lw.alpha = readScalar(st, p + "alpha", 0.0f);
        lw.rEma = readScalar(st, p + "r_ema", 0.0f);
        m_links[lyr] = lw;
    }

    // Upload StrandMerge
    if (st.has("strand_merge.up.weight")) {
        m_merge.present = true;
        m_merge.mlpDim = int(st.meta("strand_merge.up.weight")->shape[0]);
        m_merge.upW = uploadTensorBF16(st, "strand_merge.up.weight", m_gpu);
        m_merge.downW = uploadTensorBF16(st, "strand_merge.down.weight", m_gpu);
        m_merge.smooth = 0.1f;
    }

    // Upload optional Toroidal vertical-loop weights (torus.*)
    if (st.has("torus.pass_gate")) {
        m_torus.present = true;
        const TensorMeta *gm = st.meta("torus.pass_gate");
        m_torus.maxPasses = (gm && !gm->shape.empty()) ? int(gm->shape[0]) : m_cfg.torusPasses;
        m_torus.passEmbed = uploadTensorBF16(st, "torus.pass_embed", m_gpu);
        m_torus.bridgeNorm = uploadTensorBF16(st, "torus.bridge_norm", m_gpu);
        if (st.has("torus.out_A") && st.has("torus.out_B")) {
            m_torus.outRank = int(st.meta("torus.out_A")->shape[1]);
            m_torus.outA = uploadTensorBF16(st, "torus.out_A", m_gpu);
            m_torus.outB = uploadTensorBF16(st, "torus.out_B", m_gpu);
        }

        size_t gNum = size_t(gm->numel());
        m_torus.passGateHost.resize(gNum, 0.0f);
        const void *gp = st.dataPtr("torus.pass_gate");
        if (gm->dtype == "F32") {
            std::memcpy(m_torus.passGateHost.data(), gp, gNum * sizeof(float));
        } else if (gm->dtype == "BF16") {
            const uint16_t *u = static_cast<const uint16_t *>(gp);
            for (size_t idx = 0; idx < gNum; ++idx) m_torus.passGateHost[idx] = bf16ToFloat(u[idx]);
        }
        m_torus.passGate = static_cast<float *>(gpuAlloc(gNum * sizeof(float)));
        gpuMemcpyH2D(m_torus.passGate, m_torus.passGateHost.data(), gNum * sizeof(float), m_gpu.stream);

        for (int i = m_cfg.torusStart; i < m_cfg.torusEnd; ++i) {
            std::string tp = "layers." + std::to_string(i) + ".torus.";
            if (!st.has(tp + "o_A")) continue;
            TorusLayerDelta td{};
            td.rank = m_cfg.torusDeltaRank;
            td.oA = uploadTensorBF16(st, tp + "o_A", m_gpu);
            td.oB = uploadTensorBF16(st, tp + "o_B", m_gpu);
            td.downA = uploadTensorBF16(st, tp + "down_A", m_gpu);
            td.downB = uploadTensorBF16(st, tp + "down_B", m_gpu);
            m_torus.layerDeltas[i] = td;
        }
    }

    gpuSync(m_gpu.stream);

    // Load aliases
    m_aliases = defaultAliases(revisionOrLocal, K);
    QFile af(QString::fromStdString(dir + "/aliases.json"));
    if (af.open(QIODevice::ReadOnly)) {
        QJsonArray arr = QJsonDocument::fromJson(af.readAll()).array();
        if (arr.size() == K) {
            m_aliases.clear();
            for (const QJsonValue &v : arr) m_aliases.push_back(v.toString().toStdString());
        }
    }

    m_revision = revisionOrLocal;
    m_modelPath = dir;
    m_loaded = true;
    resetControl();
    gpuQueryMem(m_gpu);

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    emitLog("Loaded " + revisionOrLocal + " (" + std::to_string(K) + " strands, " +
            std::to_string(m_cfg.numLayers) + "L) directly into CUDA BF16 in " +
            std::to_string(int(ms)) + " ms (" +
            std::to_string((m_gpu.totalMemBytes - m_gpu.freeMemBytes) / (1024 * 1024)) + " MiB VRAM used)");
    return true;
}

// ── Scratch & KV Cache Allocation ─────────────────────────────────────────────

bool BraidEngine::ensureScratch(int maxB, int maxS) {
    if (maxB <= m_scratchMaxB && maxS <= m_scratchMaxS) return true;
    int newB = std::max(maxB, std::max(m_cfg.strandK, 1));
    int newS = std::max(maxS, 256);
    if (newS < m_scratchMaxS) newS = m_scratchMaxS;
    if (newB < m_scratchMaxB) newB = m_scratchMaxB;

    // Free old scratch
    gpuFree(m_dIds); gpuFree(m_dTicks);
    for (int i = 0; i < 8; ++i) {
        gpuFree(m_dCommitted[i]); m_dCommitted[i] = nullptr;
        gpuFree(m_dSavedCommitted[i]); m_dSavedCommitted[i] = nullptr;
    }
    gpuFree(m_dTorusPrevPartial); gpuFree(m_dTorusEntry); gpuFree(m_dTorusReentry);
    gpuFree(m_dTorusMerged); gpuFree(m_dTorusDeltaTmp); gpuFree(m_dDefaultPassGate);
    gpuFree(m_dPartial); gpuFree(m_dPartial2); gpuFree(m_dH); gpuFree(m_dNorm);
    gpuFree(m_dQ); gpuFree(m_dK); gpuFree(m_dV); gpuFree(m_dAttnOut); gpuFree(m_dProjOut);
    gpuFree(m_dGate); gpuFree(m_dUp); gpuFree(m_dDeltaTmp); gpuFree(m_dStateSum);
    gpuFree(m_dLinkQ); gpuFree(m_dLinkK); gpuFree(m_dLinkV);
    gpuFree(m_dLinkHk); gpuFree(m_dLinkKin); gpuFree(m_dLinkOut); gpuFree(m_dLinkMass);
    gpuFree(m_dMergeZ); gpuFree(m_dMergeMid); gpuFree(m_dMergeLogits);
    gpuFree(m_dMergeUpSubset); gpuFree(m_dMergeDownSubset); gpuFree(m_dPresentIdx);
    gpuFree(m_dMergeW); gpuFree(m_dLogits);

    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int K = std::max(1, m_cfg.strandK);
    const int rank = std::max(1, m_cfg.strandDeltaRank);
    const int tRank = std::max(96, m_cfg.torusDeltaRank);
    size_t BS = size_t(newB) * newS;

    m_dIds = static_cast<int32_t *>(gpuAlloc(BS * sizeof(int32_t)));
    m_dTicks = static_cast<int32_t *>(gpuAlloc(BS * sizeof(int32_t)));
    for (int i = 0; i < 8; ++i) {
        m_dCommitted[i] = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
        m_dSavedCommitted[i] = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    }
    m_dTorusPrevPartial = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusEntry = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusReentry = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dTorusMerged = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * D * sizeof(uint16_t)));
    m_dTorusDeltaTmp = static_cast<uint16_t *>(gpuAlloc(BS * tRank * sizeof(uint16_t)));
    m_dDefaultPassGate = static_cast<float *>(gpuAlloc(size_t(K) * sizeof(float)));
    {
        // Gentle default gate (0.25 -> tanh(0.25)=0.245) when user toggles LOOP 2/3 live on an untrained base model
        std::vector<float> dg(K, 0.25f);
        gpuMemcpyH2D(m_dDefaultPassGate, dg.data(), dg.size() * sizeof(float), m_gpu.stream);
    }
    m_dPartial = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dPartial2 = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dH = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dNorm = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dQ = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dK = static_cast<uint16_t *>(gpuAlloc(BS * Hkv * Dh * sizeof(uint16_t)));
    m_dV = static_cast<uint16_t *>(gpuAlloc(BS * Hkv * Dh * sizeof(uint16_t)));
    m_dAttnOut = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dProjOut = static_cast<uint16_t *>(gpuAlloc(BS * std::max(D, FFN) * sizeof(uint16_t)));
    m_dGate = static_cast<uint16_t *>(gpuAlloc(BS * FFN * sizeof(uint16_t)));
    m_dUp = static_cast<uint16_t *>(gpuAlloc(BS * FFN * sizeof(uint16_t)));
    m_dDeltaTmp = static_cast<uint16_t *>(gpuAlloc(BS * rank * sizeof(uint16_t)));
    m_dStateSum = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));

    m_dLinkQ = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkK = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkV = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkHk = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dLinkKin = static_cast<uint16_t *>(gpuAlloc(BS * D * sizeof(uint16_t)));
    m_dLinkOut = static_cast<uint16_t *>(gpuAlloc(BS * Hq * Dh * sizeof(uint16_t)));
    m_dLinkMass = static_cast<float *>(gpuAlloc(BS * Hq * (K + 1) * sizeof(float)));

    int mlpDim = m_merge.present ? m_merge.mlpDim : 256;
    m_dMergeZ = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * K * D * sizeof(uint16_t)));
    m_dMergeMid = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * mlpDim * sizeof(uint16_t)));
    m_dMergeLogits = static_cast<uint16_t *>(gpuAlloc(size_t(newS) * K * sizeof(uint16_t)));
    m_dMergeUpSubset = static_cast<uint16_t *>(gpuAlloc(size_t(mlpDim) * K * D * sizeof(uint16_t)));
    m_dMergeDownSubset = static_cast<uint16_t *>(gpuAlloc(size_t(K) * mlpDim * sizeof(uint16_t)));
    m_dPresentIdx = static_cast<int32_t *>(gpuAlloc(size_t(K) * sizeof(int32_t)));
    m_dMergeW = static_cast<float *>(gpuAlloc(size_t(newS) * K * sizeof(float)));
    m_dLogits = static_cast<float *>(gpuAlloc(size_t(newB) * m_cfg.vocabSize * sizeof(float)));

    m_scratchMaxB = newB;
    m_scratchMaxS = newS;
    return true;
}

bool BraidEngine::ensureKvCache(int maxB, int maxSeq, int maxPasses) {
    maxPasses = std::clamp(maxPasses, 1, 12);
    if (maxB <= m_kvMaxB && maxSeq <= m_kvMaxSeq && maxPasses <= m_kvMaxPasses) return true;
    int newB = std::max(maxB, std::max(m_cfg.strandK, 1));
    int newSeq = std::max(maxSeq, 256);
    int newP = std::max(maxPasses, std::max(m_kvMaxPasses, 1));
    if (newSeq < m_kvMaxSeq) newSeq = m_kvMaxSeq;
    if (newB < m_kvMaxB) newB = m_kvMaxB;

    for (auto *p : m_kvK) gpuFree(p);
    for (auto *p : m_kvV) gpuFree(p);
    m_kvK.clear();
    m_kvV.clear();
    for (auto &mp : m_linkKvK) for (auto &kv : mp) gpuFree(kv.second);
    for (auto &mp : m_linkKvV) for (auto &kv : mp) gpuFree(kv.second);
    m_linkKvK.clear();
    m_linkKvV.clear();
    gpuFree(m_dLinkTicksCache);
    gpuFree(m_dLinkValidCache);

    const int Hkv = m_cfg.numKvHeads;
    const int Hq = m_cfg.numHeads;
    const int Dh = m_cfg.headDim;
    const int nL = m_cfg.numLayers;
    const int bandS = m_cfg.strandBandStart;
    const int bandE = m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : nL;

    m_kvK.resize(size_t(newP) * nL, nullptr);
    m_kvV.resize(size_t(newP) * nL, nullptr);
    size_t layerBytes = size_t(newB) * Hkv * newSeq * Dh * sizeof(uint16_t);
    for (int p = 0; p < newP; ++p) {
        for (int i = 0; i < nL; ++i) {
            // Pass 0 needs all layers; extra passes p>=1 only loop inside the strand band [bandS, bandE)
            if (p > 0 && (i < bandS || i >= bandE)) continue;
            m_kvK[size_t(p) * nL + i] = static_cast<uint16_t *>(gpuAlloc(layerBytes));
            m_kvV[size_t(p) * nL + i] = static_cast<uint16_t *>(gpuAlloc(layerBytes));
        }
    }

    m_linkKvK.resize(newP);
    m_linkKvV.resize(newP);
    size_t linkBytes = size_t(newB) * Hq * newSeq * Dh * sizeof(uint16_t);
    for (int p = 0; p < newP; ++p) {
        for (int lyr : m_cfg.strandLinkLayers) {
            m_linkKvK[p][lyr] = static_cast<uint16_t *>(gpuAlloc(linkBytes));
            m_linkKvV[p][lyr] = static_cast<uint16_t *>(gpuAlloc(linkBytes));
        }
    }
    m_dLinkTicksCache = static_cast<int32_t *>(gpuAlloc(size_t(newB) * newSeq * sizeof(int32_t)));
    m_dLinkValidCache = static_cast<int32_t *>(gpuAlloc(size_t(newB) * newSeq * sizeof(int32_t)));

    m_kvMaxB = newB;
    m_kvMaxSeq = newSeq;
    m_kvMaxPasses = newP;
    return true;
}

void BraidEngine::resetKvCache() {
    if (m_dLinkValidCache && m_kvMaxB > 0 && m_kvMaxSeq > 0) {
        gpuMemsetZero(m_dLinkValidCache, size_t(m_kvMaxB) * m_kvMaxSeq * sizeof(int32_t), m_gpu.stream);
    }
}

// ── Control State ─────────────────────────────────────────────────────────────

ControlState BraidEngine::controlState() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    return m_ctrl;
}

void BraidEngine::resetControl() {
    m_ctrl = ControlState{};
    m_ctrl.energySteps = m_cfg.energySteps;
    m_hearDirty = true;
    m_affectActive = false;
    m_egvActive = false;
}

void BraidEngine::setControl(const QJsonObject &patch) {
    std::lock_guard<std::mutex> lk(m_mutex);
    if (patch.value("reset").toBool(false)) {
        resetControl();
    }
    if (patch.contains("strand_cut")) m_ctrl.strandCut = patch.value("strand_cut").toBool();
    if (patch.contains("strand_delta_off")) m_ctrl.strandDeltaOff = patch.value("strand_delta_off").toBool();
    if (patch.contains("energy_steps")) m_ctrl.energySteps = std::clamp(patch.value("energy_steps").toInt(2), 0, 6);
    if (patch.contains("loop_passes")) m_ctrl.loopPasses = std::clamp(patch.value("loop_passes").toInt(0), 0, 12);
    if (patch.contains("loop_mode")) m_ctrl.loopMode = patch.value("loop_mode").toString().toStdString();

    if (patch.contains("strand_hear")) {
        if (patch.value("strand_hear").isNull()) {
            m_ctrl.hear.clear();
        } else if (patch.value("strand_hear").isArray()) {
            m_ctrl.hear.clear();
            for (const QJsonValue &rv : patch.value("strand_hear").toArray()) {
                std::vector<float> row;
                for (const QJsonValue &cv : rv.toArray()) row.push_back(float(cv.toDouble(1.0)));
                m_ctrl.hear.push_back(std::move(row));
            }
        }
        m_hearDirty = true;
    }
    if (patch.contains("value_off")) {
        m_ctrl.valueOff.clear();
        if (patch.value("value_off").isArray()) {
            for (const QJsonValue &v : patch.value("value_off").toArray()) {
                m_ctrl.valueOff.push_back(v.toInt());
            }
        }
        m_hearDirty = true;
    }
    if (patch.contains("value_mask")) {
        m_ctrl.valueMask.clear();
        if (patch.value("value_mask").isArray()) {
            for (const QJsonValue &rv : patch.value("value_mask").toArray()) {
                std::vector<float> row;
                for (const QJsonValue &cv : rv.toArray()) row.push_back(float(cv.toDouble(1.0)));
                m_ctrl.valueMask.push_back(std::move(row));
            }
        }
        m_hearDirty = true;
    }
    if (patch.contains("present")) {
        m_ctrl.present.clear();
        if (patch.value("present").isArray()) {
            for (const QJsonValue &v : patch.value("present").toArray()) {
                m_ctrl.present.push_back(v.toInt());
            }
        }
    }
    if (patch.contains("mix")) {
        m_ctrl.mix.clear();
        if (patch.value("mix").isArray()) {
            for (const QJsonValue &v : patch.value("mix").toArray()) {
                m_ctrl.mix.push_back(float(v.toDouble(0.0)));
            }
        }
    }
    if (patch.contains("v7")) m_ctrl.v7 = float(patch.value("v7").toDouble());
    if (patch.contains("vrep")) m_ctrl.vrep = float(patch.value("vrep").toDouble());
    if (patch.contains("vmargin")) m_ctrl.vmargin = float(patch.value("vmargin").toDouble());
    if (patch.contains("veos")) m_ctrl.veos = float(patch.value("veos").toDouble());
    if (patch.contains("lever_k")) m_ctrl.leverK = float(patch.value("lever_k").toDouble());
    if (patch.contains("lever_n")) m_ctrl.leverN = float(patch.value("lever_n").toDouble());
    if (patch.contains("lever_s")) m_ctrl.leverS = float(patch.value("lever_s").toDouble());

    // Update combined EGV vector on GPU if loaded
    if (m_egvLoaded) {
        const int D = m_cfg.hiddenSize;
        float w7 = m_ctrl.v7 + m_ctrl.leverN;
        float wrep = m_ctrl.vrep + m_ctrl.leverK;
        float wm = m_ctrl.vmargin + m_ctrl.leverS;
        float we = m_ctrl.veos;
        m_egvActive = (std::fabs(w7) > 1e-6f || std::fabs(wrep) > 1e-6f ||
                       std::fabs(wm) > 1e-6f || std::fabs(we) > 1e-6f);
        if (m_egvActive) {
            if (!m_dEgvCombined) m_dEgvCombined = static_cast<float *>(gpuAlloc(D * sizeof(float)));
            std::vector<float> comb(D, 0.0f);
            for (int d = 0; d < D; ++d) {
                comb[d] = w7 * m_egvV7[d] + wrep * m_egvVrep[d] + wm * m_egvVmargin[d] + we * m_egvVeos[d];
            }
            gpuMemcpyH2D(m_dEgvCombined, comb.data(), D * sizeof(float), m_gpu.stream);
        }
    }
}

void BraidEngine::syncControlToGpu() {
    if (!m_hearDirty || m_cfg.strandK <= 0) return;
    int K = m_cfg.strandK;
    if (!m_dHearMat) m_dHearMat = static_cast<float *>(gpuAlloc(size_t(K) * K * sizeof(float)));
    if (!m_dValScaleMat) m_dValScaleMat = static_cast<float *>(gpuAlloc(size_t(K) * K * sizeof(float)));

    std::vector<float> hear(K * K, 1.0f);
    if (int(m_ctrl.hear.size()) == K) {
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < K && c < int(m_ctrl.hear[r].size()); ++c) {
                hear[r * K + c] = m_ctrl.hear[r][c];
            }
        }
    }
    std::vector<float> vscale(K * K, 1.0f);
    if (int(m_ctrl.valueMask.size()) == K) {
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < K && c < int(m_ctrl.valueMask[r].size()); ++c) {
                vscale[r * K + c] = m_ctrl.valueMask[r][c];
            }
        }
    }
    for (int src : m_ctrl.valueOff) {
        if (src >= 0 && src < K) {
            for (int r = 0; r < K; ++r) vscale[r * K + src] = 0.0f;
        }
    }
    gpuMemcpyH2D(m_dHearMat, hear.data(), hear.size() * sizeof(float), m_gpu.stream);
    gpuMemcpyH2D(m_dValScaleMat, vscale.data(), vscale.size() * sizeof(float), m_gpu.stream);
    m_hearDirty = false;
}

// ── Core Forward Pass (Exact Block AttnRes + Strands + Full KV-Cache) ─────────

bool BraidEngine::forward(const std::vector<int32_t> &ids,
                          int B_in, int S,
                          const std::vector<int32_t> &ticks,
                          const std::vector<int32_t> &valid,
                          const ForwardOptions &opts,
                          ForwardOutput &out,
                          std::string *err) {
    if (!m_loaded) {
        if (err) *err = "No model loaded";
        return false;
    }
    const int K = m_cfg.strandK;
    const int D = m_cfg.hiddenSize;
    const int FFN = m_cfg.intermediateSize;
    const int Hq = m_cfg.numHeads;
    const int Hkv = m_cfg.numKvHeads;
    const int Dh = m_cfg.headDim;
    const int rEnergy = m_cfg.energyRank;
    const int eSteps = m_ctrl.energySteps;
    const float eps = m_cfg.normEps;

    const bool useStrands = opts.useStrands && (K > 0);
    if (useStrands && (B_in % K != 0)) {
        if (err) *err = "B_in must be a multiple of strand_k";
        return false;
    }
    const int B_ep = useStrands ? (B_in / K) : B_in;
    const int posOffset = opts.useKvCache ? opts.posOffset : 0;
    const int totalKvLen = posOffset + S;

    // Resolve active toroidal loop mode & pass count
    std::string activeLoopMode = !m_ctrl.loopMode.empty() ? m_ctrl.loopMode : m_cfg.torusMode;
    int activePasses = (m_ctrl.loopPasses > 0) ? m_ctrl.loopPasses : m_cfg.torusPasses;
    if (!useStrands || activePasses <= 1 || activeLoopMode == "none" || activeLoopMode.empty()) {
        activeLoopMode = "none";
        activePasses = 1;
    }
    activePasses = std::clamp(activePasses, 1, 12);

    ensureScratch(B_in, S);
    ensureKvCache(B_in, std::max(totalKvLen + 32, 256), activePasses);
    syncControlToGpu();

    // Upload input_ids and ticks/valid
    gpuMemcpyH2D(m_dIds, ids.data(), size_t(B_in) * S * sizeof(int32_t), m_gpu.stream);

    if (useStrands) {
        std::vector<int32_t> ticksPad = ticks.empty() ? std::vector<int32_t>(B_in * S, 0) : ticks;
        std::vector<int32_t> validPad = valid.empty() ? std::vector<int32_t>(B_in * S, 1) : valid;
        gpuMemcpyH2D(m_dTicks, ticksPad.data(), size_t(B_in) * S * sizeof(int32_t), m_gpu.stream);

        // Write ticks & valid into the persistent link cache at [posOffset .. posOffset+S-1]
        for (int r = 0; r < B_in; ++r) {
            gpuMemcpyH2D(m_dLinkTicksCache + size_t(r) * m_kvMaxSeq + posOffset,
                         ticksPad.data() + size_t(r) * S, S * sizeof(int32_t), m_gpu.stream);
            gpuMemcpyH2D(m_dLinkValidCache + size_t(r) * m_kvMaxSeq + posOffset,
                         validPad.data() + size_t(r) * S, S * sizeof(int32_t), m_gpu.stream);
        }
    }

    // Embedding lookup -> m_dPartial [B_in, S, D]
    kEmbedLookupBF16(m_gpu.stream, m_dIds, m_embedW, m_dPartial, B_in * S, D);
    if (useStrands && m_cfg.strandBandStart == 0 && m_strandEmbed) {
        kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
    }

    // Build block ranges from attnResBoundaries
    std::vector<std::pair<int, int>> blockRanges;
    for (size_t bi = 0; bi < m_cfg.attnResBoundaries.size(); ++bi) {
        int bs = m_cfg.attnResBoundaries[bi];
        int be = (bi + 1 < m_cfg.attnResBoundaries.size()) ? m_cfg.attnResBoundaries[bi + 1] : m_cfg.numLayers;
        blockRanges.push_back({bs, be});
    }

    // Capture layers lookup
    auto wantsCapture = [&](int lyr) {
        return std::find(opts.captureLayers.begin(), opts.captureLayers.end(), lyr) != opts.captureLayers.end();
    };
    out.captured.clear();
    out.linkMass.clear();
    out.mergeW.clear();

    int nCommitted = 0;
    int B_cur = B_in;
    bool inStrands = useStrands;
    bool linksActive = useStrands && !m_ctrl.strandCut;
    bool deltasActive = useStrands && !m_ctrl.strandDeltaOff;
    int bandStart = useStrands ? m_cfg.strandBandStart : 0;
    int mergeAt = (useStrands && opts.mergeMid && m_merge.present) ? m_cfg.strandMergeLayer : 0;

    auto applyDelta = [&](const DeltaWeights &dw, const uint16_t *xIn, uint16_t *yOut) {
        // For each episode b=0..B_ep-1, run batched GEMM over K strands
        for (int b = 0; b < B_ep; ++b) {
            const uint16_t *xb = xIn + size_t(b) * K * S * dw.inDim;
            uint16_t *yb = yOut + size_t(b) * K * S * dw.outDim;
            uint16_t *tb = m_dDeltaTmp + size_t(b) * K * S * dw.rank;
            gpuStridedBatchedLinearBF16(m_gpu,
                                        xb, (long long)S * dw.inDim,
                                        dw.A, (long long)dw.rank * dw.inDim,
                                        tb, (long long)S * dw.rank,
                                        S, dw.rank, dw.inDim, K, 1.0f, 0.0f);
            gpuStridedBatchedLinearBF16(m_gpu,
                                        tb, (long long)S * dw.rank,
                                        dw.B, (long long)dw.outDim * dw.rank,
                                        yb, (long long)S * dw.outDim,
                                        S, dw.outDim, dw.rank, K, 1.0f, 1.0f);
        }
    };

    auto applyTorusDelta = [&](int lyrIdx, int passIdx, bool isO, const uint16_t *xIn, uint16_t *yOut, int inD, int outD) {
        if (passIdx <= 0 || !m_torus.present) return;
        auto it = m_torus.layerDeltas.find(lyrIdx);
        if (it == m_torus.layerDeltas.end()) return;
        const auto &td = it->second;
        int pClamped = std::min(passIdx, m_torus.maxPasses - 1);
        const uint16_t *A = (isO ? td.oA : td.downA) + size_t(pClamped) * td.rank * inD;
        const uint16_t *B = (isO ? td.oB : td.downB) + size_t(pClamped) * outD * td.rank;
        int N_tok = B_cur * S;
        gpuLinearBF16(m_gpu, xIn, A, m_dTorusDeltaTmp, N_tok, td.rank, inD);
        gpuLinearBF16(m_gpu, m_dTorusDeltaTmp, B, yOut, N_tok, outD, td.rank, 1.0f, 1.0f);
    };

    auto runStrandLink = [&](int lyrIdx, int passIdx) {
        auto it = m_links.find(lyrIdx);
        if (it == m_links.end()) return;
        const LinkWeights &lw = it->second;
        int BK = B_cur;
        int N_tok = BK * S;
        int inner = Hq * Dh;
        int pSlot = std::clamp(passIdx, 0, m_kvMaxPasses - 1);

        // state = sum(committed) + partial
        kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, N_tok * D);

        // Q = tick_rope(q_proj(rms(state, q_norm, 1e-6)), ticks)
        kRmsNormBF16(m_gpu.stream, m_dStateSum, lw.qNorm, m_dNorm, N_tok, D, 1e-6f);
        gpuLinearBF16(m_gpu, m_dNorm, lw.qProj, m_dLinkQ, N_tok, inner, D);
        kTickRopeBF16(m_gpu.stream, m_dLinkQ, m_dTicks, BK, S, Hq, Dh, 10000.0f);

        // K = tick_rope(k_proj(hk + src_k + trunk_k*(tick<0)), ticks)
        kRmsNormBF16(m_gpu.stream, m_dStateSum, lw.kvNorm, m_dLinkHk, N_tok, D, 1e-6f);
        kLinkPrepKeyInBF16(m_gpu.stream, m_dLinkHk, lw.srcK, lw.trunkK, m_dTicks, m_dLinkKin, BK, K, S, D);
        gpuLinearBF16(m_gpu, m_dLinkKin, lw.kProj, m_dLinkK, N_tok, inner, D);
        kTickRopeBF16(m_gpu.stream, m_dLinkK, m_dTicks, BK, S, Hq, Dh, 10000.0f);

        // V = v_proj(hk) * sigmoid(dot(rms_unweighted(state), gate_w) + gate_b)
        gpuLinearBF16(m_gpu, m_dLinkHk, lw.vProj, m_dLinkV, N_tok, inner, D);
        kLinkGateValuesBF16(m_gpu.stream, m_dStateSum, lw.gateW, lw.gateB, m_dLinkV, BK, S, D, inner, 1e-6f);

        // Append K, V into per-pass link KV cache [BK, Hq, maxSeq, Dh]
        uint16_t *lkK = m_linkKvK[pSlot][lyrIdx];
        uint16_t *lkV = m_linkKvV[pSlot][lyrIdx];
        kAppendKvCacheBF16(m_gpu.stream, m_dLinkK, m_dLinkV, lkK, lkV,
                           posOffset, BK, S, Hq, m_kvMaxSeq, Dh);

        // Joint cross-strand attention (partners="all")
        bool recMassNow = opts.recordMass && (passIdx == activePasses - 1 || passIdx == 0);
        float *massPtr = recMassNow ? m_dLinkMass : nullptr;
        kStrandLinkAttendBF16(m_gpu.stream,
                              m_dLinkQ, lkK, lkV,
                              lw.nullK, m_dLinkTicksCache, m_dLinkValidCache,
                              m_dHearMat, m_dValScaleMat,
                              m_dLinkOut, massPtr,
                              B_ep, K, S, posOffset, totalKvLen, Hq, m_kvMaxSeq, Dh);

        // Write = tanh(alpha) * max(r_ema, 0) * o_proj(attn_out)
        gpuLinearBF16(m_gpu, m_dLinkOut, lw.oProj, m_dProjOut, N_tok, D, inner);
        float wScale = std::tanh(lw.alpha) * std::max(0.0f, lw.rEma);
        kAddScaledInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, wScale, N_tok * D);

        if (recMassNow) {
            std::vector<float> hostMass(size_t(BK) * Hq * S * (K + 1));
            gpuMemcpyD2H(hostMass.data(), m_dLinkMass, hostMass.size() * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::vector<std::vector<float>> mat(K, std::vector<float>(K + 1, 0.0f));
            for (int r = 0; r < K; ++r) {
                for (int h = 0; h < Hq; ++h) {
                    size_t base = ((size_t(r) * Hq + h) * S + (S - 1)) * (K + 1);
                    for (int c = 0; c <= K; ++c) mat[r][c] += hostMass[base + c] / float(Hq);
                }
            }
            out.linkMass[lyrIdx] = std::move(mat);
        }
    };

    auto computeMergeWeights = [&](const uint16_t *stateBuf) {
        if (int(m_ctrl.mix.size()) == K) {
            float sum = 0.0f;
            for (float v : m_ctrl.mix) sum += std::max(0.0f, v);
            std::vector<float> wHost(size_t(B_ep) * S * K, 0.0f);
            for (int bs = 0; bs < B_ep * S; ++bs) {
                for (int k = 0; k < K; ++k) {
                    wHost[bs * K + k] = (sum > 0.0f) ? (std::max(0.0f, m_ctrl.mix[k]) / sum) : (1.0f / float(K));
                }
            }
            gpuMemcpyH2D(m_dMergeW, wHost.data(), wHost.size() * sizeof(float), m_gpu.stream);
            out.mergeW = std::move(wHost);
            return;
        }
        bool isSubset = !m_ctrl.present.empty() && int(m_ctrl.present.size()) < K;
        int Kp = isSubset ? int(m_ctrl.present.size()) : K;
        int32_t *presDev = nullptr;
        uint16_t *upW = m_merge.upW;
        uint16_t *downW = m_merge.downW;

        if (isSubset) {
            gpuMemcpyH2D(m_dPresentIdx, m_ctrl.present.data(), Kp * sizeof(int32_t), m_gpu.stream);
            presDev = m_dPresentIdx;
            int mlpDim = m_merge.mlpDim;
            for (int row = 0; row < mlpDim; ++row) {
                for (int j = 0; j < Kp; ++j) {
                    int k = m_ctrl.present[j];
                    gpuMemcpyD2D(m_dMergeUpSubset + (size_t(row) * Kp + j) * D,
                                 m_merge.upW + (size_t(row) * K + k) * D,
                                 D * sizeof(uint16_t), m_gpu.stream);
                }
            }
            for (int j = 0; j < Kp; ++j) {
                int k = m_ctrl.present[j];
                gpuMemcpyD2D(m_dMergeDownSubset + size_t(j) * mlpDim,
                             m_merge.downW + size_t(k) * mlpDim,
                             mlpDim * sizeof(uint16_t), m_gpu.stream);
            }
            upW = m_dMergeUpSubset;
            downW = m_dMergeDownSubset;
        }

        kMergePackNormBF16(m_gpu.stream, stateBuf, presDev, m_dMergeZ, B_ep, K, Kp, S, D, 1e-6f);
        gpuLinearBF16(m_gpu, m_dMergeZ, upW, m_dMergeMid, B_ep * S, m_merge.mlpDim, Kp * D);
        kSiluInplaceBF16(m_gpu.stream, m_dMergeMid, B_ep * S * m_merge.mlpDim);
        gpuLinearBF16(m_gpu, m_dMergeMid, downW, m_dMergeLogits, B_ep * S, Kp, m_merge.mlpDim);
        kMergeSoftmaxBF16ToF32(m_gpu.stream, m_dMergeLogits, presDev, m_dMergeW, B_ep, S, K, Kp, m_merge.smooth);

        out.mergeW.resize(size_t(B_ep) * S * K);
        gpuMemcpyD2H(out.mergeW.data(), m_dMergeW, out.mergeW.size() * sizeof(float), m_gpu.stream);
    };

    auto runStrandMerge = [&]() {
        int BK = B_cur;
        kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, BK * S * D);
        computeMergeWeights(m_dStateSum);

        // Combine every committed block AND partial from [B_ep*K, S, D] -> [B_ep, S, D]
        for (int c = 0; c < nCommitted; ++c) {
            kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dCommitted[c], m_dPartial2, B_ep, K, S, D);
            gpuMemcpyD2D(m_dCommitted[c], m_dPartial2, size_t(B_ep) * S * D * sizeof(uint16_t), m_gpu.stream);
        }
        kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dPartial, m_dPartial2, B_ep, K, S, D);
        gpuMemcpyD2D(m_dPartial, m_dPartial2, size_t(B_ep) * S * D * sizeof(uint16_t), m_gpu.stream);

        B_cur = B_ep;
        inStrands = false;
        linksActive = false;
        deltasActive = false;
    };

    auto runLayer = [&](int i, int passIdx, bool preAttnAlreadyRouted, bool allowCapture) {
        const auto &L = m_layers[i];
        int N_tok = B_cur * S;
        int pSlot = (passIdx > 0 && m_kvK[size_t(passIdx) * m_cfg.numLayers + i] != nullptr) ? passIdx : 0;
        uint16_t *kvK = m_kvK[size_t(pSlot) * m_cfg.numLayers + i];
        uint16_t *kvV = m_kvV[size_t(pSlot) * m_cfg.numLayers + i];

        if (!preAttnAlreadyRouted) {
            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                             L.attnResQw, L.attnResWU, L.attnResSigma,
                             m_dH, N_tok, D, rEnergy, eSteps, eps);
        }

        // Attention sublayer
        kRmsNormBF16(m_gpu.stream, m_dH, L.attnNorm, m_dNorm, N_tok, D, eps);
        gpuLinearBF16(m_gpu, m_dNorm, L.qProj, m_dQ, N_tok, Hq * Dh, D);
        gpuLinearBF16(m_gpu, m_dNorm, L.kProj, m_dK, N_tok, Hkv * Dh, D);
        gpuLinearBF16(m_gpu, m_dNorm, L.vProj, m_dV, N_tok, Hkv * Dh, D);

        kQkNormRopeBF16(m_gpu.stream, m_dQ, m_dK, L.qNorm, L.kNorm,
                        nullptr, posOffset, B_cur, S, Hq, Hkv, Dh, eps, m_cfg.ropeTheta);
        kAppendKvCacheBF16(m_gpu.stream, m_dK, m_dV, kvK, kvV,
                           posOffset, B_cur, S, Hkv, m_kvMaxSeq, Dh);
        kGqaAttentionBF16(m_gpu.stream, m_dQ, kvK, kvV, m_dAttnOut,
                          B_cur, S, posOffset, Hq, Hkv, m_kvMaxSeq, Dh);

        gpuLinearBF16(m_gpu, m_dAttnOut, L.oProj, m_dProjOut, N_tok, D, Hq * Dh);
        if (deltasActive && L.hasDelta) applyDelta(L.dO, m_dAttnOut, m_dProjOut);
        applyTorusDelta(i, passIdx, true, m_dAttnOut, m_dProjOut, Hq * Dh, D);
        kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);

        // Live steering hooks right after attn_sublayer
        if (m_egvActive && i == m_ctrl.leverLayer && m_dEgvCombined) {
            kAddBroadcastVecBF16(m_gpu.stream, m_dPartial, m_dEgvCombined, N_tok, D, 1.0f);
        }
        if (m_affectActive) {
            auto ait = m_dAffectBias.find(i);
            if (ait != m_dAffectBias.end() && ait->second) {
                if (inStrands) {
                    kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, nullptr, ait->second, B_ep, K, S, D, 1.0f);
                } else {
                    kAddBroadcastVecBF16(m_gpu.stream, m_dPartial, ait->second, N_tok, D, 1.0f);
                }
            }
        }

        // Pre-MLP routing & SwiGLU MLP sublayer
        kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                         L.mlpResQw, L.mlpResWU, L.mlpResSigma,
                         m_dH, N_tok, D, rEnergy, eSteps, eps);

        kRmsNormBF16(m_gpu.stream, m_dH, L.ffnNorm, m_dNorm, N_tok, D, eps);
        gpuLinearBF16(m_gpu, m_dNorm, L.gateProj, m_dGate, N_tok, FFN, D);
        gpuLinearBF16(m_gpu, m_dNorm, L.upProj, m_dUp, N_tok, FFN, D);
        if (deltasActive && L.hasDelta) {
            applyDelta(L.dGate, m_dNorm, m_dGate);
            applyDelta(L.dUp, m_dNorm, m_dUp);
        }
        kSiluMulBF16(m_gpu.stream, m_dGate, m_dUp, m_dGate, N_tok * FFN);
        gpuLinearBF16(m_gpu, m_dGate, L.downProj, m_dProjOut, N_tok, D, FFN);
        if (deltasActive && L.hasDelta) applyDelta(L.dDown, m_dGate, m_dProjOut);
        applyTorusDelta(i, passIdx, false, m_dGate, m_dProjOut, FFN, D);
        kAddInplaceBF16(m_gpu.stream, m_dPartial, m_dProjOut, N_tok * D);

        if (allowCapture && wantsCapture(i)) {
            kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial, m_dStateSum, N_tok * D);
            std::vector<uint16_t> hostBf(size_t(N_tok) * D);
            gpuMemcpyD2H(hostBf.data(), m_dStateSum, hostBf.size() * sizeof(uint16_t), m_gpu.stream);
            gpuSync(m_gpu.stream);
            std::vector<float> cap(hostBf.size());
            for (size_t idx = 0; idx < hostBf.size(); ++idx) cap[idx] = bf16ToFloat(hostBf[idx]);
            out.captured[i] = std::move(cap);
        }
    };

    auto getPassGatePtr = [&](int passIdx) -> const float * {
        if (m_torus.present && m_torus.passGate && m_torus.maxPasses > 0) {
            int pClamped = std::min(passIdx, m_torus.maxPasses - 1);
            return m_torus.passGate + size_t(pClamped) * K;
        }
        return m_dDefaultPassGate;
    };
    auto getPassEmbedPtr = [&](int passIdx) -> const uint16_t * {
        if (m_torus.present && m_torus.passEmbed && m_torus.maxPasses > 0) {
            int pClamped = std::min(passIdx, m_torus.maxPasses - 1);
            return m_torus.passEmbed + size_t(pClamped) * D;
        }
        return nullptr;
    };

    // ── Block AttnRes Forward Loop (with Dual-Mode Toroidal Looping) ──────────
    int nCommBandEntry = 0;
    const int bandEndLayer = m_cfg.strandMergeLayer > 0 ? m_cfg.strandMergeLayer : 30;

    for (const auto &br : blockRanges) {
        int bStart = br.first;
        int bEnd = br.second;

        // Mode B ("torus"): right before L30 (mergeAt), feed Pass 0 consensus back to L10 for passes 1..M-1!
        if (activeLoopMode == "torus" && activePasses >= 2 && inStrands && bStart == bandEndLayer && m_merge.present) {
            size_t bkBytes = size_t(B_cur) * S * D * sizeof(uint16_t);
            // Save Pass 0's pre-merge committed blocks & partial
            for (int c = nCommBandEntry; c < nCommitted; ++c) {
                gpuMemcpyD2D(m_dSavedCommitted[c], m_dCommitted[c], bkBytes, m_gpu.stream);
            }
            gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, bkBytes, m_gpu.stream);
            int savedNComm = nCommitted;

            for (int p = 1; p < activePasses; ++p) {
                // Compute Pass-(p-1) consensus state h_merged
                kSumStackBF16(m_gpu.stream, m_dCommitted, savedNComm, m_dTorusPrevPartial, m_dStateSum, B_cur * S * D);
                computeMergeWeights(m_dStateSum);
                kStrandCombineBF16(m_gpu.stream, m_dMergeW, m_dStateSum, m_dTorusMerged, B_ep, K, S, D);

                // Broadcast consensus -> all K strands and RMS-scale-match to L9 band entry
                kBroadcastMergedToStrandsBF16(m_gpu.stream, m_dTorusMerged, m_dPartial2, B_ep, K, S, D);
                kRmsScaleMatchBF16(m_gpu.stream, m_dPartial2, m_dTorusEntry,
                                   m_torus.bridgeNorm, getPassEmbedPtr(p),
                                   m_dPartial, B_cur * S, D, eps);

                // Re-run band blocks [bandStart..bandEndLayer) at passIdx = p
                nCommitted = nCommBandEntry;
                for (const auto &tbr : blockRanges) {
                    int tbS = tbr.first, tbE = tbr.second;
                    if (tbS < bandStart || tbS >= bandEndLayer) continue;
                    if (tbS == bandStart && m_strandEmbed) {
                        kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
                    }
                    const auto &Lb = m_layers[tbS];
                    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                                     Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma,
                                     m_dH, B_cur * S, D, rEnergy, eSteps, eps);
                    gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, bkBytes, m_gpu.stream);
                    nCommitted++;
                    gpuMemsetZero(m_dPartial, bkBytes, m_gpu.stream);

                    for (int i = tbS; i < tbE; ++i) {
                        if (linksActive && i != tbS && m_links.count(i - 1)) runStrandLink(i - 1, p);
                        runLayer(i, p, i == tbS, p == activePasses - 1);
                    }
                    if (linksActive && m_links.count(tbE - 1)) runStrandLink(tbE - 1, p);
                }

                // Restore Pass-0 committed blocks and gate-blend refined band delta into m_dTorusPrevPartial
                float stepDt = (m_cfg.torusEulerScale && activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
                for (int c = nCommBandEntry; c < savedNComm; ++c) {
                    gpuMemcpyD2D(m_dCommitted[c], m_dSavedCommitted[c], bkBytes, m_gpu.stream);
                }
                nCommitted = savedNComm;
                kPerStrandGateBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                        getPassGatePtr(p), B_ep, K, S, D, stepDt);
                if (m_torus.present && m_torus.outA && m_torus.outB && m_torus.maxPasses > 0) {
                    int pClamped = std::min(p, m_torus.maxPasses - 1);
                    int rO = m_torus.outRank;
                    kRmsNormBF16(m_gpu.stream, m_dPartial, nullptr, m_dNorm, B_cur * S, D, eps);
                    gpuLinearBF16(m_gpu, m_dNorm, m_torus.outA + size_t(pClamped) * rO * D, m_dTorusDeltaTmp, B_cur * S, rO, D);
                    gpuLinearBF16(m_gpu, m_dTorusDeltaTmp, m_torus.outB + size_t(pClamped) * D * rO, m_dTorusPrevPartial, B_cur * S, D, rO, stepDt, 1.0f);
                }
            }
            gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, bkBytes, m_gpu.stream);
        }

        if (mergeAt && bStart == mergeAt) {
            runStrandMerge();
        }
        if (bandStart && bStart == bandStart) {
            if (activeLoopMode == "torus" && activePasses >= 2 && inStrands) {
                gpuMemcpyD2D(m_dTorusEntry, m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
                nCommBandEntry = nCommitted;
            }
            if (m_strandEmbed) {
                kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
            }
        }

        // Boundary pre-attention routing (uses PREVIOUS committed blocks)
        if (nCommitted == 0) {
            gpuMemcpyD2D(m_dH, m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
        } else {
            const auto &Lb = m_layers[bStart];
            kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                             Lb.attnResQw, Lb.attnResWU, Lb.attnResSigma,
                             m_dH, B_cur * S, D, rEnergy, eSteps, eps);
        }

        // Commit at boundary
        gpuMemcpyD2D(m_dCommitted[nCommitted], m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);
        nCommitted++;
        gpuMemsetZero(m_dPartial, size_t(B_cur) * S * D * sizeof(uint16_t), m_gpu.stream);

        // Pass 0 execution of this block
        bool isStrandLoopBlock = (activeLoopMode == "strand" && activePasses >= 2 && inStrands &&
                                  bStart == m_cfg.torusStart && bEnd == bandEndLayer);

        for (int i = bStart; i < bEnd; ++i) {
            if (linksActive && i != bStart && m_links.count(i - 1)) runStrandLink(i - 1, 0);
            if (bandStart && i == bandStart && i != bStart && m_strandEmbed) {
                kAddPerStrandBiasBF16(m_gpu.stream, m_dPartial, m_strandEmbed, nullptr, B_ep, K, S, D, 1.0f);
            }
            runLayer(i, 0, i == bStart, !isStrandLoopBlock);
        }
        if (linksActive && m_links.count(bEnd - 1)) runStrandLink(bEnd - 1, 0);

        // Mode A ("strand"): loop individual diverged strands through [18..29] for passes 1..M-1!
        if (isStrandLoopBlock) {
            size_t bkBytes = size_t(B_cur) * S * D * sizeof(uint16_t);
            int cSlot = nCommitted - 1;
            gpuMemcpyD2D(m_dSavedCommitted[cSlot], m_dCommitted[cSlot], bkBytes, m_gpu.stream);
            gpuMemcpyD2D(m_dTorusPrevPartial, m_dPartial, bkBytes, m_gpu.stream);

            for (int p = 1; p < activePasses; ++p) {
                kSumStackBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dTorusPrevPartial, m_dStateSum, B_cur * S * D);
                kRmsScaleMatchBF16(m_gpu.stream, m_dStateSum, m_dSavedCommitted[cSlot],
                                   m_torus.bridgeNorm, getPassEmbedPtr(p),
                                   m_dTorusReentry, B_cur * S, D, eps);

                // Temporarily swap boundary source cSlot -> RMS-matched re-entry state
                gpuMemcpyD2D(m_dCommitted[cSlot], m_dTorusReentry, bkBytes, m_gpu.stream);
                gpuMemsetZero(m_dPartial, bkBytes, m_gpu.stream);

                for (int i = bStart; i < bEnd; ++i) {
                    if (linksActive && i != bStart && m_links.count(i - 1)) runStrandLink(i - 1, p);
                    runLayer(i, p, false, p == activePasses - 1);
                }
                if (linksActive && m_links.count(bEnd - 1)) runStrandLink(bEnd - 1, p);

                // Restore original boundary source and gate-blend refined delta per-strand!
                float stepDt = (m_cfg.torusEulerScale && activePasses > 1) ? (1.0f / float(activePasses - 1)) : 1.0f;
                gpuMemcpyD2D(m_dCommitted[cSlot], m_dSavedCommitted[cSlot], bkBytes, m_gpu.stream);
                kPerStrandGateBlendBF16(m_gpu.stream, m_dTorusPrevPartial, m_dPartial,
                                        getPassGatePtr(p), B_ep, K, S, D, stepDt);
                if (m_torus.present && m_torus.outA && m_torus.outB && m_torus.maxPasses > 0) {
                    int pClamped = std::min(p, m_torus.maxPasses - 1);
                    int rO = m_torus.outRank;
                    kRmsNormBF16(m_gpu.stream, m_dPartial, nullptr, m_dNorm, B_cur * S, D, eps);
                    gpuLinearBF16(m_gpu, m_dNorm, m_torus.outA + size_t(pClamped) * rO * D, m_dTorusDeltaTmp, B_cur * S, rO, D);
                    gpuLinearBF16(m_gpu, m_dTorusDeltaTmp, m_torus.outB + size_t(pClamped) * D * rO, m_dTorusPrevPartial, B_cur * S, D, rO, stepDt, 1.0f);
                }
            }
            gpuMemcpyD2D(m_dPartial, m_dTorusPrevPartial, bkBytes, m_gpu.stream);
        }
    }

    // ── Final Routing + Final RMSNorm ─────────────────────────────────────────
    int N_out = B_cur * S;
    kEnergyRouteBF16(m_gpu.stream, m_dCommitted, nCommitted, m_dPartial,
                     m_finalResQw, m_finalResWU, m_finalResSigma,
                     m_dH, N_out, D, rEnergy, eSteps, eps);
    kRmsNormBF16(m_gpu.stream, m_dH, m_finalNormW, m_dNorm, N_out, D, eps);

    // Copy final hidden states to host (BF16 -> F32)
    std::vector<uint16_t> hBf(size_t(N_out) * D);
    gpuMemcpyD2H(hBf.data(), m_dNorm, hBf.size() * sizeof(uint16_t), m_gpu.stream);

    // Compute LM head logits for the LAST token of each row [B_cur, V] (FP32)
    for (int b = 0; b < B_cur; ++b) {
        const uint16_t *hLastDev = m_dNorm + (size_t(b) * S + (S - 1)) * D;
        gpuLinearBF16ToF32(m_gpu, hLastDev, m_embedW, m_dLogits + size_t(b) * m_cfg.vocabSize,
                           1, m_cfg.vocabSize, D);
    }
    out.logitsLast.resize(size_t(B_cur) * m_cfg.vocabSize);
    gpuMemcpyD2H(out.logitsLast.data(), m_dLogits, out.logitsLast.size() * sizeof(float), m_gpu.stream);
    gpuSync(m_gpu.stream);

    out.hiddenLast.resize(hBf.size());
    for (size_t idx = 0; idx < hBf.size(); ++idx) out.hiddenLast[idx] = bf16ToFloat(hBf[idx]);

    return true;
}

// ── Sampling & Geometric Health ───────────────────────────────────────────────

BraidEngine::SampleResult BraidEngine::sampleNextToken(const float *logits, int V,
                                                       float temperature, int topK, float topP, float minP,
                                                       float repPenalty, const std::vector<int32_t> &seen,
                                                       uint64_t &rngState) const {
    std::vector<float> lg(logits, logits + V);

    if (repPenalty > 1.0f && !seen.empty()) {
        for (int32_t id : seen) {
            if (id >= 0 && id < V) {
                if (lg[id] > 0.0f) lg[id] /= repPenalty;
                else lg[id] *= repPenalty;
            }
        }
    }

    // Compute raw entropy & top prob (pre-temperature for diagnostic clarity)
    float maxL = *std::max_element(lg.begin(), lg.end());
    double sumE = 0.0;
    for (int i = 0; i < V; ++i) sumE += std::exp(double(lg[i] - maxL));
    double ent = 0.0;
    double topPVal = 0.0;
    int argmax = 0;
    for (int i = 0; i < V; ++i) {
        double p = std::exp(double(lg[i] - maxL)) / sumE;
        if (p > topPVal) { topPVal = p; argmax = i; }
        if (p > 1e-12) ent -= p * std::log(p);
    }

    SampleResult res;
    res.entropy = float(ent);
    res.topProb = float(topPVal);

    if (temperature <= 1e-5f) {
        res.tokenId = argmax;
        return res;
    }

    float invT = 1.0f / temperature;
    maxL = -1e30f;
    for (int i = 0; i < V; ++i) {
        lg[i] *= invT;
        if (lg[i] > maxL) maxL = lg[i];
    }

    std::vector<std::pair<float, int>> items;
    items.reserve(256);
    float sumP = 0.0f;
    std::vector<float> probs(V);
    float pMax = 0.0f;
    for (int i = 0; i < V; ++i) {
        float p = std::exp(lg[i] - maxL);
        probs[i] = p;
        sumP += p;
        if (p > pMax) pMax = p;
    }
    float thresh = (minP > 0.0f) ? (minP * pMax) : 0.0f;
    for (int i = 0; i < V; ++i) {
        if (probs[i] >= thresh && probs[i] > 1e-9f * sumP) {
            items.push_back({probs[i] / sumP, i});
        }
    }
    std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    if (topK > 0 && int(items.size()) > topK) items.resize(topK);
    if (topP > 0.0f && topP < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < items.size(); ++keep) {
            cum += items[keep].first;
            if (cum >= topP) { keep++; break; }
        }
        if (keep < items.size() && keep > 0) items.resize(keep);
    }

    float renorm = 0.0f;
    for (const auto &it : items) renorm += it.first;
    float r = randUniform01(rngState) * renorm;
    float acc = 0.0f;
    res.tokenId = items.empty() ? argmax : items.back().second;
    for (const auto &it : items) {
        acc += it.first;
        if (r <= acc) { res.tokenId = it.second; break; }
    }
    return res;
}

QJsonObject BraidEngine::computeHealth(const std::vector<float> &vecs, int N, int D) {
    QJsonObject o;
    if (N < 2 || D <= 0) {
        o["rankme"] = 1.0;
        o["anisotropy"] = 0.0;
        return o;
    }
    // Mean pairwise cosine (anisotropy)
    std::vector<float> norms(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int d = 0; d < D; ++d) { double v = vecs[size_t(i) * D + d]; s += v * v; }
        norms[i] = float(std::sqrt(s + 1e-12));
    }
    double cosSum = 0.0;
    int pairs = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += double(vecs[size_t(i) * D + d]) * vecs[size_t(j) * D + d];
            cosSum += dot / (double(norms[i]) * norms[j]);
            pairs++;
        }
    }
    double aniso = (pairs > 0) ? (cosSum / pairs) : 0.0;

    // Gram matrix G[N, N] = X X^T, Jacobi eigenvalues -> singular values -> RankMe = exp(-sum p_i log p_i)
    int M = std::min(N, 64);
    std::vector<double> G(M * M, 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = i; j < M; ++j) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += double(vecs[size_t(i) * D + d]) * vecs[size_t(j) * D + d];
            G[i * M + j] = G[j * M + i] = dot;
        }
    }
    // Symmetric Jacobi eigendecomposition
    for (int iter = 0; iter < 50 * M; ++iter) {
        int p = 0, q = 1;
        double maxOff = 0.0;
        for (int i = 0; i < M; ++i) {
            for (int j = i + 1; j < M; ++j) {
                double v = std::fabs(G[i * M + j]);
                if (v > maxOff) { maxOff = v; p = i; q = j; }
            }
        }
        if (maxOff < 1e-9) break;
        double app = G[p * M + p], aqq = G[q * M + q], apq = G[p * M + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        G[p * M + p] = app - t * apq;
        G[q * M + q] = aqq + t * apq;
        G[p * M + q] = G[q * M + p] = 0.0;
        for (int r = 0; r < M; ++r) {
            if (r == p || r == q) continue;
            double arp = G[r * M + p], arq = G[r * M + q];
            G[r * M + p] = G[p * M + r] = c * arp - s * arq;
            G[r * M + q] = G[q * M + r] = s * arp + c * arq;
        }
    }
    std::vector<double> sv;
    double svSum = 0.0;
    for (int i = 0; i < M; ++i) {
        double ev = std::max(0.0, G[i * M + i]);
        double s = std::sqrt(ev);
        sv.push_back(s);
        svSum += s;
    }
    double ent = 0.0;
    if (svSum > 1e-12) {
        for (double s : sv) {
            double p = s / svSum;
            if (p > 1e-12) ent -= p * std::log(p);
        }
    }
    o["rankme"] = std::round(std::exp(ent) * 100.0) / 100.0;
    o["anisotropy"] = std::round(aniso * 1000.0) / 1000.0;
    return o;
}

// ── State JSON ────────────────────────────────────────────────────────────────

QJsonObject BraidEngine::formatLinkMassJson(const std::unordered_map<int, std::vector<std::vector<float>>> &lm) const {
    QJsonObject out;
    for (const auto &kv : lm) {
        QJsonArray bySrc;
        QJsonArray nullArr;
        for (const auto &r : kv.second) {
            if (r.empty()) continue;
            QJsonArray ja;
            for (size_t c = 0; c + 1 < r.size(); ++c) {
                ja.append(std::round(double(r[c]) * 10000.0) / 10000.0);
            }
            bySrc.append(ja);
            nullArr.append(std::round(double(r.back()) * 10000.0) / 10000.0);
        }
        double ws = 0.0;
        auto lit = m_links.find(kv.first);
        if (lit != m_links.end()) ws = std::tanh(double(lit->second.alpha));
        QJsonObject entry;
        entry["by_source"] = bySrc;
        entry["null"] = nullArr;
        entry["write_size"] = std::round(ws * 10000.0) / 10000.0;
        out[QString::number(kv.first)] = entry;
    }
    return out;
}

QJsonObject BraidEngine::stateJson() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    QJsonObject o;
    o["loaded"] = m_loaded;
    o["backend"] = "native-cuda";
    o["revision"] = QString::fromStdString(m_revision);
    o["model_path"] = QString::fromStdString(m_modelPath);
    o["device"] = QString::fromStdString(m_gpu.deviceName);
    o["vram_used_mb"] = int((m_gpu.totalMemBytes - m_gpu.freeMemBytes) / (1024 * 1024));
    o["vram_total_mb"] = int(m_gpu.totalMemBytes / (1024 * 1024));
    o["strand_k"] = m_cfg.strandK;
    o["strand_k_grown"] = m_cfg.strandKGrown;
    o["num_layers"] = m_cfg.numLayers;
    o["hidden_size"] = m_cfg.hiddenSize;
    o["torus_mode"] = QString::fromStdString(m_cfg.torusMode);
    o["torus_passes"] = m_cfg.torusPasses;
    o["torus_present"] = m_torus.present;
    o["torus_euler_scale"] = m_cfg.torusEulerScale;
    if (m_torus.present && !m_torus.passGateHost.empty()) {
        QJsonArray ga;
        for (float g : m_torus.passGateHost) ga.append(std::round(double(std::tanh(g)) * 10000.0) / 10000.0);
        o["torus_gates"] = ga;
    }

    QJsonArray al;
    for (const auto &a : m_aliases) al.append(QString::fromStdString(a));
    o["aliases"] = al;

    QJsonArray ll;
    for (int l : m_cfg.strandLinkLayers) ll.append(l);
    o["link_layers"] = ll;

    QJsonObject ctrl;
    ctrl["strand_cut"] = m_ctrl.strandCut;
    ctrl["strand_delta_off"] = m_ctrl.strandDeltaOff;
    ctrl["energy_steps"] = m_ctrl.energySteps;
    ctrl["loop_passes"] = (m_ctrl.loopPasses > 0) ? m_ctrl.loopPasses : m_cfg.torusPasses;
    ctrl["loop_mode"] = QString::fromStdString(!m_ctrl.loopMode.empty() ? m_ctrl.loopMode : m_cfg.torusMode);
    QJsonArray vo;
    for (int x : m_ctrl.valueOff) vo.append(x);
    ctrl["value_off"] = vo;
    QJsonArray pr;
    for (int x : m_ctrl.present) pr.append(x);
    ctrl["present"] = pr;
    QJsonArray mx;
    for (float x : m_ctrl.mix) mx.append(double(x));
    ctrl["mix"] = mx;
    QJsonArray hr;
    for (const auto &row : m_ctrl.hear) {
        QJsonArray jr;
        for (float v : row) jr.append(double(v));
        hr.append(jr);
    }
    ctrl["strand_hear"] = hr;
    ctrl["v7"] = m_ctrl.v7;
    ctrl["vrep"] = m_ctrl.vrep;
    ctrl["vmargin"] = m_ctrl.vmargin;
    ctrl["veos"] = m_ctrl.veos;
    ctrl["lever_k"] = m_ctrl.leverK;
    ctrl["lever_n"] = m_ctrl.leverN;
    ctrl["lever_s"] = m_ctrl.leverS;
    o["control"] = ctrl;

    o["last_link_mass"] = m_lastLinkMass;
    o["telemetry"] = m_lastTelemetry;
    o["models"] = listAvailableModels();
    o["affect_ready"] = m_affectLoaded;
    o["egv_ready"] = m_egvLoaded;
    return o;
}

// ── [1] WEAVE: KV-Cached Fronted / Plain Generation ───────────────────────────

QJsonObject BraidEngine::runWeave(const QJsonObject &req,
                                  std::function<void(const QJsonObject &)> tokenCb) {
    std::lock_guard<std::mutex> lk(m_mutex);
    QJsonObject res;
    if (!m_loaded) {
        res["error"] = "No model loaded";
        return res;
    }

    std::string prompt = req.value("prompt").toString().toStdString();
    std::string mode = req.value("mode").toString("fronted").toStdString();
    int maxTokens = std::clamp(req.value("max_tokens").toInt(80), 1, 512);
    float temperature = float(req.value("temperature").toDouble(0.7));
    int topK = req.value("top_k").toInt(40);
    float topP = float(req.value("top_p").toDouble(0.92));
    float minP = float(req.value("min_p").toDouble(0.05));
    float repPenalty = float(req.value("repetition_penalty").toDouble(1.15));
    uint64_t seed = uint64_t(req.value("seed").toInt(42));
    if (seed == 0) seed = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());

    std::vector<int32_t> promptIds = m_tok.encode(prompt);
    if (promptIds.empty()) promptIds.push_back(m_tok.bosId());
    const int K = m_cfg.strandK;
    const bool fronted = (mode != "plain" && K > 0);
    const int B_in = fronted ? K : 1;

    auto t0 = std::chrono::steady_clock::now();
    resetKvCache();

    // 1. Prefill prompt once (with KV cache populated across all 40L + 6 StrandLinks!)
    std::vector<int32_t> preIds;
    preIds.reserve(size_t(B_in) * promptIds.size());
    for (int r = 0; r < B_in; ++r) preIds.insert(preIds.end(), promptIds.begin(), promptIds.end());

    ForwardOptions opts;
    opts.useStrands = fronted;
    opts.mergeMid = fronted;
    opts.useKvCache = true;
    opts.posOffset = 0;
    opts.promptLen = int(promptIds.size());
    opts.recordMass = (maxTokens == 1 && fronted);

    ForwardOutput out;
    std::string err;
    if (!forward(preIds, B_in, int(promptIds.size()), {}, {}, opts, out, &err)) {
        res["error"] = QString::fromStdString(err);
        return res;
    }

    QJsonArray tokensArr;
    std::vector<int> leadCounts(std::max(1, K), 0);
    std::vector<int32_t> generated;
    std::string fullGenText;
    std::vector<float> finalHiddenAccum;
    int pos = int(promptIds.size());

    for (int step = 0; step < maxTokens; ++step) {
        auto sr = sampleNextToken(out.logitsLast.data(), m_cfg.vocabSize,
                                  temperature, topK, topP, minP, repPenalty, generated, seed);
        if (sr.tokenId == m_tok.eosId()) break;

        QJsonArray wArr;
        int lead = 0;
        if (fronted && !out.mergeW.empty()) {
            int lastOff = (int(out.mergeW.size()) / K - 1) * K;
            float best = -1.0f;
            for (int k = 0; k < K; ++k) {
                float w = out.mergeW[lastOff + k];
                wArr.append(std::round(double(w) * 10000.0) / 10000.0);
                if (w > best) { best = w; lead = k; }
            }
        } else {
            wArr.append(1.0);
            for (int k = 1; k < K; ++k) wArr.append(0.0);
        }
        if (lead < int(leadCounts.size())) leadCounts[lead]++;

        std::string tokText = m_tok.decodeOne(sr.tokenId);
        fullGenText += tokText;
        generated.push_back(sr.tokenId);

        // Save last token hidden vector for health telemetry
        size_t hOff = out.hiddenLast.size() - size_t(m_cfg.hiddenSize);
        finalHiddenAccum.insert(finalHiddenAccum.end(),
                                out.hiddenLast.begin() + hOff, out.hiddenLast.end());

        QJsonObject tokObj;
        tokObj["id"] = sr.tokenId;
        tokObj["text"] = QString::fromStdString(tokText);
        tokObj["lead"] = lead;
        tokObj["weights"] = wArr;
        tokObj["entropy"] = std::round(double(sr.entropy) * 1000.0) / 1000.0;
        tokObj["top_prob"] = std::round(double(sr.topProb) * 1000.0) / 1000.0;
        tokensArr.append(tokObj);
        if (tokenCb) tokenCb(tokObj);

        if (step + 1 >= maxTokens) break;

        // 2. Single-token O(T) KV-cached decode step!
        std::vector<int32_t> stepIds(B_in, sr.tokenId);
        ForwardOptions sOpts;
        sOpts.useStrands = fronted;
        sOpts.mergeMid = fronted;
        sOpts.useKvCache = true;
        sOpts.posOffset = pos;
        sOpts.promptLen = int(promptIds.size());
        sOpts.recordMass = (step + 2 >= maxTokens) && fronted;

        if (!forward(stepIds, B_in, 1, {}, {}, sOpts, out, &err)) {
            res["error"] = QString::fromStdString(err);
            break;
        }
        pos++;
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsedSec = std::chrono::duration<double>(t1 - t0).count();
    double tokPerSec = (elapsedSec > 1e-6) ? (double(generated.size()) / elapsedSec) : 0.0;

    if (!out.linkMass.empty()) {
        m_lastLinkMass = formatLinkMassJson(out.linkMass);
    }
    QJsonObject health = computeHealth(finalHiddenAccum, int(generated.size()), m_cfg.hiddenSize);
    health["tok_per_s"] = std::round(tokPerSec * 10.0) / 10.0;
    health["elapsed_ms"] = int(elapsedSec * 1000.0);
    m_lastTelemetry = health;

    QJsonArray lcArr;
    for (int c : leadCounts) lcArr.append(c);

    res["text"] = QString::fromStdString(fullGenText);
    res["tokens"] = tokensArr;
    res["lead_counts"] = lcArr;
    res["tok_per_s"] = health["tok_per_s"];
    res["elapsed_ms"] = health["elapsed_ms"];
    res["health"] = health;
    res["link_mass"] = m_lastLinkMass;
    return res;
}

// ── [2] SELVES: Multi-Self Memory Lab ─────────────────────────────────────────

QJsonObject BraidEngine::runSelves(const QJsonObject &req) {
    std::lock_guard<std::mutex> lk(m_mutex);
    QJsonObject res;
    if (!m_loaded || m_cfg.strandK <= 0) {
        res["error"] = "No strand model loaded";
        return res;
    }

    const int K = m_cfg.strandK;
    std::string trunk = req.value("trunk").toString().toStdString();
    QJsonArray selvesIn = req.value("selves").toArray();
    int topN = std::clamp(req.value("top_k_predictions").toInt(8), 1, 20);
    int contTokens = std::clamp(req.value("continue_tokens").toInt(req.value("generate_tokens").toInt(0)), 0, 128);
    float temperature = float(req.value("temperature").toDouble(0.0));

    std::vector<int32_t> trunkIds = trunk.empty() ? std::vector<int32_t>{} : m_tok.encode(trunk);

    std::vector<std::vector<int32_t>> rowsIds(K);
    std::vector<std::vector<int32_t>> rowsTicks(K);
    int maxLen = 1;

    for (int k = 0; k < K; ++k) {
        QJsonObject entry = (k < selvesIn.size()) ? selvesIn[k].toObject() : QJsonObject{};
        std::string txt = entry.value("text").toString().toStdString();
        int tk = entry.value("tick").toInt(0);
        std::vector<int32_t> bIds = txt.empty() ? std::vector<int32_t>{} : m_tok.encode(txt);

        rowsIds[k] = trunkIds;
        rowsIds[k].insert(rowsIds[k].end(), bIds.begin(), bIds.end());
        rowsTicks[k].assign(trunkIds.size(), -1);
        rowsTicks[k].insert(rowsTicks[k].end(), bIds.size(), tk);
        if (rowsIds[k].empty()) {
            rowsIds[k].push_back(m_tok.bosId());
            rowsTicks[k].push_back(tk);
        }
        maxLen = std::max(maxLen, int(rowsIds[k].size()));
    }

    auto t0 = std::chrono::steady_clock::now();

    // Right-pad rows to maxLen (valid=0 for pad)
    std::vector<int32_t> flatIds(size_t(K) * maxLen, m_tok.eosId());
    std::vector<int32_t> flatTicks(size_t(K) * maxLen, 0);
    std::vector<int32_t> flatValid(size_t(K) * maxLen, 0);
    for (int k = 0; k < K; ++k) {
        for (size_t i = 0; i < rowsIds[k].size(); ++i) {
            flatIds[size_t(k) * maxLen + i] = rowsIds[k][i];
            flatTicks[size_t(k) * maxLen + i] = rowsTicks[k][i];
            flatValid[size_t(k) * maxLen + i] = 1;
        }
    }

    resetKvCache();
    ForwardOptions opts;
    opts.useStrands = true;
    opts.mergeMid = false;
    opts.recordMass = true;
    opts.useKvCache = false;

    ForwardOutput out;
    std::string err;
    if (!forward(flatIds, K, maxLen, flatTicks, flatValid, opts, out, &err)) {
        res["error"] = QString::fromStdString(err);
        return res;
    }

    // Extract each strand's final-valid-position hidden state -> exact LM head logits!
    const int D = m_cfg.hiddenSize;
    const int V = m_cfg.vocabSize;
    std::vector<float> finalVecs(size_t(K) * D);
    std::vector<uint16_t> finalBf(size_t(K) * D);
    for (int k = 0; k < K; ++k) {
        int lastPos = int(rowsIds[k].size()) - 1;
        size_t off = (size_t(k) * maxLen + lastPos) * D;
        for (int d = 0; d < D; ++d) {
            float v = out.hiddenLast[off + d];
            finalVecs[size_t(k) * D + d] = v;
            finalBf[size_t(k) * D + d] = floatToBf16(v);
        }
    }
    gpuMemcpyH2D(m_dH, finalBf.data(), finalBf.size() * sizeof(uint16_t), m_gpu.stream);
    gpuLinearBF16ToF32(m_gpu, m_dH, m_embedW, m_dLogits, K, V, D);
    std::vector<float> logitsK(size_t(K) * V);
    gpuMemcpyD2H(logitsK.data(), m_dLogits, logitsK.size() * sizeof(float), m_gpu.stream);
    gpuSync(m_gpu.stream);

    // Optional parallel continuation
    std::vector<std::string> continuations(K);
    if (contTokens > 0) {
        uint64_t rng = 42;
        auto curIds = rowsIds;
        auto curTicks = rowsTicks;
        for (int step = 0; step < contTokens; ++step) {
            // Sample next token for each strand from current logitsK
            int newMax = 1;
            for (int k = 0; k < K; ++k) {
                auto sr = sampleNextToken(logitsK.data() + size_t(k) * V, V, temperature, 40, 0.92f, 0.05f, 1.15f, {}, rng);
                if (sr.tokenId != m_tok.eosId()) {
                    continuations[k] += m_tok.decodeOne(sr.tokenId);
                    curIds[k].push_back(sr.tokenId);
                    curTicks[k].push_back(curTicks[k].back());
                }
                newMax = std::max(newMax, int(curIds[k].size()));
            }
            if (step + 1 >= contTokens) break;

            std::vector<int32_t> fIds(size_t(K) * newMax, m_tok.eosId());
            std::vector<int32_t> fTks(size_t(K) * newMax, 0);
            std::vector<int32_t> fVld(size_t(K) * newMax, 0);
            for (int k = 0; k < K; ++k) {
                for (size_t i = 0; i < curIds[k].size(); ++i) {
                    fIds[size_t(k) * newMax + i] = curIds[k][i];
                    fTks[size_t(k) * newMax + i] = curTicks[k][i];
                    fVld[size_t(k) * newMax + i] = 1;
                }
            }
            ForwardOptions cOpts;
            cOpts.useStrands = true;
            cOpts.mergeMid = false;
            ForwardOutput cOut;
            if (!forward(fIds, K, newMax, fTks, fVld, cOpts, cOut, &err)) break;

            for (int k = 0; k < K; ++k) {
                int lp = int(curIds[k].size()) - 1;
                size_t off = (size_t(k) * newMax + lp) * D;
                for (int d = 0; d < D; ++d) finalBf[size_t(k) * D + d] = floatToBf16(cOut.hiddenLast[off + d]);
            }
            gpuMemcpyH2D(m_dH, finalBf.data(), finalBf.size() * sizeof(uint16_t), m_gpu.stream);
            gpuLinearBF16ToF32(m_gpu, m_dH, m_embedW, m_dLogits, K, V, D);
            gpuMemcpyD2H(logitsK.data(), m_dLogits, logitsK.size() * sizeof(float), m_gpu.stream);
            gpuSync(m_gpu.stream);
        }
    }

    QJsonArray selvesOut;
    for (int k = 0; k < K; ++k) {
        const float *lg = logitsK.data() + size_t(k) * V;
        float maxL = *std::max_element(lg, lg + V);
        double sumE = 0.0;
        for (int v = 0; v < V; ++v) sumE += std::exp(double(lg[v] - maxL));
        std::vector<std::pair<float, int>> top;
        top.reserve(V);
        double ent = 0.0;
        for (int v = 0; v < V; ++v) {
            double p = std::exp(double(lg[v] - maxL)) / sumE;
            if (p > 1e-12) ent -= p * std::log(p);
            if (p > 1e-4) top.push_back({float(p), v});
        }
        std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        if (int(top.size()) > topN) top.resize(topN);

        QJsonArray preds;
        for (const auto &it : top) {
            QJsonObject po;
            po["id"] = it.second;
            po["token"] = QString::fromStdString(m_tok.decodeOne(it.second));
            po["prob"] = std::round(double(it.first) * 10000.0) / 10000.0;
            preds.append(po);
        }

        QJsonObject so;
        so["strand"] = k;
        so["alias"] = QString::fromStdString(k < int(m_aliases.size()) ? m_aliases[k] : ("S" + std::to_string(k)));
        so["tick"] = rowsTicks[k].back();
        so["n_tokens"] = int(rowsIds[k].size());
        so["entropy"] = std::round(ent * 1000.0) / 1000.0;
        so["top_predictions"] = preds;
        so["top_k"] = preds;
        so["continuation"] = QString::fromStdString(continuations[k]);
        so["generated"] = QString::fromStdString(continuations[k]);
        selvesOut.append(so);
    }

    auto t1 = std::chrono::steady_clock::now();
    m_lastLinkMass = formatLinkMassJson(out.linkMass);
    QJsonObject health = computeHealth(finalVecs, K, D);
    health["elapsed_ms"] = int(std::chrono::duration<double, std::milli>(t1 - t0).count());
    m_lastTelemetry = health;

    res["selves"] = selvesOut;
    res["link_mass"] = m_lastLinkMass;
    res["health"] = health;
    res["elapsed_ms"] = health["elapsed_ms"];
    return res;
}

// ── [1] WEAVE 4-Way Lesion Matrix ─────────────────────────────────────────────

QJsonObject BraidEngine::runLesion(const QJsonObject &req) {
    QJsonObject res;
    if (!m_loaded) {
        res["error"] = "No model loaded";
        return res;
    }

    ControlState saved = controlState();
    QJsonArray results;

    struct Cond { const char *name; const char *desc; bool plain; bool cut; bool deltaOff; };
    const Cond conds[] = {
        {"live",      "Full braided model (deltas + links + merge)", false, false, false},
        {"cut",       "Links cut (no cross-strand reading)",         false, true,  false},
        {"no_deltas", "Private deltas off (shared trunk + links)",   false, false, true},
        {"plain",     "Plain single trunk (no strands)",             true,  true,  true},
    };

    QJsonObject runsMap;
    QString promptStr = req.value("prompt").toString();

    for (const auto &c : conds) {
        QJsonObject patch;
        patch["strand_cut"] = c.cut;
        patch["strand_delta_off"] = c.deltaOff;
        setControl(patch);

        QJsonObject wReq = req;
        wReq["mode"] = c.plain ? "plain" : "fronted";
        if (!wReq.contains("temperature")) wReq["temperature"] = 0.0;
        if (!wReq.contains("max_tokens")) wReq["max_tokens"] = 48;
        QJsonObject wOut = runWeave(wReq);

        // Count lead switches
        int switches = 0;
        int prevLead = -1;
        for (const QJsonValue &tv : wOut.value("tokens").toArray()) {
            int ld = tv.toObject().value("lead").toInt();
            if (prevLead >= 0 && ld != prevLead) switches++;
            prevLead = ld;
        }

        QJsonObject entry;
        entry["condition"] = c.name;
        entry["description"] = c.desc;
        entry["prompt"] = promptStr;
        entry["text"] = wOut["text"];
        entry["generated"] = wOut["text"];
        entry["tokens"] = wOut["tokens"];
        entry["lead_counts"] = wOut["lead_counts"];
        entry["switches"] = switches;
        entry["tok_per_s"] = wOut["tok_per_s"];
        results.append(entry);
        runsMap[c.name] = entry;
    }

    // Restore control state
    {
        std::lock_guard<std::mutex> lk(m_mutex);
        m_ctrl = saved;
        m_hearDirty = true;
    }
    res["conditions"] = results;
    res["runs"] = runsMap;
    return res;
}

} // namespace braid
