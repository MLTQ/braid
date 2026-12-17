#include "backend.h"

#include <QClipboard>
#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusObjectPath>
#include <QDBusReply>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMetaObject>
#include <QUrl>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {
QString findBraidRoot() {
    const QString env = qEnvironmentVariable("BRAID_HOME");
    if (!env.isEmpty() && QDir(env).exists())
        return QDir(env).canonicalPath();
    const QStringList candidates = {
        QDir::homePath() + "/Code/Braid",
        QDir::homePath() + "/.local/share/braid",
        QCoreApplication::applicationDirPath() + "/../..",
        QCoreApplication::applicationDirPath() + "/..",
    };
    for (const QString &c : candidates) {
        if (QDir(c + "/checkpoints").exists() || QFileInfo::exists(c + "/README.md"))
            return QDir(c).canonicalPath();
    }
    const QString fallback = QDir::homePath() + "/.local/share/braid";
    QDir().mkpath(fallback);
    return fallback;
}
} // namespace

BraidBackend::BraidBackend(QObject *parent)
    : QObject(parent),
      m_engine(std::make_unique<braid::BraidEngine>()),
      m_httpApi(std::make_unique<braid::EmbeddedHttpApi>(m_engine.get())),
      m_projectRoot(findBraidRoot()) {
    ensureArraysForK(5);

    // Default 8-axis catalog so [8] AFFECT renders immediately
    const QList<QVariantMap> defaultAxes = {
        {{"id", "warmth"},     {"name", "WARMTH"},     {"pos", "warm · empathetic"},     {"neg", "cold · detached"},       {"color", "#fb923c"}},
        {{"id", "curiosity"},  {"name", "CURIOSITY"},  {"pos", "inquisitive · wondering"},{"neg", "dismissive · incurious"},{"color", "#38bdf8"}},
        {{"id", "urgency"},    {"name", "URGENCY"},    {"pos", "urgent · tense"},        {"neg", "calm · unhurried"},      {"color", "#f87171"}},
        {{"id", "playful"},    {"name", "PLAYFUL"},    {"pos", "playful · witty"},       {"neg", "solemn · formal"},       {"color", "#fbbf24"}},
        {{"id", "certainty"},  {"name", "CERTAINTY"},  {"pos", "decisive · certain"},    {"neg", "hesitant · doubtful"},   {"color", "#34d399"}},
        {{"id", "melancholy"}, {"name", "MELANCHOLY"}, {"pos", "wistful · elegiac"},     {"neg", "bright · buoyant"},      {"color", "#a78bfa"}},
        {{"id", "poetic"},     {"name", "POETIC"},     {"pos", "lyrical · dreamy"},      {"neg", "terse · clinical"},      {"color", "#f472b6"}},
        {{"id", "defiance"},   {"name", "DEFIANCE"},   {"pos", "sharp · contrarian"},    {"neg", "gentle · conciliatory"}, {"color", "#2dd4bf"}},
    };
    for (const auto &ax : defaultAxes)
        m_affectAxes.append(ax);

    m_engine->setLogCallback([this](const std::string &msg) {
        const QString qmsg = QString::fromStdString("[braid-cuda] " + msg);
        QMetaObject::invokeMethod(this, [this, qmsg]() { appendLog(qmsg); }, Qt::QueuedConnection);
    });
    m_httpApi->setLogCallback([this](const QString &msg) {
        appendLog("[braid-api] " + msg);
    });

    // Dedicated GPU worker thread
    m_worker = std::thread([this]() {
        while (true) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(m_qMutex);
                m_qCv.wait(lk, [this]() { return m_workerQuit || !m_jobQueue.empty(); });
                if (m_workerQuit && m_jobQueue.empty()) break;
                job = std::move(m_jobQueue.front());
                m_jobQueue.pop_front();
            }
            if (job) job();
        }
    });

    // GPU telemetry via nvidia-smi
    connect(&m_gpuProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus status) {
        if (code != 0 || status != QProcess::NormalExit)
            return;
        const QString out = QString::fromUtf8(m_gpuProc.readAllStandardOutput()).trimmed();
        QVariantList gpus;
        for (const QString &line : out.split('\n', Qt::SkipEmptyParts)) {
            const QStringList p = line.split(',');
            if (p.size() < 6) continue;
            QVariantMap g;
            g["index"] = p[0].trimmed().toInt();
            g["name"] = p[1].trimmed();
            g["usedGb"] = p[2].trimmed().toDouble() / 1024.0;
            g["totalGb"] = p[3].trimmed().toDouble() / 1024.0;
            g["tempC"] = p[4].trimmed().toInt();
            g["powerW"] = int(std::round(p[5].trimmed().toDouble()));
            gpus.append(g);
        }
        m_gpuInfo = gpus;
        emit gpuChanged();
    });

    m_gpuTimer.setInterval(2000);
    connect(&m_gpuTimer, &QTimer::timeout, this, &BraidBackend::pollGpus);
    m_gpuTimer.start();
    pollGpus();
    scanLocalModels();

    // Auto-select our Euler multi-filament torus checkpoint on startup when present
    if (QFileInfo::exists(m_projectRoot + "/checkpoints/euler-strand-8p/model.safetensors")) {
        m_revision = "local:euler-strand-8p";
        m_loopPasses = 8;
        m_loopMode = "strand";
        m_torusPresent = true;
        m_torusEulerScale = true;
    }

    m_strandsDebounce.setSingleShot(true);
    m_strandsDebounce.setInterval(40);
    connect(&m_strandsDebounce, &QTimer::timeout, this, &BraidBackend::pushStrandsState);

    m_leversDebounce.setSingleShot(true);
    m_leversDebounce.setInterval(40);
    connect(&m_leversDebounce, &QTimer::timeout, this, &BraidBackend::pushLeversState);

    m_affectDebounce.setSingleShot(true);
    m_affectDebounce.setInterval(40);
    connect(&m_affectDebounce, &QTimer::timeout, this, &BraidBackend::pushAffectState);

    appendLog("[braid] Native C++/CUDA single-binary engine ready. Project root: " + m_projectRoot);
}

BraidBackend::~BraidBackend() {
    m_growCancel.store(true);
    m_httpApi->stop();
    {
        std::lock_guard<std::mutex> lk(m_qMutex);
        m_workerQuit = true;
    }
    m_qCv.notify_all();
    if (m_worker.joinable()) m_worker.join();
    if (m_engine) m_engine->shutdown();
    if (m_gpuProc.state() != QProcess::NotRunning) {
        m_gpuProc.kill();
        m_gpuProc.waitForFinished(500);
    }
}

void BraidBackend::enqueueGpuJob(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lk(m_qMutex);
        m_jobQueue.push_back(std::move(fn));
    }
    m_qCv.notify_one();
}

void BraidBackend::ensureArraysForK(int k) {
    k = std::max(1, k);
    if (m_mixWeights.size() != k) {
        m_mixWeights.clear();
        for (int i = 0; i < k; ++i) m_mixWeights.append(1.0 / double(k));
    }
    if (m_presentMask.size() != k) {
        m_presentMask.clear();
        for (int i = 0; i < k; ++i) m_presentMask.append(true);
    }
    if (m_valueOffMask.size() != k) {
        m_valueOffMask.clear();
        for (int i = 0; i < k; ++i) m_valueOffMask.append(false);
    }
    if (m_hearMatrix.size() != k) {
        m_hearMatrix.clear();
        for (int r = 0; r < k; ++r) {
            QVariantList row;
            for (int s = 0; s < k; ++s) row.append(1);
            m_hearMatrix.append(QVariant(row));
        }
    }
}

QString BraidBackend::launchCommand() const {
    return QString("braid --serve --host %1 --port %2 --revision %3")
        .arg(m_host).arg(m_port).arg(m_revision);
}

QString BraidBackend::voiceSummary() const {
    if (m_mixAuto) {
        int nPres = 0;
        for (const QVariant &v : m_presentMask)
            if (v.toBool()) ++nPres;
        if (nPres < m_strandK)
            return QString("AUTO (%1/%2)").arg(nPres).arg(m_strandK);
        return "VOICE AUTO";
    }
    int best = 0;
    double bestV = -1.0;
    double sum = 0.0;
    for (int i = 0; i < m_mixWeights.size(); ++i) {
        double v = m_mixWeights[i].toDouble();
        sum += v;
        if (v > bestV) { bestV = v; best = i; }
    }
    if (sum > 0 && bestV / sum > 0.99) return QString("SOLO S%1").arg(best);
    return QString("MIX S%1 %2%").arg(best).arg(int(std::round(100.0 * bestV / std::max(1e-6, sum))));
}

int BraidBackend::activeLeverCount() const {
    int c = 0;
    if (std::abs(m_doseV7) >= 1e-4) ++c;
    if (std::abs(m_doseVrep) >= 1e-4) ++c;
    if (std::abs(m_doseVmargin) >= 1e-4) ++c;
    if (std::abs(m_doseVeos) >= 1e-4) ++c;
    return c;
}

void BraidBackend::appendLog(const QString &line) {
    if (!m_logs.isEmpty()) m_logs.append('\n');
    m_logs.append(line);
    if (m_logs.size() > 64000) m_logs = m_logs.right(48000);
    emit logsChanged();
}

void BraidBackend::scanLocalModels() {
    QVariantList list;
    QDir ckptDir(m_projectRoot + "/checkpoints");
    if (ckptDir.exists()) {
        for (const QString &name : ckptDir.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            QString cfgPath = ckptDir.filePath(name + "/config.json");
            QString stPath = ckptDir.filePath(name + "/model.safetensors");
            QString ovPath = ckptDir.filePath(name + "/overlay.safetensors");
            if (!QFileInfo::exists(cfgPath) || (!QFileInfo::exists(stPath) && !QFileInfo::exists(ovPath))) continue;
            QVariantMap item;
            item["name"] = name;
            int k = 0;
            QString tMode;
            int tPasses = 1;
            bool tEuler = false;
            QFile cf(cfgPath);
            if (cf.open(QIODevice::ReadOnly)) {
                QJsonObject cj = QJsonDocument::fromJson(cf.readAll()).object();
                k = cj.value("strand_k").toInt();
                tMode = cj.value("torus_mode").toString();
                tPasses = cj.value("torus_passes").toInt(1);
                tEuler = cj.value("torus_euler_scale").toBool(false);
            }
            item["strand_k"] = k;
            item["torus_mode"] = tMode;
            item["torus_passes"] = tPasses;
            item["torus_euler"] = tEuler;
            QString pol = "shared";
            QFile mf(ckptDir.filePath(name + "/braid_meta.json"));
            if (mf.open(QIODevice::ReadOnly)) {
                QJsonObject mj = QJsonDocument::fromJson(mf.readAll()).object();
                if (!mj.value("memory_policy").toString().isEmpty()) pol = mj.value("memory_policy").toString();
                else if (!mj.value("role").toString().isEmpty()) pol = mj.value("role").toString();
            }
            item["memory_policy"] = pol;
            list.append(item);
        }
    }
    m_localModels = list;
    emit stateChanged();
}

// ── Setters ───────────────────────────────────────────────────────────────────

void BraidBackend::setRevision(const QString &rev) {
    if (m_revision == rev) return;
    m_revision = rev;
    emit stateChanged();
}
void BraidBackend::setHost(const QString &h) { if (m_host != h) { m_host = h; emit stateChanged(); } }
void BraidBackend::setPort(int p) { if (m_port != p) { m_port = p; emit stateChanged(); } }
void BraidBackend::setGpuIndex(int g) { if (m_gpuIndex != g) { m_gpuIndex = g; emit stateChanged(); } }

void BraidBackend::setLawName(const QString &l) {
    m_lawName = l;
    if (l == "tsumugi") { m_temperature = 0.75; m_minP = 0.0; m_repPenalty = 1.2; }
    else if (l == "tsumugi-dialogue") { m_temperature = 1.0; m_minP = 0.02; m_repPenalty = 1.2; }
    else if (l == "tsumugi-short") { m_temperature = 0.75; m_minP = 0.05; m_repPenalty = 1.2; }
    else if (l == "base") { m_temperature = 0.9; m_minP = 0.0; m_repPenalty = 1.35; }
    else if (l == "pure") { m_temperature = 0.9; m_minP = 0.0; m_repPenalty = 1.0; }
    else if (l == "chat") { m_temperature = 0.9; m_minP = 0.0; m_repPenalty = 1.2; }
    emit stateChanged();
}
void BraidBackend::setTemperature(double v) { m_temperature = v; emit stateChanged(); }
void BraidBackend::setMinP(double v) { m_minP = v; emit stateChanged(); }
void BraidBackend::setRepPenalty(double v) { m_repPenalty = v; emit stateChanged(); }
void BraidBackend::setMaxTokens(int v) { m_maxTokens = std::clamp(v, 1, 512); emit stateChanged(); }
void BraidBackend::setSeed(int v) { m_seed = v; emit stateChanged(); }

void BraidBackend::setEgvSite(int s) { if (m_egvSite != s) { m_egvSite = s; emit leversChanged(); } }
void BraidBackend::setDoseV7(double v) { m_doseV7 = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setDoseVrep(double v) { m_doseVrep = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setDoseVmargin(double v) { m_doseVmargin = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setDoseVeos(double v) { m_doseVeos = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setLeverRule(const QString &r) { m_leverRule = r; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setLeverSpan(const QString &s) { m_leverSpan = s; emit leversChanged(); m_leversDebounce.start(); }

// ── Engine Launch / Switch / Stop (100% Native In-Process CUDA) ───────────────

void BraidBackend::launchServer() {
    if (m_loadingModel) return;
    m_loadingModel = true;
    m_running = true;
    m_errorText.clear();
    m_statusText = QString("LOADING %1 (CUDA)…").arg(m_revision.toUpper());
    emit stateChanged();

    const QString rev = m_revision;
    const int prefGpu = m_gpuIndex;
    const std::string root = m_projectRoot.toStdString();

    enqueueGpuJob([this, rev, prefGpu, root]() {
        std::string err;
        if (!m_engineInited) {
            if (!m_engine->init(root, prefGpu, &err)) {
                QMetaObject::invokeMethod(this, [this, err]() {
                    m_loadingModel = false;
                    m_running = false;
                    m_healthy = false;
                    m_errorText = QString::fromStdString(err);
                    m_statusText = "CUDA INIT FAILED";
                    emit stateChanged();
                }, Qt::QueuedConnection);
                return;
            }
            m_engineInited = true;
        }
        bool ok = m_engine->loadModel(rev.toStdString(), &err);
        QMetaObject::invokeMethod(this, [this, ok, err]() {
            m_loadingModel = false;
            if (!ok) {
                m_healthy = false;
                m_errorText = QString::fromStdString(err);
                m_statusText = "LOAD FAILED";
                emit stateChanged();
                return;
            }
            m_healthy = true;
            m_running = true;
            // Start embedded HTTP API on m_port if available (non-fatal if busy)
            if (!m_httpApi->isRunning()) {
                QString apiErr;
                if (!m_httpApi->start(m_host, m_port, &apiErr)) {
                    appendLog("[braid-api] Port :" + QString::number(m_port) + " busy (" + apiErr + ") — GUI runs directly in-process!");
                }
            }
            refreshStateFromEngine();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::stopServer() {
    m_httpApi->stop();
    m_running = false;
    m_healthy = false;
    m_statusText = "STOPPED";
    emit stateChanged();
    enqueueGpuJob([this]() {
        m_engine->shutdown();
        m_engineInited = false;
    });
}

void BraidBackend::restartServer() {
    stopServer();
    launchServer();
}

void BraidBackend::switchRevision(const QString &rev) {
    if (rev.isEmpty()) return;
    m_revision = rev;
    emit stateChanged();
    if (!m_running && !m_healthy) {
        launchServer();
        return;
    }
    if (m_loadingModel) return;
    m_loadingModel = true;
    m_errorText.clear();
    m_statusText = QString("SWITCHING → %1…").arg(rev.toUpper());
    emit stateChanged();

    enqueueGpuJob([this, rev]() {
        std::string err;
        bool ok = m_engine->loadModel(rev.toStdString(), &err);
        QMetaObject::invokeMethod(this, [this, ok, err]() {
            m_loadingModel = false;
            if (!ok) {
                m_errorText = QString::fromStdString(err);
                m_statusText = "SWITCH FAILED";
                emit stateChanged();
                return;
            }
            m_healthy = true;
            refreshStateFromEngine();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::refreshStateFromEngine() {
    if (!m_engine || !m_engine->isLoaded()) return;
    const QJsonObject st = m_engine->stateJson();
    m_revision = st.value("revision").toString(m_revision);
    m_vramMb = st.value("vram_used_mb").toDouble();
    m_strandK = std::max(1, st.value("strand_k").toInt(5));
    m_strandKGrown = st.value("strand_k_grown").toInt(0);
    ensureArraysForK(m_strandK);

    QStringList sn;
    for (const QJsonValue &v : st.value("aliases").toArray()) sn << v.toString();
    if (!sn.isEmpty()) m_selfNames = sn;

    QStringList lls;
    for (const QJsonValue &v : st.value("link_layers").toArray()) lls << QString::number(v.toInt());
    m_archSummary = QString("d%1 · %2L · links[%3] · M%4 · Native CUDA")
                        .arg(st.value("hidden_size").toInt(1024))
                        .arg(st.value("num_layers").toInt(40))
                        .arg(lls.join(','))
                        .arg(m_engine->config().strandMergeLayer);

    m_egvLoaded = st.value("egv_ready").toBool();
    m_affectLoaded = st.value("affect_ready").toBool();
    m_torusPresent = st.value("torus_present").toBool(false);
    m_torusEulerScale = st.value("torus_euler_scale").toBool(false);
    const QString tMode = st.value("torus_mode").toString("none");
    const int tPass = st.value("torus_passes").toInt(1);
    if (tMode == "strand" || tMode == "torus") {
        m_loopMode = tMode;
        m_loopPasses = std::clamp(tPass, 1, 12);
    } else {
        m_loopPasses = 1;
    }
    if (m_egvLoaded) m_egvMetaText = QString("EGV Bank ready · L%1 · 4 orthogonal axes (V7, Vrep⊥, Vmargin⊥, Veos⊥)").arg(m_egvSite);
    if (m_affectLoaded) m_affectMetaText = "Affect Bank ready · L14,18,22,26 · 8 contrastive axes (native CUDA)";

    const QString apiTag = m_httpApi->isRunning() ? QString(" · :%1").arg(m_httpApi->port()) : " · IN-PROC";
    m_statusText = QString("CUDA LIVE · %1 · %2S%3").arg(m_revision.toUpper()).arg(m_strandK).arg(apiTag);

    scanLocalModels();
    emit strandsChanged();
    emit leversChanged();
    emit affectChanged();
    emit stateChanged();
}

void BraidBackend::copyLaunchCommand() {
    if (auto *cb = QGuiApplication::clipboard()) cb->setText(launchCommand());
}

void BraidBackend::clearLogs() {
    m_logs.clear();
    emit logsChanged();
}

void BraidBackend::pollGpus() {
    if (m_gpuProc.state() != QProcess::NotRunning) return;
    m_gpuProc.start("nvidia-smi",
                    {"--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"});
}

// ── Strands / Levers / Affect Control Sync (Direct In-Process!) ───────────────

void BraidBackend::pushStrandsState() {
    if (!m_healthy) return;
    QJsonObject patch;
    patch["strand_cut"] = m_strandCut;
    patch["strand_delta_off"] = m_strandDeltaOff;

    QJsonArray pres;
    for (int i = 0; i < m_presentMask.size(); ++i)
        if (m_presentMask[i].toBool()) pres.append(i);
    patch["present"] = (pres.size() == m_strandK) ? QJsonValue(QJsonArray()) : QJsonValue(pres);

    if (m_mixAuto) {
        patch["mix"] = QJsonArray();
    } else {
        QJsonArray mx;
        for (int i = 0; i < m_strandK; ++i) {
            bool p = (i < m_presentMask.size()) ? m_presentMask[i].toBool() : true;
            mx.append(p ? m_mixWeights[i].toDouble() : 0.0);
        }
        patch["mix"] = mx;
    }

    QJsonArray voff;
    for (int i = 0; i < m_valueOffMask.size(); ++i)
        if (m_valueOffMask[i].toBool()) voff.append(i);
    patch["value_off"] = voff;

    QJsonArray hm;
    for (int r = 0; r < m_strandK; ++r) {
        QJsonArray row;
        const QVariantList rl = (r < m_hearMatrix.size()) ? m_hearMatrix[r].toList() : QVariantList();
        for (int s = 0; s < m_strandK; ++s) row.append((s < rl.size()) ? rl[s].toInt() : 1);
        hm.append(row);
    }
    patch["strand_hear"] = hm;
    patch["loop_passes"] = m_loopPasses;
    patch["loop_mode"] = (m_loopPasses > 1) ? m_loopMode : QString("none");

    m_engine->setControl(patch);
}

void BraidBackend::pushLeversState() {
    if (!m_healthy) return;
    QJsonObject patch;
    patch["v7"] = m_doseV7;
    patch["vrep"] = m_doseVrep;
    patch["vmargin"] = m_doseVmargin;
    patch["veos"] = m_doseVeos;
    if (!m_egvLoaded && activeLeverCount() > 0) {
        buildEgv(m_egvSite);
    }
    m_engine->setControl(patch);
}

void BraidBackend::pushAffectState() {
    if (!m_healthy) return;
    QJsonObject patch;
    patch["matrix"] = QJsonObject::fromVariantMap(m_affectMatrix);
    patch["span"] = m_affectSpan;

    enqueueGpuJob([this, patch]() {
        m_engine->setAffectMatrix(patch);
        const bool loaded = m_engine->stateJson().value("affect_ready").toBool();
        QMetaObject::invokeMethod(this, [this, loaded]() {
            if (loaded && !m_affectLoaded) {
                m_affectLoaded = true;
                m_affectMetaText = "Affect Bank ready · L14,18,22,26 · 8 contrastive axes (native CUDA)";
                emit affectChanged();
            }
        }, Qt::QueuedConnection);
    });
}

// ── Strands Mutators ──────────────────────────────────────────────────────────

void BraidBackend::toggleCut() { m_strandCut = !m_strandCut; emit strandsChanged(); m_strandsDebounce.start(); }
void BraidBackend::toggleDeltas() { m_strandDeltaOff = !m_strandDeltaOff; emit strandsChanged(); m_strandsDebounce.start(); }
void BraidBackend::setVoiceAuto(bool on) { m_mixAuto = on; emit strandsChanged(); m_strandsDebounce.start(); }

void BraidBackend::setMixWeight(int idx, double val) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    m_mixAuto = false;
    m_mixWeights[idx] = std::clamp(val, 0.0, 1.0);
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setSoloSelf(int idx) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    m_mixAuto = false;
    for (int i = 0; i < m_strandK; ++i) m_mixWeights[i] = (i == idx) ? 1.0 : 0.0;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setEvenMix() {
    ensureArraysForK(m_strandK);
    m_mixAuto = false;
    for (int i = 0; i < m_strandK; ++i) m_mixWeights[i] = 1.0 / double(m_strandK);
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::togglePresent(int idx) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    int count = 0;
    for (const QVariant &v : m_presentMask) if (v.toBool()) ++count;
    if (m_presentMask[idx].toBool() && count <= 1) return;
    m_presentMask[idx] = !m_presentMask[idx].toBool();
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::toggleHearCell(int reader, int source) {
    ensureArraysForK(m_strandK);
    if (reader < 0 || reader >= m_strandK || source < 0 || source >= m_strandK || reader == source) return;
    QVariantList row = m_hearMatrix[reader].toList();
    row[source] = row[source].toInt() ? 0 : 1;
    m_hearMatrix[reader] = row;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setHearPreset(const QString &preset) {
    ensureArraysForK(m_strandK);
    for (int r = 0; r < m_strandK; ++r) {
        QVariantList row;
        for (int s = 0; s < m_strandK; ++s) {
            if (preset == "all") row.append(1);
            else if (preset == "ring") row.append((s == (r + 1) % m_strandK || s == r) ? 1 : 0);
            else if (preset == "broadcast0") row.append((s == 0 || s == r) ? 1 : 0);
            else if (preset == "mute0") row.append((s == 0 && r != 0) ? 0 : 1);
            else row.append(1);
        }
        m_hearMatrix[r] = row;
    }
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::toggleValueOff(int idx) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    m_valueOffMask[idx] = !m_valueOffMask[idx].toBool();
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::resetStrands() {
    m_mixAuto = true;
    m_strandCut = false;
    m_strandDeltaOff = false;
    m_loopPasses = 1;
    ensureArraysForK(m_strandK);
    for (int i = 0; i < m_strandK; ++i) {
        m_mixWeights[i] = 1.0 / double(m_strandK);
        m_presentMask[i] = true;
        m_valueOffMask[i] = false;
    }
    setHearPreset("all");
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setLoopPasses(int passes) {
    passes = std::clamp(passes, 1, 12);
    if (m_loopPasses == passes) return;
    m_loopPasses = passes;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setLoopMode(const QString &mode) {
    if (mode != "strand" && mode != "torus") return;
    if (m_loopMode == mode) return;
    m_loopMode = mode;
    emit strandsChanged();
    m_strandsDebounce.start();
}

// ── [1] WEAVE (Live Streaming Native CUDA Tokens!) ────────────────────────────

void BraidBackend::runWeave(const QString &prompt, const QString &mode) {
    if (!m_healthy || m_weaveRunning) return;
    m_weaveRunning = true;
    m_weavePrompt = prompt;
    m_weaveGenerated.clear();
    m_weaveTokens.clear();
    m_weaveLeadShare.clear();
    m_weaveSwitches = 0;
    m_errorText.clear();
    emit weaveChanged();
    emit stateChanged();

    QJsonObject body;
    body["prompt"] = prompt;
    body["max_tokens"] = m_maxTokens;
    body["law"] = m_lawName;
    body["temperature"] = m_temperature;
    body["min_p"] = m_minP;
    body["repetition_penalty"] = m_repPenalty;
    body["seed"] = m_seed;
    body["mode"] = mode;

    enqueueGpuJob([this, body]() {
        auto res = m_engine->runWeave(body, [this](const QJsonObject &tok) {
            const QVariantMap tm = tok.toVariantMap();
            QMetaObject::invokeMethod(this, [this, tm]() {
                m_weaveTokens.append(tm);
                m_weaveGenerated.append(tm.value("text").toString());
                emit weaveChanged();
            }, Qt::QueuedConnection);
        });
        QMetaObject::invokeMethod(this, [this, res]() {
            m_weaveRunning = false;
            if (res.contains("error")) {
                m_errorText = res.value("error").toString();
                emit weaveChanged();
                emit stateChanged();
                return;
            }
            m_weaveGenerated = res.value("text").toString();
            m_weaveTokens = res.value("tokens").toArray().toVariantList();
            m_weaveTokPerSec = res.value("tok_per_s").toDouble();

            // Compute lead_share & switches
            int sw = 0, prev = -1;
            const int K = std::max(1, m_strandK);
            std::vector<int> counts(K, 0);
            for (const QVariant &tv : m_weaveTokens) {
                int ld = tv.toMap().value("lead").toInt();
                if (prev >= 0 && ld != prev) sw++;
                prev = ld;
                if (ld >= 0 && ld < K) counts[ld]++;
            }
            int tot = std::max(1, int(m_weaveTokens.size()));
            QVariantList shares;
            for (int c : counts) shares.append(double(c) / double(tot));
            m_weaveLeadShare = shares;
            m_weaveSwitches = sw;

            if (!res.value("link_mass").toObject().isEmpty())
                m_linkMass = res.value("link_mass").toObject().toVariantMap();
            if (!res.value("health").toObject().isEmpty())
                m_telemetry = res.value("health").toObject().toVariantMap();

            emit weaveChanged();
            emit telemetryChanged();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::runCompare(const QString &prompt) {
    if (!m_healthy || m_compareRunning) return;
    m_compareRunning = true;
    m_errorText.clear();
    emit weaveChanged();
    emit stateChanged();

    QJsonObject body;
    body["prompt"] = prompt;
    body["max_tokens"] = std::min(m_maxTokens, 40);
    body["law"] = m_lawName;
    body["temperature"] = m_temperature;
    body["seed"] = m_seed;

    enqueueGpuJob([this, body]() {
        auto res = m_engine->runLesion(body);
        QMetaObject::invokeMethod(this, [this, res]() {
            m_compareRunning = false;
            if (res.contains("error")) {
                m_errorText = res.value("error").toString();
            } else {
                m_compareRuns = res.value("runs").toObject().toVariantMap();
            }
            emit weaveChanged();
            emit stateChanged();
        }, Qt::QueuedConnection);
    });
}

// ── [2] SELVES Memory Lab ─────────────────────────────────────────────────────

void BraidBackend::runSelves(const QString &trunk, const QVariantList &selves, int generateTokens, int targetSelf) {
    if (!m_healthy || m_selvesRunning) return;
    m_selvesRunning = true;
    m_errorText.clear();
    emit selvesChanged();
    emit stateChanged();

    QJsonObject body;
    body["trunk"] = trunk;
    body["selves"] = QJsonArray::fromVariantList(selves);
    body["continue_tokens"] = generateTokens;
    body["target_self"] = targetSelf;
    body["temperature"] = m_temperature;
    body["repetition_penalty"] = m_repPenalty;
    body["seed"] = m_seed;

    enqueueGpuJob([this, body]() {
        auto res = m_engine->runSelves(body);
        QMetaObject::invokeMethod(this, [this, res]() {
            m_selvesRunning = false;
            if (res.contains("error")) {
                m_errorText = res.value("error").toString();
            } else {
                m_selvesOutputs = res.value("selves").toArray().toVariantList();
                m_selvesElapsedMs = res.value("elapsed_ms").toDouble();
                if (!res.value("link_mass").toObject().isEmpty())
                    m_linkMass = res.value("link_mass").toObject().toVariantMap();
                if (!res.value("health").toObject().isEmpty())
                    m_telemetry = res.value("health").toObject().toVariantMap();
            }
            emit selvesChanged();
            emit telemetryChanged();
            emit stateChanged();
        }, Qt::QueuedConnection);
    });
}

// ── [4] EGV & Levers ──────────────────────────────────────────────────────────

void BraidBackend::buildEgv(int site, int nSeqs, int seqLen) {
    Q_UNUSED(nSeqs);
    Q_UNUSED(seqLen);
    if (!m_healthy || m_egvBuilding) return;
    m_egvBuilding = true;
    m_egvSite = site;
    m_egvMetaText = QString("Building orthogonal EGV Bank at L%1 on CUDA…").arg(site);
    emit leversChanged();

    enqueueGpuJob([this]() {
        std::string err;
        bool ok = m_engine->ensureEgvBank(&err);
        QMetaObject::invokeMethod(this, [this, ok, err]() {
            m_egvBuilding = false;
            if (!ok) {
                m_egvMetaText = "EGV build failed: " + QString::fromStdString(err);
            } else {
                m_egvLoaded = true;
                m_egvMetaText = QString("EGV Bank ready · L%1 · 4 orthogonal axes (V7, Vrep⊥, Vmargin⊥, Veos⊥)").arg(m_egvSite);
                pushLeversState();
            }
            emit leversChanged();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::resetLevers() {
    m_doseV7 = 0.0;
    m_doseVrep = 0.0;
    m_doseVmargin = 0.0;
    m_doseVeos = 0.0;
    emit leversChanged();
    pushLeversState();
}

// ── [6] GROW Trainer (100% Native CUDA Two-Stage grow_strands) ────────────────

QString BraidBackend::selfLabel(int idx) const {
    if (idx >= 0 && idx < m_selfNames.size() && !m_selfNames[idx].isEmpty())
        return m_selfNames[idx];
    return QString("S%1").arg(idx);
}

void BraidBackend::startGrow(const QVariantMap &config) {
    if (!m_healthy || m_growRunning) return;
    m_growRunning = true;
    m_growCancel.store(false);
    m_growStage = "starting";
    m_growStep = 0;
    m_growTotal = 1;
    m_growLoss = 0.0;
    m_growError.clear();
    m_growHistory.clear();
    m_growMessage = "Starting native CUDA two-stage grow_strands…";
    emit growChanged();

    braid::GrowConfig gcfg;
    gcfg.baseModel = config.value("base", m_revision).toString().toStdString();
    gcfg.name = config.value("output_name").toString().trimmed().toStdString();
    gcfg.characterScenesText = config.value("scene_script").toString().toStdString();
    gcfg.stage1Steps = config.value("stage1_steps", 120).toInt();
    gcfg.stage2Steps = config.value("stage2_steps", 40).toInt();
    gcfg.stage1Lr = float(config.value("lr", 3e-4).toDouble());
    gcfg.stage2Lr = gcfg.stage1Lr * 0.35f;
    gcfg.seqLen = config.value("seq_len", 256).toInt();

    const QString mode = config.value("mode", "specialist").toString();
    const QString memPolicy = config.value("memory_policy", "shared").toString();
    const QString role = (mode == "character") ? "character" : memPolicy;

    for (const QVariant &sv : config.value("new_selves").toList()) {
        const QVariantMap sm = sv.toMap();
        braid::GrowConfig::StrandSpec sp;
        sp.alias = sm.value("name", "Specialist").toString().trimmed().toStdString();
        sp.role = role.toStdString();
        sp.text = sm.value("text").toString().toStdString();
        const QString rawPaths = sm.value("paths").toString();
        for (const QString &p : rawPaths.split(',', Qt::SkipEmptyParts)) {
            QString t = p.trimmed();
            if (!t.isEmpty()) sp.paths.push_back(t.toStdString());
        }
        gcfg.strands.push_back(std::move(sp));
    }

    enqueueGpuJob([this, gcfg]() {
        auto res = m_engine->runGrowTraining(
            gcfg, m_growCancel,
            [this](const QJsonObject &prog) {
                QMetaObject::invokeMethod(this, [this, prog]() {
                    m_growStage = prog.value("stage").toString(m_growStage);
                    m_growStep = prog.value("step").toInt();
                    m_growTotal = std::max(1, prog.value("total").toInt(1));
                    if (prog.contains("loss")) {
                        m_growLoss = prog.value("loss").toDouble();
                        QVariantMap pt;
                        pt["stage"] = m_growStage;
                        pt["step"] = m_growStep;
                        pt["loss"] = m_growLoss;
                        m_growHistory.append(pt);
                    }
                    m_growMessage = prog.value("message").toString();
                    emit growChanged();
                }, Qt::QueuedConnection);
            });

        QMetaObject::invokeMethod(this, [this, res]() {
            m_growRunning = false;
            if (res.value("ok").toBool()) {
                m_growStage = "done";
                m_growLastOutput = res.value("output_name").toString();
                m_growMessage = QString("Done! Native checkpoint '%1' saved (%2S, loss %3)")
                                    .arg(m_growLastOutput)
                                    .arg(res.value("strand_k").toInt())
                                    .arg(res.value("final_loss").toDouble(), 0, 'f', 3);
                scanLocalModels();
            } else {
                m_growStage = "error";
                m_growError = res.value("error").toString();
                m_growMessage = "Grow stopped: " + m_growError;
            }
            emit growChanged();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::startTorusTrain(const QVariantMap &config) {
    if (!m_healthy || m_growRunning) return;
    m_growCancel.store(false);
    m_growRunning = true;
    m_growStage = "torus";
    m_growStep = 0;
    m_growTotal = std::max(1, config.value("steps", 100).toInt());
    m_growLoss = 0.0;
    m_growHistory.clear();
    m_growError.clear();
    m_growLastOutput.clear();
    m_growMessage = "Starting native CUDA Euler Toroidal training…";
    emit growChanged();

    braid::TorusTrainConfig tcfg;
    tcfg.baseModel = config.value("base", m_revision).toString().toStdString();
    tcfg.outputName = config.value("output_name", "torus-v2-strand-4p").toString().trimmed().toStdString();
    tcfg.mode = config.value("mode", "strand").toString().toStdString();
    tcfg.maxPasses = std::clamp(config.value("passes", 4).toInt(), 2, 12);
    tcfg.steps = std::max(10, config.value("steps", 120).toInt());
    tcfg.seqLen = std::clamp(config.value("seq_len", 128).toInt(), 64, 512);
    tcfg.lr = float(config.value("lr", 4e-4).toDouble());
    tcfg.gateLr = float(config.value("gate_lr", 4e-3).toDouble());
    tcfg.gradAccum = std::clamp(config.value("grad_accum", 2).toInt(), 1, 16);
    tcfg.multiSelfMix = float(std::clamp(config.value("multiself_mix", 0.25).toDouble(), 0.0, 1.0));
    tcfg.saveOverlayOnly = true;
    tcfg.tiedWeights = true;
    tcfg.fixedPasses = true;
    tcfg.inlineCorpus = config.value("corpus_text").toString().toStdString();
    const QString rawPaths = config.value("corpus_paths").toString();
    for (const QString &p : rawPaths.split(',', Qt::SkipEmptyParts)) {
        QString t = p.trimmed();
        if (!t.isEmpty()) tcfg.corpusPaths.push_back(t.toStdString());
    }
    if (tcfg.corpusPaths.empty() && tcfg.inlineCorpus.empty()) {
        // Default to Braid README + kotodama README if user leaves corpus blank
        if (QFileInfo::exists(m_projectRoot + "/README.md"))
            tcfg.corpusPaths.push_back((m_projectRoot + "/README.md").toStdString());
        if (QFileInfo::exists(m_projectRoot + "/kotodama/README.md"))
            tcfg.corpusPaths.push_back((m_projectRoot + "/kotodama/README.md").toStdString());
    }

    enqueueGpuJob([this, tcfg]() {
        auto res = m_engine->trainToroidalModel(
            tcfg, m_growCancel,
            [this](const QJsonObject &prog) {
                QMetaObject::invokeMethod(this, [this, prog]() {
                    m_growStage = prog.value("stage").toString(m_growStage);
                    m_growStep = prog.value("step").toInt();
                    m_growTotal = std::max(1, prog.value("total").toInt(1));
                    if (prog.contains("loss") && prog.value("loss").toDouble() > 0.0) {
                        m_growLoss = prog.value("loss").toDouble();
                        QVariantMap pt;
                        pt["stage"] = m_growStage;
                        pt["step"] = m_growStep;
                        pt["loss"] = m_growLoss;
                        m_growHistory.append(pt);
                    }
                    m_growMessage = prog.value("message").toString();
                    emit growChanged();
                }, Qt::QueuedConnection);
            });

        QMetaObject::invokeMethod(this, [this, res]() {
            m_growRunning = false;
            if (res.value("ok").toBool()) {
                m_growStage = "done";
                m_growLastOutput = res.value("output_name").toString();
                m_growMessage = QString("Done! Euler %1 (%2×) saved · Val PPL %3 → %4")
                                    .arg(res.value("mode").toString().toUpper())
                                    .arg(res.value("passes").toInt())
                                    .arg(res.value("val_ppl_1pass").toDouble(), 0, 'f', 2)
                                    .arg(res.value("val_ppl_matched").toDouble(), 0, 'f', 2);
                scanLocalModels();
            } else {
                m_growStage = "error";
                m_growError = res.value("error").toString();
                m_growMessage = "Torus training stopped: " + m_growError;
            }
            emit growChanged();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::cancelGrow() {
    m_growCancel.store(true);
    m_growMessage = "Cancelling after current step…";
    emit growChanged();
}

void BraidBackend::loadLocalModel(const QString &name) {
    switchRevision("local:" + name);
}

void BraidBackend::deleteLocalModel(const QString &name) {
    if (name.isEmpty() || name.contains('/') || name.contains("..")) return;
    QDir dir(m_projectRoot + "/checkpoints/" + name);
    if (dir.exists()) {
        dir.removeRecursively();
        appendLog("[braid] Deleted local checkpoint: " + name);
        scanLocalModels();
    }
}

void BraidBackend::pickPathForSelf(int selfIdx, bool directory) {
    auto bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) {
        m_errorText = "D-Bus session bus unavailable for file picker.";
        emit stateChanged();
        return;
    }
    if (!m_pickRequestPath.isEmpty()) {
        bus.disconnect("org.freedesktop.portal.Desktop", m_pickRequestPath,
                       "org.freedesktop.portal.Request", "Response",
                       this, SLOT(onPortalResponse(uint, QVariantMap)));
        m_pickRequestPath.clear();
    }
    m_pickTargetIdx = selfIdx;

    const QString token = QString("braid_pick_%1").arg(quintptr(this) ^ uint(std::rand()));
    QVariantMap options;
    options["handle_token"] = token;
    options["directory"] = directory;
    options["multiple"] = !directory;

    QDBusMessage call = QDBusMessage::createMethodCall(
        "org.freedesktop.portal.Desktop",
        "/org/freedesktop/portal/desktop",
        "org.freedesktop.portal.FileChooser",
        "OpenFile");
    call << QString()
         << (directory ? QString("Select Corpus Folder") : QString("Select Corpus Files (PDF / MD / TXT)"))
         << options;

    QDBusReply<QDBusObjectPath> reply = bus.call(call);
    if (!reply.isValid()) {
        m_errorText = "Portal file picker failed: " + reply.error().message();
        emit stateChanged();
        return;
    }
    m_pickRequestPath = reply.value().path();
    bus.connect("org.freedesktop.portal.Desktop", m_pickRequestPath,
                "org.freedesktop.portal.Request", "Response",
                this, SLOT(onPortalResponse(uint, QVariantMap)));
}

void BraidBackend::onPortalResponse(uint response, const QVariantMap &results) {
    auto bus = QDBusConnection::sessionBus();
    if (!m_pickRequestPath.isEmpty()) {
        bus.disconnect("org.freedesktop.portal.Desktop", m_pickRequestPath,
                       "org.freedesktop.portal.Request", "Response",
                       this, SLOT(onPortalResponse(uint, QVariantMap)));
        m_pickRequestPath.clear();
    }
    if (response != 0) return;
    const QStringList uris = results.value("uris").toStringList();
    QStringList localPaths;
    for (const QString &u : uris) {
        const QUrl url(u);
        if (url.isLocalFile()) localPaths << url.toLocalFile();
    }
    if (!localPaths.isEmpty())
        emit pathPicked(m_pickTargetIdx, localPaths.join(", "));
}

// ── [7] LENS & [8] AFFECT ─────────────────────────────────────────────────────

int BraidBackend::activeAffectCount() const {
    int count = 0;
    for (auto it = m_affectMatrix.constBegin(); it != m_affectMatrix.constEnd(); ++it) {
        const QVariantMap m = it.value().toMap();
        for (auto ait = m.constBegin(); ait != m.constEnd(); ++ait) {
            if (std::abs(ait.value().toDouble()) >= 1e-4) ++count;
        }
    }
    return count;
}

double BraidBackend::affectDoseFor(const QString &target, const QString &axis) const {
    return m_affectMatrix.value(target).toMap().value(axis, 0.0).toDouble();
}

int BraidBackend::strandAffectCount(const QString &target) const {
    int c = 0;
    const QVariantMap row = m_affectMatrix.value(target).toMap();
    for (auto it = row.constBegin(); it != row.constEnd(); ++it)
        if (std::abs(it.value().toDouble()) >= 1e-4) ++c;
    return c;
}

void BraidBackend::runLensTrace(const QString &prompt, int generateTokens) {
    if (!m_healthy || m_lensRunning) return;
    m_lensRunning = true;
    m_errorText.clear();
    emit lensChanged();
    emit stateChanged();

    QJsonObject body;
    body["prompt"] = prompt;
    body["generate_tokens"] = std::clamp(generateTokens, 0, 48);
    body["law"] = m_lawName;
    body["temperature"] = m_temperature;
    body["seed"] = m_seed;

    enqueueGpuJob([this, body]() {
        auto res = m_engine->runLensTrace(body);
        QMetaObject::invokeMethod(this, [this, res]() {
            m_lensRunning = false;
            if (res.contains("error")) {
                m_errorText = res.value("error").toString();
            } else {
                m_lensTrace = res.toVariantMap();
                m_lensElapsedMs = res.value("elapsed_ms").toDouble();
                if (!res.value("link_mass").toObject().isEmpty())
                    m_linkMass = res.value("link_mass").toObject().toVariantMap();
                if (!res.value("telemetry").toObject().isEmpty())
                    m_telemetry = res.value("telemetry").toObject().toVariantMap();
            }
            emit lensChanged();
            emit telemetryChanged();
            emit stateChanged();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::buildAffectBank() {
    if (!m_healthy || m_affectBuilding) return;
    m_affectBuilding = true;
    m_affectMetaText = "Extracting 8 contrastive affect axes across L14,18,22,26 on CUDA…";
    emit affectChanged();

    enqueueGpuJob([this]() {
        std::string err;
        bool ok = m_engine->ensureAffectBank(&err);
        QMetaObject::invokeMethod(this, [this, ok, err]() {
            m_affectBuilding = false;
            if (!ok) {
                m_affectMetaText = "Affect build failed: " + QString::fromStdString(err);
            } else {
                m_affectLoaded = true;
                m_affectMetaText = "Affect Bank ready · L14,18,22,26 · 8 contrastive axes (native CUDA)";
            }
            emit affectChanged();
        }, Qt::QueuedConnection);
    });
}

void BraidBackend::setAffectDose(const QString &target, const QString &axis, double dose) {
    QVariantMap row = m_affectMatrix.value(target).toMap();
    if (std::abs(dose) < 1e-4) row.remove(axis);
    else row[axis] = std::clamp(dose, -0.35, 0.35);

    if (row.isEmpty()) m_affectMatrix.remove(target);
    else m_affectMatrix[target] = row;

    emit affectChanged();
    m_affectDebounce.start();
}

void BraidBackend::setAffectSpan(const QString &span) {
    if (m_affectSpan == span) return;
    m_affectSpan = span;
    emit affectChanged();
    m_affectDebounce.start();
}

void BraidBackend::resetAffect(const QString &target) {
    if (target.isEmpty()) m_affectMatrix.clear();
    else m_affectMatrix.remove(target);
    emit affectChanged();
    pushAffectState();
}

void BraidBackend::applyAffectPreset(const QString &preset) {
    m_affectMatrix.clear();
    if (preset == "good_bad_cop") {
        m_affectMatrix["0"] = QVariantMap{{"warmth", 0.14}, {"defiance", -0.10}, {"urgency", -0.08}};
        if (m_strandK > 1) m_affectMatrix["1"] = QVariantMap{{"warmth", -0.14}, {"defiance", 0.14}, {"certainty", 0.12}};
        if (m_strandK > 2) m_affectMatrix["2"] = QVariantMap{{"curiosity", 0.12}};
    } else if (preset == "ensemble") {
        m_affectMatrix["0"] = QVariantMap{{"poetic", 0.14}, {"melancholy", 0.10}};
        if (m_strandK > 1) m_affectMatrix["1"] = QVariantMap{{"curiosity", 0.14}, {"playful", 0.10}};
        if (m_strandK > 2) m_affectMatrix["2"] = QVariantMap{{"certainty", 0.14}, {"poetic", -0.12}};
        if (m_strandK > 3) m_affectMatrix["3"] = QVariantMap{{"urgency", 0.14}, {"defiance", 0.10}};
        if (m_strandK > 4) m_affectMatrix["4"] = QVariantMap{{"warmth", 0.12}, {"playful", 0.12}};
    } else if (preset == "polarized") {
        for (int k = 0; k < m_strandK; ++k) {
            const double sgn = (k % 2 == 0) ? 1.0 : -1.0;
            m_affectMatrix[QString::number(k)] = QVariantMap{
                {"warmth", 0.12 * sgn}, {"certainty", -0.10 * sgn}, {"poetic", 0.10 * sgn},
            };
        }
    }
    emit affectChanged();
    pushAffectState();
}
