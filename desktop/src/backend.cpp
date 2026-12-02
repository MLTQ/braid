#include "backend.h"

#include <QClipboard>
#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusObjectPath>
#include <QDBusReply>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QProcessEnvironment>
#include <QUrl>
#include <algorithm>
#include <cmath>

namespace {
QString findBraidRoot() {
    const QString env = qEnvironmentVariable("BRAID_HOME");
    if (!env.isEmpty() && QFileInfo::exists(env + "/server/braid_serve.py"))
        return env;
    const QStringList candidates = {
        QDir::homePath() + "/Code/Braid",
        QCoreApplication::applicationDirPath() + "/../..",
        QCoreApplication::applicationDirPath() + "/..",
    };
    for (const QString &c : candidates) {
        if (QFileInfo::exists(c + "/server/braid_serve.py"))
            return QDir(c).canonicalPath();
    }
    return QDir::homePath() + "/Code/Braid";
}
} // namespace

BraidBackend::BraidBackend(QObject *parent)
    : QObject(parent), m_projectRoot(findBraidRoot()) {
    ensureArraysForK(5);

    m_serverProc.setProcessChannelMode(QProcess::MergedChannels);
    connect(&m_serverProc, &QProcess::readyReadStandardOutput, this, [this] {
        const QString chunk = QString::fromUtf8(m_serverProc.readAllStandardOutput());
        for (const QString &line : chunk.split('\n')) {
            if (!line.isEmpty())
                appendLog(line);
        }
    });
    connect(&m_serverProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus) {
        m_running = false;
        m_healthy = false;
        m_statusText = QString("EXITED (%1)").arg(code);
        appendLog(QString("[braid] server exited with code %1").arg(code));
        emit stateChanged();
    });

    connect(&m_gpuProc, &QProcess::finished, this, [this](int code, QProcess::ExitStatus status) {
        if (code != 0 || status != QProcess::NormalExit)
            return;
        const QString out = QString::fromUtf8(m_gpuProc.readAllStandardOutput()).trimmed();
        QVariantList gpus;
        for (const QString &line : out.split('\n', Qt::SkipEmptyParts)) {
            const QStringList p = line.split(',');
            if (p.size() < 6)
                continue;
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

    m_healthTimer.setInterval(1500);
    connect(&m_healthTimer, &QTimer::timeout, this, &BraidBackend::pollHealth);
    m_healthTimer.start();

    m_gpuTimer.setInterval(2000);
    connect(&m_gpuTimer, &QTimer::timeout, this, &BraidBackend::pollGpus);
    m_gpuTimer.start();
    pollGpus();
    pollHealth();

    m_strandsDebounce.setSingleShot(true);
    m_strandsDebounce.setInterval(75);
    connect(&m_strandsDebounce, &QTimer::timeout, this, &BraidBackend::pushStrandsState);

    m_leversDebounce.setSingleShot(true);
    m_leversDebounce.setInterval(80);
    connect(&m_leversDebounce, &QTimer::timeout, this, &BraidBackend::pushLeversState);

    m_growTimer.setInterval(650);
    connect(&m_growTimer, &QTimer::timeout, this, &BraidBackend::pollGrowStatus);
}

BraidBackend::~BraidBackend() {
    if (m_serverProc.state() != QProcess::NotRunning) {
        m_serverProc.terminate();
        if (!m_serverProc.waitForFinished(1500))
            m_serverProc.kill();
    }
    if (m_gpuProc.state() != QProcess::NotRunning) {
        m_gpuProc.kill();
        m_gpuProc.waitForFinished(500);
    }
}

void BraidBackend::ensureArraysForK(int k) {
    k = std::max(1, k);
    if (m_mixWeights.size() != k) {
        m_mixWeights.clear();
        for (int i = 0; i < k; ++i)
            m_mixWeights.append(1.0 / double(k));
    }
    if (m_presentMask.size() != k) {
        m_presentMask.clear();
        for (int i = 0; i < k; ++i)
            m_presentMask.append(true);
    }
    if (m_valueOffMask.size() != k) {
        m_valueOffMask.clear();
        for (int i = 0; i < k; ++i)
            m_valueOffMask.append(false);
    }
    if (m_hearMatrix.size() != k) {
        m_hearMatrix.clear();
        for (int r = 0; r < k; ++r) {
            QVariantList row;
            for (int s = 0; s < k; ++s)
                row.append(1);
            m_hearMatrix.append(QVariant(row));
        }
    }
}

QString BraidBackend::apiBase() const {
    return QString("http://%1:%2").arg(m_host).arg(m_port);
}

QString BraidBackend::launchCommand() const {
    return QString("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%1 %2/.venv/bin/python %2/server/braid_serve.py "
                   "--host %3 --port %4 --revision %5")
        .arg(m_gpuIndex)
        .arg(m_projectRoot)
        .arg(m_host)
        .arg(m_port)
        .arg(m_revision);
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
        if (v > bestV) {
            bestV = v;
            best = i;
        }
    }
    if (sum > 0 && bestV / sum > 0.99)
        return QString("SOLO S%1").arg(best);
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
    if (!m_logs.isEmpty())
        m_logs.append('\n');
    m_logs.append(line);
    if (m_logs.size() > 64000)
        m_logs = m_logs.right(48000);
    emit logsChanged();
}

void BraidBackend::setRevision(const QString &rev) {
    if (m_revision == rev) return;
    m_revision = rev;
    emit stateChanged();
}

void BraidBackend::setHost(const QString &h) {
    if (m_host == h) return;
    m_host = h;
    emit stateChanged();
}

void BraidBackend::setPort(int p) {
    if (m_port == p) return;
    m_port = p;
    emit stateChanged();
}

void BraidBackend::setGpuIndex(int g) {
    if (m_gpuIndex == g) return;
    m_gpuIndex = g;
    emit stateChanged();
}

void BraidBackend::setLawName(const QString &l) {
    m_lawName = l;
    if (l == "tsumugi") { m_temperature = 0.75; m_minP = 0.0; m_repPenalty = 1.2; }
    else if (l == "tsumugi-dialogue") { m_temperature = 1.0; m_minP = 0.02; m_repPenalty = 1.2; }
    else if (l == "tsumugi-short") { m_temperature = 0.75; m_minP = 0.05; m_repPenalty = 1.2; }
    else if (l == "base") { m_temperature = 0.9; m_minP = 0.0; m_repPenalty = 1.35; }
    else if (l == "pure") { m_temperature = 0.9; m_minP = 0.0; m_repPenalty = 1.0; }
    else if (l == "chat") { m_temperature = 0.9; m_minP = 0.0; m_repPenalty = 1.2; }
    else if (l == "greedy") { m_temperature = 0.0; m_minP = 0.0; m_repPenalty = 1.0; }
    emit stateChanged();
}

void BraidBackend::setTemperature(double v) { m_temperature = v; emit stateChanged(); }
void BraidBackend::setMinP(double v) { m_minP = v; emit stateChanged(); }
void BraidBackend::setRepPenalty(double v) { m_repPenalty = v; emit stateChanged(); }
void BraidBackend::setMaxTokens(int v) { m_maxTokens = std::clamp(v, 4, 512); emit stateChanged(); }
void BraidBackend::setSeed(int v) { m_seed = v; emit stateChanged(); }
void BraidBackend::setEgvSite(int s) { m_egvSite = std::clamp(s, 1, 38); emit leversChanged(); }

void BraidBackend::setDoseV7(double v) { m_doseV7 = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setDoseVrep(double v) { m_doseVrep = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setDoseVmargin(double v) { m_doseVmargin = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setDoseVeos(double v) { m_doseVeos = v; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setLeverRule(const QString &r) { m_leverRule = r; emit leversChanged(); m_leversDebounce.start(); }
void BraidBackend::setLeverSpan(const QString &s) { m_leverSpan = s; emit leversChanged(); m_leversDebounce.start(); }

void BraidBackend::launchServer() {
    if (m_serverProc.state() != QProcess::NotRunning) {
        stopServer();
        return;
    }
    const QString py = m_projectRoot + "/.venv/bin/python";
    const QString script = m_projectRoot + "/server/braid_serve.py";
    if (!QFileInfo::exists(py) || !QFileInfo::exists(script)) {
        m_errorText = "Missing venv or server/braid_serve.py under " + m_projectRoot;
        emit stateChanged();
        return;
    }
    m_errorText.clear();
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    env.insert("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    env.insert("CUDA_VISIBLE_DEVICES", QString::number(m_gpuIndex));
    m_serverProc.setProcessEnvironment(env);
    m_serverProc.setWorkingDirectory(m_projectRoot);

    const QStringList args = {
        script,
        "--host", m_host,
        "--port", QString::number(m_port),
        "--revision", m_revision,
    };
    appendLog("[braid] starting: " + launchCommand());
    m_serverProc.start(py, args);
    m_running = true;
    m_statusText = "STARTING…";
    emit stateChanged();
}

void BraidBackend::stopServer() {
    if (m_serverProc.state() != QProcess::NotRunning) {
        appendLog("[braid] stopping braid-serve…");
        m_serverProc.terminate();
        if (!m_serverProc.waitForFinished(2000))
            m_serverProc.kill();
    }
    m_running = false;
    m_healthy = false;
    m_statusText = "OFFLINE";
    emit stateChanged();
}

void BraidBackend::restartServer() {
    stopServer();
    QTimer::singleShot(300, this, &BraidBackend::launchServer);
}

void BraidBackend::switchRevision(const QString &rev) {
    m_revision = rev;
    emit stateChanged();
    if (!m_healthy)
        return;
    m_loadingModel = true;
    m_errorText.clear();
    m_statusText = "LOADING @" + rev.toUpper() + "…";
    emit stateChanged();

    QNetworkRequest req(QUrl(apiBase() + "/v1/model/load"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    QJsonObject body;
    body["revision"] = rev;
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_loadingModel = false;
        if (reply->error() != QNetworkReply::NoError) {
            m_errorText = "Model load failed: " + reply->errorString();
            m_statusText = "ERROR";
            emit stateChanged();
            return;
        }
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object().toVariantMap();
        applyStateJson(obj);
    });
}

void BraidBackend::copyLaunchCommand() {
    if (auto *cb = QGuiApplication::clipboard())
        cb->setText(launchCommand());
}

void BraidBackend::clearLogs() {
    m_logs.clear();
    emit logsChanged();
}

void BraidBackend::pollGpus() {
    if (m_gpuProc.state() != QProcess::NotRunning)
        return;
    m_gpuProc.start("nvidia-smi",
                    {"--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw",
                     "--format=csv,noheader,nounits"});
}

void BraidBackend::pollHealth() {
    if (m_healthInFlight)
        return;
    m_healthInFlight = true;
    QNetworkRequest req(QUrl(apiBase() + "/health"));
    req.setTransferTimeout(1200);
    auto *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_healthInFlight = false;
        if (reply->error() != QNetworkReply::NoError) {
            const bool wasHealthy = m_healthy;
            m_healthy = false;
            if (!m_running)
                m_statusText = "OFFLINE";
            if (wasHealthy)
                emit stateChanged();
            return;
        }
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object();
        const bool ok = obj.value("ok").toBool(false);
        const bool becameHealthy = (!m_healthy && ok);
        m_healthy = ok;
        m_vramMb = obj.value("vram_mb").toDouble();
        if (ok) {
            const QString rev = obj.value("revision").toString(m_revision);
            const int k = obj.value("strand_k").toInt(m_strandK);
            m_revision = rev;
            m_strandK = k;
            ensureArraysForK(k);
            if (!m_loadingModel)
                m_statusText = QString("LIVE · %1 · %2 SELVES · :%3").arg(rev.toUpper()).arg(k).arg(m_port);
        }
        emit stateChanged();
        if (becameHealthy)
            fetchFullState();
    });
}

void BraidBackend::fetchFullState() {
    QNetworkRequest req(QUrl(apiBase() + "/v1/state"));
    auto *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object().toVariantMap();
        applyStateJson(obj);
    });
}

void BraidBackend::applyStateJson(const QVariantMap &obj) {
    if (obj.contains("revision"))
        m_revision = obj.value("revision").toString();
    if (obj.contains("vram_mb"))
        m_vramMb = obj.value("vram_mb").toDouble();
    if (obj.contains("local_models"))
        m_localModels = obj.value("local_models").toList();
    if (obj.contains("self_names")) {
        QStringList sn;
        for (const QVariant &v : obj.value("self_names").toList())
            sn << v.toString();
        if (!sn.isEmpty())
            m_selfNames = sn;
    }

    const QVariantMap arch = obj.value("arch").toMap();
    if (!arch.isEmpty()) {
        m_strandK = std::max(1, arch.value("strand_k", 5).toInt());
        m_strandKGrown = arch.value("strand_k_grown", 0).toInt();
        ensureArraysForK(m_strandK);
        QStringList lls;
        for (const QVariant &v : arch.value("strand_link_layers").toList())
            lls << QString::number(v.toInt());
        m_archSummary = QString("d%1 · %2L · links[%3] · M%4 · E-AttnRes(%5)")
                            .arg(arch.value("hidden_size").toInt())
                            .arg(arch.value("num_layers").toInt())
                            .arg(lls.join(','))
                            .arg(arch.value("strand_merge_layer").toInt())
                            .arg(arch.value("energy_steps").toInt());
    }

    const QVariantMap st = obj.value("strands").toMap();
    if (!st.isEmpty()) {
        m_strandCut = st.value("strand_cut").toBool();
        m_strandDeltaOff = st.value("strand_delta_off").toBool();
        const QVariantList mx = st.value("mix").toList();
        if (mx.size() == m_strandK) {
            m_mixAuto = false;
            m_mixWeights = mx;
        } else {
            m_mixAuto = true;
        }
        const QVariantList pr = st.value("present").toList();
        if (!pr.isEmpty()) {
            for (int i = 0; i < m_strandK; ++i)
                m_presentMask[i] = pr.contains(i);
        } else {
            for (int i = 0; i < m_strandK; ++i)
                m_presentMask[i] = true;
        }
        const QVariantList voff = st.value("value_off").toList();
        for (int i = 0; i < m_strandK; ++i)
            m_valueOffMask[i] = voff.contains(i);
        const QVariantList hm = st.value("strand_hear").toList();
        if (hm.size() == m_strandK) {
            m_hearMatrix = hm;
        } else {
            m_hearMatrix.clear();
            for (int r = 0; r < m_strandK; ++r) {
                QVariantList row;
                for (int s = 0; s < m_strandK; ++s) row.append(1);
                m_hearMatrix.append(QVariant(row));
            }
        }
        emit strandsChanged();
    }

    const QVariantMap lv = obj.value("levers").toMap();
    if (!lv.isEmpty()) {
        m_egvLoaded = lv.value("bank_loaded").toBool();
        m_egvSite = lv.value("site", m_egvSite).toInt();
        m_leverRule = lv.value("rule", "K").toString();
        m_leverSpan = lv.value("span", "decode").toString();
        const QVariantMap doses = lv.value("doses").toMap();
        m_doseV7 = doses.value("V7", 0.0).toDouble();
        m_doseVrep = doses.value("Vrepperp", 0.0).toDouble();
        m_doseVmargin = doses.value("Vmargin", 0.0).toDouble();
        m_doseVeos = doses.value("Veos", 0.0).toDouble();
        const QVariantMap meta = lv.value("meta").toMap();
        if (m_egvLoaded && !meta.isEmpty()) {
            m_egvMetaText = QString("Bank L%1 · %2 toks · cos(Vrep,V7)=%3 · %4s")
                                .arg(meta.value("site").toInt())
                                .arg(meta.value("n_tokens").toInt())
                                .arg(meta.value("cos_Vrep_V7").toDouble(), 0, 'f', 3)
                                .arg(meta.value("build_s").toDouble(), 0, 'f', 1);
        } else {
            m_egvMetaText = "No EGV bank built yet for @" + m_revision;
        }
        emit leversChanged();
    }

    if (obj.contains("link_mass") && !obj.value("link_mass").toMap().isEmpty())
        m_linkMass = obj.value("link_mass").toMap();
    if (obj.contains("telemetry"))
        m_telemetry = obj.value("telemetry").toMap();
    emit telemetryChanged();

    m_statusText = QString("LIVE · %1 · %2 SELVES · :%3").arg(m_revision.toUpper()).arg(m_strandK).arg(m_port);
    emit stateChanged();
}

void BraidBackend::pushStrandsState() {
    if (!m_healthy)
        return;
    QJsonObject body;
    body["strand_cut"] = m_strandCut;
    body["strand_delta_off"] = m_strandDeltaOff;

    QJsonArray pres;
    for (int i = 0; i < m_presentMask.size(); ++i)
        if (m_presentMask[i].toBool()) pres.append(i);
    body["present"] = (pres.size() == m_strandK) ? QJsonValue(QJsonValue::Null) : QJsonValue(pres);

    if (m_mixAuto) {
        body["mix"] = QJsonValue::Null;
    } else {
        QJsonArray mx;
        for (int i = 0; i < m_strandK; ++i) {
            const bool p = (i < m_presentMask.size()) ? m_presentMask[i].toBool() : true;
            mx.append(p ? m_mixWeights[i].toDouble() : 0.0);
        }
        body["mix"] = mx;
    }

    QJsonArray voff;
    for (int i = 0; i < m_valueOffMask.size(); ++i)
        if (m_valueOffMask[i].toBool()) voff.append(i);
    body["value_off"] = voff;

    QJsonArray hm;
    for (int r = 0; r < m_strandK; ++r) {
        QJsonArray row;
        const QVariantList rl = (r < m_hearMatrix.size()) ? m_hearMatrix[r].toList() : QVariantList();
        for (int s = 0; s < m_strandK; ++s)
            row.append((s < rl.size()) ? rl[s].toInt() : 1);
        hm.append(row);
    }
    body["strand_hear"] = hm;

    QNetworkRequest req(QUrl(apiBase() + "/v1/strands/state"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            m_errorText = "Strands sync failed: " + reply->errorString();
            emit stateChanged();
        }
    });
}

void BraidBackend::pushLeversState() {
    if (!m_healthy)
        return;
    QJsonObject doses;
    if (std::abs(m_doseV7) >= 1e-4) doses["V7"] = m_doseV7;
    if (std::abs(m_doseVrep) >= 1e-4) doses["Vrepperp"] = m_doseVrep;
    if (std::abs(m_doseVmargin) >= 1e-4) doses["Vmargin"] = m_doseVmargin;
    if (std::abs(m_doseVeos) >= 1e-4) doses["Veos"] = m_doseVeos;

    QJsonObject body;
    body["doses"] = doses;
    body["rule"] = m_leverRule;
    body["span"] = m_leverSpan;

    QNetworkRequest req(QUrl(apiBase() + "/v1/levers"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, reply, &QNetworkReply::deleteLater);
}

// ── Strands mutators ──────────────────────────────────────────────────────────

void BraidBackend::toggleCut() {
    m_strandCut = !m_strandCut;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::toggleDeltas() {
    m_strandDeltaOff = !m_strandDeltaOff;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setVoiceAuto(bool on) {
    m_mixAuto = on;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setMixWeight(int idx, double val) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    m_mixAuto = false;
    m_mixWeights[idx] = std::max(0.0, val);
    double sum = 0.0;
    for (const QVariant &v : m_mixWeights) sum += v.toDouble();
    if (sum <= 1e-6) m_mixWeights[idx] = 0.01;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setSoloSelf(int idx) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    m_mixAuto = false;
    for (int i = 0; i < m_strandK; ++i) {
        m_mixWeights[i] = (i == idx) ? 1.0 : 0.0;
        m_presentMask[i] = true;
    }
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::setEvenMix() {
    ensureArraysForK(m_strandK);
    m_mixAuto = false;
    int nP = 0;
    for (int i = 0; i < m_strandK; ++i)
        if (m_presentMask[i].toBool()) ++nP;
    if (nP == 0) {
        for (int i = 0; i < m_strandK; ++i) m_presentMask[i] = true;
        nP = m_strandK;
    }
    for (int i = 0; i < m_strandK; ++i)
        m_mixWeights[i] = m_presentMask[i].toBool() ? (1.0 / double(nP)) : 0.0;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::togglePresent(int idx) {
    ensureArraysForK(m_strandK);
    if (idx < 0 || idx >= m_strandK) return;
    int count = 0;
    for (const QVariant &v : m_presentMask)
        if (v.toBool()) ++count;
    if (m_presentMask[idx].toBool() && count <= 1)
        return; // keep at least 1 self present
    m_presentMask[idx] = !m_presentMask[idx].toBool();
    if (!m_presentMask[idx].toBool())
        m_mixWeights[idx] = 0.0;
    emit strandsChanged();
    m_strandsDebounce.start();
}

void BraidBackend::toggleHearCell(int reader, int source) {
    ensureArraysForK(m_strandK);
    if (reader < 0 || reader >= m_strandK || source < 0 || source >= m_strandK || reader == source)
        return;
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
            else if (preset == "none") row.append(r == s ? 1 : 0);
            else if (preset == "ring") row.append((s == r || s == (r + m_strandK - 1) % m_strandK) ? 1 : 0);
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

// ── Experiments ───────────────────────────────────────────────────────────────

void BraidBackend::runWeave(const QString &prompt, const QString &mode) {
    if (!m_healthy || m_weaveRunning)
        return;
    m_weaveRunning = true;
    m_weavePrompt = prompt;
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

    QNetworkRequest req(QUrl(apiBase() + "/v1/strands/generate"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_weaveRunning = false;
        if (reply->error() != QNetworkReply::NoError) {
            m_errorText = "Generate failed: " + reply->errorString();
            emit weaveChanged();
            emit stateChanged();
            return;
        }
        const auto map = QJsonDocument::fromJson(reply->readAll()).object().toVariantMap();
        m_weaveGenerated = map.value("generated").toString();
        m_weaveTokens = map.value("tokens").toList();
        m_weaveLeadShare = map.value("lead_share").toList();
        m_weaveSwitches = map.value("switches").toInt();
        m_weaveTokPerSec = map.value("tok_per_sec").toDouble();
        if (!map.value("link_mass").toMap().isEmpty())
            m_linkMass = map.value("link_mass").toMap();
        if (!map.value("telemetry").toMap().isEmpty())
            m_telemetry = map.value("telemetry").toMap();
        emit weaveChanged();
        emit telemetryChanged();
    });
}

void BraidBackend::runCompare(const QString &prompt) {
    if (!m_healthy || m_compareRunning)
        return;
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

    QNetworkRequest req(QUrl(apiBase() + "/v1/strands/compare"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_compareRunning = false;
        if (reply->error() != QNetworkReply::NoError) {
            m_errorText = "Compare failed: " + reply->errorString();
            emit weaveChanged();
            emit stateChanged();
            return;
        }
        const auto map = QJsonDocument::fromJson(reply->readAll()).object().toVariantMap();
        m_compareRuns = map.value("runs").toMap();
        emit weaveChanged();
    });
}

void BraidBackend::runSelves(const QString &trunk, const QVariantList &selves, int generateTokens, int targetSelf) {
    if (!m_healthy || m_selvesRunning)
        return;
    m_selvesRunning = true;
    m_errorText.clear();
    emit selvesChanged();
    emit stateChanged();

    QJsonObject body;
    body["trunk"] = trunk;
    body["selves"] = QJsonArray::fromVariantList(selves);
    body["generate_tokens"] = generateTokens;
    body["target_self"] = targetSelf;
    body["temperature"] = m_temperature;
    body["repetition_penalty"] = m_repPenalty;
    body["seed"] = m_seed;

    QNetworkRequest req(QUrl(apiBase() + "/v1/strands/selves"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_selvesRunning = false;
        if (reply->error() != QNetworkReply::NoError) {
            m_errorText = "Selves probe failed: " + reply->errorString();
            emit selvesChanged();
            emit stateChanged();
            return;
        }
        const auto map = QJsonDocument::fromJson(reply->readAll()).object().toVariantMap();
        m_selvesOutputs = map.value("selves").toList();
        m_selvesElapsedMs = map.value("elapsed_ms").toDouble();
        if (!map.value("link_mass").toMap().isEmpty())
            m_linkMass = map.value("link_mass").toMap();
        if (!map.value("telemetry").toMap().isEmpty())
            m_telemetry = map.value("telemetry").toMap();
        emit selvesChanged();
        emit telemetryChanged();
    });
}

// ── EGV & Levers ──────────────────────────────────────────────────────────────

void BraidBackend::buildEgv(int site, int nSeqs, int seqLen) {
    if (!m_healthy || m_egvBuilding)
        return;
    m_egvBuilding = true;
    m_egvSite = site;
    m_egvMetaText = QString("Building EGV bank at L%1 (%2 seqs × %3 tok)…").arg(site).arg(nSeqs).arg(seqLen);
    emit leversChanged();

    QJsonObject body;
    body["site"] = site;
    body["n_seqs"] = nSeqs;
    body["seq_len"] = seqLen;

    QNetworkRequest req(QUrl(apiBase() + "/v1/egv/build"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument(body).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_egvBuilding = false;
        if (reply->error() != QNetworkReply::NoError) {
            m_egvMetaText = "EGV build failed: " + reply->errorString();
            emit leversChanged();
            return;
        }
        fetchFullState();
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

// ── Grow & Local Models ───────────────────────────────────────────────────────

QString BraidBackend::selfLabel(int idx) const {
    if (idx >= 0 && idx < m_selfNames.size() && !m_selfNames[idx].isEmpty())
        return m_selfNames[idx];
    return QString("S%1").arg(idx);
}

void BraidBackend::startGrow(const QVariantMap &config) {
    if (!m_healthy || m_growRunning)
        return;
    m_growRunning = true;
    m_growStage = "starting";
    m_growStep = 0;
    m_growTotal = 1;
    m_growLoss = 0.0;
    m_growError.clear();
    m_growMessage = "Launching braid-grow on GPU…";
    emit growChanged();

    QNetworkRequest req(QUrl(apiBase() + "/v1/grow/start"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QJsonDocument::fromVariant(config).toJson(QJsonDocument::Compact));
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        if (reply->error() != QNetworkReply::NoError) {
            m_growRunning = false;
            m_growStage = "error";
            m_growError = reply->errorString() + " " + QString::fromUtf8(reply->readAll());
            m_growMessage = "Failed to start grow job.";
            emit growChanged();
            return;
        }
        m_growTimer.start();
        pollGrowStatus();
    });
}

void BraidBackend::cancelGrow() {
    if (!m_healthy)
        return;
    QNetworkRequest req(QUrl(apiBase() + "/v1/grow/cancel"));
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    auto *reply = m_net.post(req, QByteArray("{}"));
    connect(reply, &QNetworkReply::finished, reply, &QNetworkReply::deleteLater);
}

void BraidBackend::pollGrowStatus() {
    if (!m_healthy || m_growPollInFlight)
        return;
    m_growPollInFlight = true;
    QNetworkRequest req(QUrl(apiBase() + "/v1/grow/status"));
    auto *reply = m_net.get(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        m_growPollInFlight = false;
        if (reply->error() != QNetworkReply::NoError)
            return;
        const auto obj = QJsonDocument::fromJson(reply->readAll()).object().toVariantMap();
        const bool wasRunning = m_growRunning;
        m_growRunning = obj.value("running").toBool();
        m_growStage = obj.value("stage", "idle").toString();
        m_growStep = obj.value("step").toInt();
        m_growTotal = obj.value("total").toInt();
        if (!obj.value("loss").isNull())
            m_growLoss = obj.value("loss").toDouble();
        m_growMessage = obj.value("message").toString();
        m_growError = obj.value("error").toString();
        if (obj.contains("history"))
            m_growHistory = obj.value("history").toList();
        if (obj.contains("local_models")) {
            m_localModels = obj.value("local_models").toList();
            emit stateChanged();
        }
        const QVariantMap res = obj.value("result").toMap();
        if (!res.isEmpty() && res.value("ok").toBool())
            m_growLastOutput = res.value("output_name").toString();
        emit growChanged();
        if (wasRunning && !m_growRunning) {
            m_growTimer.stop();
            fetchFullState();
        }
    });
}

void BraidBackend::loadLocalModel(const QString &name) {
    switchRevision("local:" + name);
}

void BraidBackend::deleteLocalModel(const QString &name) {
    if (!m_healthy)
        return;
    QNetworkRequest req(QUrl(apiBase() + "/v1/models/local/" + name));
    auto *reply = m_net.deleteResource(req);
    connect(reply, &QNetworkReply::finished, this, [this, reply]() {
        reply->deleteLater();
        fetchFullState();
    });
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
    call << QString() << (directory ? QString("Select Corpus Folder") : QString("Select Corpus Files (PDF / MD / TXT)")) << options;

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
    if (response != 0)
        return;
    const QStringList uris = results.value("uris").toStringList();
    QStringList localPaths;
    for (const QString &u : uris) {
        const QUrl url(u);
        if (url.isLocalFile())
            localPaths << url.toLocalFile();
    }
    if (!localPaths.isEmpty())
        emit pathPicked(m_pickTargetIdx, localPaths.join(", "));
}
