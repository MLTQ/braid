#pragma once

#include "engine/braid_engine.h"
#include "engine/http_api.h"

#include <QObject>
#include <QProcess>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

class BraidBackend : public QObject {
    Q_OBJECT

    // Engine & status
    Q_PROPERTY(QString revision READ revision WRITE setRevision NOTIFY stateChanged)
    Q_PROPERTY(QString host READ host WRITE setHost NOTIFY stateChanged)
    Q_PROPERTY(int port READ port WRITE setPort NOTIFY stateChanged)
    Q_PROPERTY(int gpuIndex READ gpuIndex WRITE setGpuIndex NOTIFY stateChanged)
    Q_PROPERTY(bool running READ running NOTIFY stateChanged)
    Q_PROPERTY(bool healthy READ healthy NOTIFY stateChanged)
    Q_PROPERTY(bool loadingModel READ loadingModel NOTIFY stateChanged)
    Q_PROPERTY(QString statusText READ statusText NOTIFY stateChanged)
    Q_PROPERTY(QString errorText READ errorText NOTIFY stateChanged)
    Q_PROPERTY(double vramMb READ vramMb NOTIFY stateChanged)
    Q_PROPERTY(int strandK READ strandK NOTIFY stateChanged)
    Q_PROPERTY(int strandKGrown READ strandKGrown NOTIFY stateChanged)
    Q_PROPERTY(QStringList selfNames READ selfNames NOTIFY stateChanged)
    Q_PROPERTY(QVariantList localModels READ localModels NOTIFY stateChanged)
    Q_PROPERTY(QString archSummary READ archSummary NOTIFY stateChanged)
    Q_PROPERTY(QString launchCommand READ launchCommand NOTIFY stateChanged)
    Q_PROPERTY(QVariantList gpuInfo READ gpuInfo NOTIFY gpuChanged)
    Q_PROPERTY(QString logs READ logs NOTIFY logsChanged)

    // Sampling law
    Q_PROPERTY(QString lawName READ lawName WRITE setLawName NOTIFY stateChanged)
    Q_PROPERTY(double temperature READ temperature WRITE setTemperature NOTIFY stateChanged)
    Q_PROPERTY(double minP READ minP WRITE setMinP NOTIFY stateChanged)
    Q_PROPERTY(double repPenalty READ repPenalty WRITE setRepPenalty NOTIFY stateChanged)
    Q_PROPERTY(int maxTokens READ maxTokens WRITE setMaxTokens NOTIFY stateChanged)
    Q_PROPERTY(int seed READ seed WRITE setSeed NOTIFY stateChanged)

    // Strands live controls
    Q_PROPERTY(bool mixAuto READ mixAuto NOTIFY strandsChanged)
    Q_PROPERTY(QVariantList mixWeights READ mixWeights NOTIFY strandsChanged)
    Q_PROPERTY(QVariantList presentMask READ presentMask NOTIFY strandsChanged)
    Q_PROPERTY(bool strandCut READ strandCut NOTIFY strandsChanged)
    Q_PROPERTY(bool strandDeltaOff READ strandDeltaOff NOTIFY strandsChanged)
    Q_PROPERTY(QVariantList hearMatrix READ hearMatrix NOTIFY strandsChanged)
    Q_PROPERTY(QVariantList valueOffMask READ valueOffMask NOTIFY strandsChanged)
    Q_PROPERTY(QString voiceSummary READ voiceSummary NOTIFY strandsChanged)
    Q_PROPERTY(int loopPasses READ loopPasses NOTIFY strandsChanged)
    Q_PROPERTY(QString loopMode READ loopMode NOTIFY strandsChanged)
    Q_PROPERTY(bool torusPresent READ torusPresent NOTIFY strandsChanged)
    Q_PROPERTY(bool torusEulerScale READ torusEulerScale NOTIFY strandsChanged)

    // [1] WEAVE + 4-way Compare
    Q_PROPERTY(bool weaveRunning READ weaveRunning NOTIFY weaveChanged)
    Q_PROPERTY(QString weavePrompt READ weavePrompt NOTIFY weaveChanged)
    Q_PROPERTY(QString weaveGenerated READ weaveGenerated NOTIFY weaveChanged)
    Q_PROPERTY(QVariantList weaveTokens READ weaveTokens NOTIFY weaveChanged)
    Q_PROPERTY(QVariantList weaveLeadShare READ weaveLeadShare NOTIFY weaveChanged)
    Q_PROPERTY(int weaveSwitches READ weaveSwitches NOTIFY weaveChanged)
    Q_PROPERTY(double weaveTokPerSec READ weaveTokPerSec NOTIFY weaveChanged)
    Q_PROPERTY(bool compareRunning READ compareRunning NOTIFY weaveChanged)
    Q_PROPERTY(QVariantMap compareRuns READ compareRuns NOTIFY weaveChanged)

    // [2] SELVES Memory Lab
    Q_PROPERTY(bool selvesRunning READ selvesRunning NOTIFY selvesChanged)
    Q_PROPERTY(QVariantList selvesOutputs READ selvesOutputs NOTIFY selvesChanged)
    Q_PROPERTY(double selvesElapsedMs READ selvesElapsedMs NOTIFY selvesChanged)

    // [3] LINKS & Telemetry
    Q_PROPERTY(QVariantMap linkMass READ linkMass NOTIFY telemetryChanged)
    Q_PROPERTY(QVariantMap telemetry READ telemetry NOTIFY telemetryChanged)

    // [4] LEVERS / EGV Steering
    Q_PROPERTY(bool egvLoaded READ egvLoaded NOTIFY leversChanged)
    Q_PROPERTY(bool egvBuilding READ egvBuilding NOTIFY leversChanged)
    Q_PROPERTY(int egvSite READ egvSite WRITE setEgvSite NOTIFY leversChanged)
    Q_PROPERTY(QString egvMetaText READ egvMetaText NOTIFY leversChanged)
    Q_PROPERTY(double doseV7 READ doseV7 WRITE setDoseV7 NOTIFY leversChanged)
    Q_PROPERTY(double doseVrep READ doseVrep WRITE setDoseVrep NOTIFY leversChanged)
    Q_PROPERTY(double doseVmargin READ doseVmargin WRITE setDoseVmargin NOTIFY leversChanged)
    Q_PROPERTY(double doseVeos READ doseVeos WRITE setDoseVeos NOTIFY leversChanged)
    Q_PROPERTY(QString leverRule READ leverRule WRITE setLeverRule NOTIFY leversChanged)
    Q_PROPERTY(QString leverSpan READ leverSpan WRITE setLeverSpan NOTIFY leversChanged)
    Q_PROPERTY(int activeLeverCount READ activeLeverCount NOTIFY leversChanged)

    // [6] GROW Trainer
    Q_PROPERTY(bool growRunning READ growRunning NOTIFY growChanged)
    Q_PROPERTY(QString growStage READ growStage NOTIFY growChanged)
    Q_PROPERTY(int growStep READ growStep NOTIFY growChanged)
    Q_PROPERTY(int growTotal READ growTotal NOTIFY growChanged)
    Q_PROPERTY(double growLoss READ growLoss NOTIFY growChanged)
    Q_PROPERTY(QString growMessage READ growMessage NOTIFY growChanged)
    Q_PROPERTY(QString growError READ growError NOTIFY growChanged)
    Q_PROPERTY(QString growLastOutput READ growLastOutput NOTIFY growChanged)
    Q_PROPERTY(QVariantList growHistory READ growHistory NOTIFY growChanged)

    // [7] LENS (Multi-Strand Optical Lenses)
    Q_PROPERTY(bool lensRunning READ lensRunning NOTIFY lensChanged)
    Q_PROPERTY(QVariantMap lensTrace READ lensTrace NOTIFY lensChanged)
    Q_PROPERTY(double lensElapsedMs READ lensElapsedMs NOTIFY lensChanged)

    // [8] AFFECT (Per-Strand Affect Lab)
    Q_PROPERTY(bool affectLoaded READ affectLoaded NOTIFY affectChanged)
    Q_PROPERTY(bool affectBuilding READ affectBuilding NOTIFY affectChanged)
    Q_PROPERTY(QVariantList affectAxes READ affectAxes NOTIFY affectChanged)
    Q_PROPERTY(QVariantMap affectMatrix READ affectMatrix NOTIFY affectChanged)
    Q_PROPERTY(QString affectSpan READ affectSpan NOTIFY affectChanged)
    Q_PROPERTY(QString affectMetaText READ affectMetaText NOTIFY affectChanged)
    Q_PROPERTY(int activeAffectCount READ activeAffectCount NOTIFY affectChanged)

public:
    explicit BraidBackend(QObject *parent = nullptr);
    ~BraidBackend() override;

    // Getters
    QString revision() const { return m_revision; }
    QString host() const { return m_host; }
    int port() const { return m_port; }
    int gpuIndex() const { return m_gpuIndex; }
    bool running() const { return m_running; }
    bool healthy() const { return m_healthy; }
    bool loadingModel() const { return m_loadingModel; }
    QString statusText() const { return m_statusText; }
    QString errorText() const { return m_errorText; }
    double vramMb() const { return m_vramMb; }
    int strandK() const { return m_strandK; }
    int strandKGrown() const { return m_strandKGrown; }
    QStringList selfNames() const { return m_selfNames; }
    QVariantList localModels() const { return m_localModels; }
    QString archSummary() const { return m_archSummary; }
    QString launchCommand() const;
    QVariantList gpuInfo() const { return m_gpuInfo; }
    QString logs() const { return m_logs; }

    QString lawName() const { return m_lawName; }
    double temperature() const { return m_temperature; }
    double minP() const { return m_minP; }
    double repPenalty() const { return m_repPenalty; }
    int maxTokens() const { return m_maxTokens; }
    int seed() const { return m_seed; }

    bool mixAuto() const { return m_mixAuto; }
    QVariantList mixWeights() const { return m_mixWeights; }
    QVariantList presentMask() const { return m_presentMask; }
    bool strandCut() const { return m_strandCut; }
    bool strandDeltaOff() const { return m_strandDeltaOff; }
    QVariantList hearMatrix() const { return m_hearMatrix; }
    QVariantList valueOffMask() const { return m_valueOffMask; }
    QString voiceSummary() const;
    int loopPasses() const { return m_loopPasses; }
    QString loopMode() const { return m_loopMode; }
    bool torusPresent() const { return m_torusPresent; }
    bool torusEulerScale() const { return m_torusEulerScale; }

    bool weaveRunning() const { return m_weaveRunning; }
    QString weavePrompt() const { return m_weavePrompt; }
    QString weaveGenerated() const { return m_weaveGenerated; }
    QVariantList weaveTokens() const { return m_weaveTokens; }
    QVariantList weaveLeadShare() const { return m_weaveLeadShare; }
    int weaveSwitches() const { return m_weaveSwitches; }
    double weaveTokPerSec() const { return m_weaveTokPerSec; }
    bool compareRunning() const { return m_compareRunning; }
    QVariantMap compareRuns() const { return m_compareRuns; }

    bool selvesRunning() const { return m_selvesRunning; }
    QVariantList selvesOutputs() const { return m_selvesOutputs; }
    double selvesElapsedMs() const { return m_selvesElapsedMs; }

    QVariantMap linkMass() const { return m_linkMass; }
    QVariantMap telemetry() const { return m_telemetry; }

    bool egvLoaded() const { return m_egvLoaded; }
    bool egvBuilding() const { return m_egvBuilding; }
    int egvSite() const { return m_egvSite; }
    QString egvMetaText() const { return m_egvMetaText; }
    double doseV7() const { return m_doseV7; }
    double doseVrep() const { return m_doseVrep; }
    double doseVmargin() const { return m_doseVmargin; }
    double doseVeos() const { return m_doseVeos; }
    QString leverRule() const { return m_leverRule; }
    QString leverSpan() const { return m_leverSpan; }
    int activeLeverCount() const;

    bool growRunning() const { return m_growRunning; }
    QString growStage() const { return m_growStage; }
    int growStep() const { return m_growStep; }
    int growTotal() const { return m_growTotal; }
    double growLoss() const { return m_growLoss; }
    QString growMessage() const { return m_growMessage; }
    QString growError() const { return m_growError; }
    QString growLastOutput() const { return m_growLastOutput; }
    QVariantList growHistory() const { return m_growHistory; }

    bool lensRunning() const { return m_lensRunning; }
    QVariantMap lensTrace() const { return m_lensTrace; }
    double lensElapsedMs() const { return m_lensElapsedMs; }

    bool affectLoaded() const { return m_affectLoaded; }
    bool affectBuilding() const { return m_affectBuilding; }
    QVariantList affectAxes() const { return m_affectAxes; }
    QVariantMap affectMatrix() const { return m_affectMatrix; }
    QString affectSpan() const { return m_affectSpan; }
    QString affectMetaText() const { return m_affectMetaText; }
    int activeAffectCount() const;

    // Setters
    void setRevision(const QString &rev);
    void setHost(const QString &h);
    void setPort(int p);
    void setGpuIndex(int g);
    void setLawName(const QString &l);
    void setTemperature(double v);
    void setMinP(double v);
    void setRepPenalty(double v);
    void setMaxTokens(int v);
    void setSeed(int v);
    void setEgvSite(int s);
    void setDoseV7(double v);
    void setDoseVrep(double v);
    void setDoseVmargin(double v);
    void setDoseVeos(double v);
    void setLeverRule(const QString &r);
    void setLeverSpan(const QString &s);

    // Actions (all run in-process on native C++/CUDA engine!)
    Q_INVOKABLE void launchServer();
    Q_INVOKABLE void stopServer();
    Q_INVOKABLE void restartServer();
    Q_INVOKABLE void switchRevision(const QString &rev);
    Q_INVOKABLE void copyLaunchCommand();
    Q_INVOKABLE void clearLogs();

    // Strands controls
    Q_INVOKABLE void toggleCut();
    Q_INVOKABLE void toggleDeltas();
    Q_INVOKABLE void setVoiceAuto(bool on);
    Q_INVOKABLE void setMixWeight(int idx, double val);
    Q_INVOKABLE void setSoloSelf(int idx);
    Q_INVOKABLE void setEvenMix();
    Q_INVOKABLE void togglePresent(int idx);
    Q_INVOKABLE void toggleHearCell(int reader, int source);
    Q_INVOKABLE void setHearPreset(const QString &preset);
    Q_INVOKABLE void toggleValueOff(int idx);
    Q_INVOKABLE void resetStrands();
    Q_INVOKABLE void setLoopPasses(int passes);
    Q_INVOKABLE void setLoopMode(const QString &mode);

    // Experiments
    Q_INVOKABLE void runWeave(const QString &prompt, const QString &mode = "fronted");
    Q_INVOKABLE void runCompare(const QString &prompt);
    Q_INVOKABLE void runSelves(const QString &trunk, const QVariantList &selves, int generateTokens = 0, int targetSelf = -1);

    // EGV & Levers
    Q_INVOKABLE void buildEgv(int site, int nSeqs = 10, int seqLen = 36);
    Q_INVOKABLE void resetLevers();

    // Grow & Local Models
    Q_INVOKABLE void startGrow(const QVariantMap &config);
    Q_INVOKABLE void startTorusTrain(const QVariantMap &config);
    Q_INVOKABLE void cancelGrow();
    Q_INVOKABLE void loadLocalModel(const QString &name);
    Q_INVOKABLE void deleteLocalModel(const QString &name);
    Q_INVOKABLE QString selfLabel(int idx) const;
    Q_INVOKABLE void pickPathForSelf(int selfIdx, bool directory);

    // [7] LENS & [8] AFFECT actions
    Q_INVOKABLE void runLensTrace(const QString &prompt, int generateTokens = 0);
    Q_INVOKABLE void buildAffectBank();
    Q_INVOKABLE void setAffectDose(const QString &target, const QString &axis, double dose);
    Q_INVOKABLE void setAffectSpan(const QString &span);
    Q_INVOKABLE void applyAffectPreset(const QString &preset);
    Q_INVOKABLE void resetAffect(const QString &target = "");
    Q_INVOKABLE double affectDoseFor(const QString &target, const QString &axis) const;
    Q_INVOKABLE int strandAffectCount(const QString &target) const;

signals:
    void stateChanged();
    void gpuChanged();
    void logsChanged();
    void strandsChanged();
    void weaveChanged();
    void selvesChanged();
    void telemetryChanged();
    void leversChanged();
    void growChanged();
    void lensChanged();
    void affectChanged();
    void pathPicked(int selfIdx, const QString &paths);

private slots:
    void onPortalResponse(uint response, const QVariantMap &results);

private:
    void appendLog(const QString &line);
    void enqueueGpuJob(std::function<void()> fn);
    void refreshStateFromEngine();
    void scanLocalModels();
    void pushStrandsState();
    void pushLeversState();
    void pushAffectState();
    void pollGpus();
    void ensureArraysForK(int k);

    // Native C++/CUDA engine & optional embedded HTTP API
    std::unique_ptr<braid::BraidEngine> m_engine;
    std::unique_ptr<braid::EmbeddedHttpApi> m_httpApi;
    bool m_engineInited = false;
    std::atomic<bool> m_growCancel{false};

    // Dedicated GPU worker thread (never blocks Qt UI)
    std::thread m_worker;
    std::mutex m_qMutex;
    std::condition_variable m_qCv;
    std::deque<std::function<void()>> m_jobQueue;
    bool m_workerQuit = false;

    QString m_projectRoot;
    QString m_revision = "main";
    QString m_host = "127.0.0.1";
    int m_port = 8011;
    int m_gpuIndex = -1; // -1 = auto-select GPU with most free VRAM

    bool m_running = false;
    bool m_healthy = false;
    bool m_loadingModel = false;
    QString m_statusText = "READY (NATIVE CUDA)";
    QString m_errorText;
    double m_vramMb = 0.0;
    int m_strandK = 5;
    int m_strandKGrown = 1;
    QStringList m_selfNames = {"Atlas", "Lyra", "Corvus", "Wren", "Nova"};
    QVariantList m_localModels;
    QString m_archSummary = "d1024 · 40L · links[11,15,19,23,26,29] · M30 · Native CUDA";
    QVariantList m_gpuInfo;
    QString m_logs;

    QString m_lawName = "tsumugi";
    double m_temperature = 0.75;
    double m_minP = 0.0;
    double m_repPenalty = 1.2;
    int m_maxTokens = 80;
    int m_seed = 42;

    bool m_mixAuto = true;
    QVariantList m_mixWeights;
    QVariantList m_presentMask;
    bool m_strandCut = false;
    bool m_strandDeltaOff = false;
    QVariantList m_hearMatrix;
    QVariantList m_valueOffMask;
    int m_loopPasses = 1;
    QString m_loopMode = "strand";
    bool m_torusPresent = false;
    bool m_torusEulerScale = false;

    bool m_weaveRunning = false;
    QString m_weavePrompt;
    QString m_weaveGenerated;
    QVariantList m_weaveTokens;
    QVariantList m_weaveLeadShare;
    int m_weaveSwitches = 0;
    double m_weaveTokPerSec = 0.0;
    bool m_compareRunning = false;
    QVariantMap m_compareRuns;

    bool m_selvesRunning = false;
    QVariantList m_selvesOutputs;
    double m_selvesElapsedMs = 0.0;

    QVariantMap m_linkMass;
    QVariantMap m_telemetry;

    bool m_egvLoaded = false;
    bool m_egvBuilding = false;
    int m_egvSite = 18;
    QString m_egvMetaText = "Click BUILD EGV BANK to extract orthogonal steering axes at L18 (~1s CUDA)";
    double m_doseV7 = 0.0;
    double m_doseVrep = 0.0;
    double m_doseVmargin = 0.0;
    double m_doseVeos = 0.0;
    QString m_leverRule = "K";
    QString m_leverSpan = "decode";

    bool m_growRunning = false;
    QString m_growStage = "idle";
    int m_growStep = 0;
    int m_growTotal = 1;
    double m_growLoss = 0.0;
    QString m_growMessage = "Ready — native C++/CUDA two-stage grow_strands trainer";
    QString m_growError;
    QString m_growLastOutput;
    QVariantList m_growHistory;

    bool m_lensRunning = false;
    QVariantMap m_lensTrace;
    double m_lensElapsedMs = 0.0;

    bool m_affectLoaded = false;
    bool m_affectBuilding = false;
    QVariantList m_affectAxes;
    QVariantMap m_affectMatrix;
    QString m_affectSpan = "uniform";
    QString m_affectMetaText = "8 contrastive affect axes (click BUILD or move any slider to auto-build in ~1s CUDA)";

    QProcess m_gpuProc;
    QTimer m_gpuTimer;
    QTimer m_strandsDebounce;
    QTimer m_leversDebounce;
    QTimer m_affectDebounce;

    int m_pickTargetIdx = -1;
    QString m_pickRequestPath;
};
