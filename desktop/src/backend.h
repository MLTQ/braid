#pragma once

#include <QNetworkAccessManager>
#include <QObject>
#include <QProcess>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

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

    // Actions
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

    // Experiments
    Q_INVOKABLE void runWeave(const QString &prompt, const QString &mode = "fronted");
    Q_INVOKABLE void runCompare(const QString &prompt);
    Q_INVOKABLE void runSelves(const QString &trunk, const QVariantList &selves, int generateTokens = 0, int targetSelf = -1);

    // EGV & Levers
    Q_INVOKABLE void buildEgv(int site, int nSeqs = 10, int seqLen = 36);
    Q_INVOKABLE void resetLevers();

    // Grow & Local Models
    Q_INVOKABLE void startGrow(const QVariantMap &config);
    Q_INVOKABLE void cancelGrow();
    Q_INVOKABLE void loadLocalModel(const QString &name);
    Q_INVOKABLE void deleteLocalModel(const QString &name);
    Q_INVOKABLE QString selfLabel(int idx) const;
    Q_INVOKABLE void pickPathForSelf(int selfIdx, bool directory);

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
    void pathPicked(int selfIdx, const QString &paths);

private:
    QString apiBase() const;
    void appendLog(const QString &line);
    void pollHealth();
    void fetchFullState();
    void applyStateJson(const QVariantMap &obj);
    void pushStrandsState();
    void pushLeversState();
    void pollGpus();
    void pollGrowStatus();
    void ensureArraysForK(int k);

    QString m_projectRoot;
    QString m_revision = "main";
    QString m_host = "127.0.0.1";
    int m_port = 8011;
    int m_gpuIndex = 1; // RTX 4090 by default

    bool m_running = false;
    bool m_healthy = false;
    bool m_loadingModel = false;
    QString m_statusText = "OFFLINE";
    QString m_errorText;
    double m_vramMb = 0.0;
    int m_strandK = 5;
    int m_strandKGrown = 1;
    QStringList m_selfNames = {"S0", "S1", "S2", "S3", "S4 (Tweets)"};
    QVariantList m_localModels;
    QString m_archSummary = "d1024 · 40L · L11,15,19,23,26,29 · M30 · E-AttnRes(2)";
    QVariantList m_gpuInfo;
    QString m_logs;

    QString m_lawName = "tsumugi";
    double m_temperature = 0.75;
    double m_minP = 0.0;
    double m_repPenalty = 1.2;
    int m_maxTokens = 48;
    int m_seed = 42;

    bool m_mixAuto = true;
    QVariantList m_mixWeights;
    QVariantList m_presentMask;
    bool m_strandCut = false;
    bool m_strandDeltaOff = false;
    QVariantList m_hearMatrix;
    QVariantList m_valueOffMask;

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
    QString m_egvMetaText = "No EGV bank built yet for this revision";
    double m_doseV7 = 0.0;
    double m_doseVrep = 0.0;
    double m_doseVmargin = 0.0;
    double m_doseVeos = 0.0;
    QString m_leverRule = "K";
    QString m_leverSpan = "decode";

    bool m_growRunning = false;
    QString m_growStage = "idle";
    int m_growStep = 0;
    int m_growTotal = 0;
    double m_growLoss = 0.0;
    QString m_growMessage = "Ready to grow new selves from textbooks, notes, or novel characters.";
    QString m_growError;
    QString m_growLastOutput;
    QVariantList m_growHistory;
    int m_pickTargetIdx = -1;
    QString m_pickRequestPath;

    QProcess m_serverProc;
    QProcess m_gpuProc;
    QNetworkAccessManager m_net;
    QTimer m_healthTimer;
    QTimer m_gpuTimer;
    QTimer m_growTimer;
    QTimer m_strandsDebounce;
    QTimer m_leversDebounce;
    bool m_healthInFlight = false;
    bool m_growPollInFlight = false;

private slots:
    void onPortalResponse(uint response, const QVariantMap &results);
};
