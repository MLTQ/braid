#include <QCoreApplication>
#include <QDir>
#ifndef BRAID_HEADLESS_CLI
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>
#endif

#include <QJsonDocument>
#include <QJsonObject>
#include <atomic>
#include <csignal>
#include <cstdio>

static std::atomic<bool> gPretrainCancel{false};
static void handlePretrainSigInt(int) { gPretrainCancel.store(true); }

#include "engine/braid_engine.h"
#include "engine/http_api.h"
#ifndef BRAID_HEADLESS_CLI
#include "backend.h"
#include "lens_canvas.h"
#include "link_canvas.h"
#include "theme.h"
#endif

int main(int argc, char *argv[]) {
    bool serveMode = false;
    bool trainTorus = false;
    bool benchTorus = false;
    bool verifyGrads = false;
    bool verifyPretrainGrads = false;
    bool verifyMuseGrads = false;
    bool trainMuses = false;
    bool benchMuses = false;
    bool tokenizeStream = false;
    bool genReasoningShard = false;
    bool pretrainToroid = false;
    bool evalToroid = false;
    bool probePlatonic = false;
    QString outJsonPath;
    int evalBatches = 16;
    QString serveHost = "127.0.0.1";
    int servePort = 8011;
    QString serveRev = "main";
    int serveGpu = -1;
    QString snapshotPrefix;

    // --tokenize-stream / --gen-reasoning-shard options
    QString tokOutDir = "/run/media/m/Lore/braid_pretrain/tokens";
    QString tokPrefix = "shard";
    int64_t tokShardTokens = 100000000LL;
    int64_t tokValTokens = 0;
    int tokThreads = 0;
    QString reasonOutFile = "/run/media/m/Lore/braid_pretrain/tokens/reasoning_0000.btok";
    int64_t reasonTargetTokens = 50000000LL;
    uint64_t reasonSeed = 42ULL;

    // --pretrain-toroid options
    braid::BraidEngine::PretrainConfig pcfg;

    // --train-muses / --bench-muses options
    braid::BraidEngine::MuseTrainConfig mcfg;
    bool museBaseExplicit = false;
    bool revExplicit = false;

    // --train-torus / --bench-torus options
    QString torusMode; // "" = auto from checkpoint in --bench-torus; defaults to "strand" in --train-torus
    QString torusOut = "torus-v2";
    QString benchPassesStr = "1,2,3,4,6,8,12";
    int torusPasses = 4;
    int torusSteps = 120;
    int torusSeqLen = 128;
    int torusGradAccum = 2;
    int torusDeltaRank = 16;
    int torusLinkRank = 16;
    int torusOutRank = 32;
    float torusLr = 4e-4f;
    float torusGateLr = 4e-3f;
    float torusMultiSelfMix = 0.25f;
    float benchFixedDt = 0.0f;
    bool torusAblation1P = false;
    bool torusSaveOverlay = true;
    bool torusFixedPasses = true;
    std::vector<std::string> torusCorpus;

    for (int i = 1; i < argc; ++i) {
        const QString a = QString::fromLocal8Bit(argv[i]);
        if (a == "--serve") {
            serveMode = true;
        } else if (a == "--train-torus") {
            trainTorus = true;
        } else if (a == "--bench-torus") {
            benchTorus = true;
        } else if (a == "--verify-torus-grads") {
            verifyGrads = true;
        } else if (a == "--verify-pretrain-grads") {
            verifyPretrainGrads = true;
        } else if (a == "--verify-muse-grads") {
            verifyMuseGrads = true;
        } else if (a == "--train-muses") {
            trainMuses = true;
        } else if (a == "--bench-muses") {
            benchMuses = true;
        } else if (a == "--muses-dir" && i + 1 < argc) {
            mcfg.musesDir = QString::fromLocal8Bit(argv[++i]).toStdString();
        } else if (a == "--base-model" && i + 1 < argc) {
            mcfg.baseModel = QString::fromLocal8Bit(argv[++i]).toStdString();
            museBaseExplicit = true;
        } else if (a == "--solo-steps" && i + 1 < argc) {
            mcfg.soloSteps = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--choir-steps" && i + 1 < argc) {
            mcfg.choirSteps = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--link-lr" && i + 1 < argc) {
            mcfg.linkLr = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--router-aux" && i + 1 < argc) {
            mcfg.routerAuxWeight = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--recombine-mix" && i + 1 < argc) {
            mcfg.recombineMix = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--wiki-upsample" && i + 1 < argc) {
            mcfg.wikiUpsample = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--zero-asym-ablation") {
            mcfg.zeroAsymAblation = true;
        } else if (a == "--tokenize-stream") {
            tokenizeStream = true;
        } else if (a == "--gen-reasoning-shard") {
            genReasoningShard = true;
        } else if (a == "--pretrain-toroid") {
            pretrainToroid = true;
        } else if (a == "--eval-toroid") {
            evalToroid = true;
        } else if (a == "--probe-platonic") {
            probePlatonic = true;
        } else if (a == "--out-json" && i + 1 < argc) {
            outJsonPath = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--curriculum") {
            pcfg.useCurriculum = true;
        } else if (a == "--curriculum-file" && i + 1 < argc) {
            pcfg.curriculumFile = QString::fromLocal8Bit(argv[++i]).toStdString();
            pcfg.useCurriculum = true;
        } else if (a == "--depth-curriculum") {
            pcfg.depthCurriculum = true;
        } else if (a == "--curriculum-steps" && i + 1 < argc) {
            pcfg.curriculumSteps = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--eval-suite" && i + 1 < argc) {
            pcfg.evalSuiteDir = QString::fromLocal8Bit(argv[++i]).toStdString();
        } else if (a == "--eval-batches" && i + 1 < argc) {
            evalBatches = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--out-dir" && i + 1 < argc) {
            tokOutDir = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--prefix" && i + 1 < argc) {
            tokPrefix = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--shard-tokens" && i + 1 < argc) {
            tokShardTokens = QString::fromLocal8Bit(argv[++i]).toLongLong();
        } else if (a == "--val-tokens" && i + 1 < argc) {
            tokValTokens = QString::fromLocal8Bit(argv[++i]).toLongLong();
        } else if (a == "--threads" && i + 1 < argc) {
            tokThreads = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--out-file" && i + 1 < argc) {
            reasonOutFile = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--target-tokens" && i + 1 < argc) {
            reasonTargetTokens = QString::fromLocal8Bit(argv[++i]).toLongLong();
        } else if (a == "--run-name" && i + 1 < argc) {
            std::string rn = QString::fromLocal8Bit(argv[++i]).toStdString();
            pcfg.runName = rn;
            mcfg.runName = rn;
        } else if (a == "--data-dir" && i + 1 < argc) {
            pcfg.dataDir = QString::fromLocal8Bit(argv[++i]).toStdString();
        } else if (a == "--run-dir" && i + 1 < argc) {
            std::string rd = QString::fromLocal8Bit(argv[++i]).toStdString();
            pcfg.runDir = rd;
            mcfg.runDir = rd;
        } else if (a == "--dim" && i + 1 < argc) {
            pcfg.hiddenSize = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--heads" && i + 1 < argc) {
            pcfg.numHeads = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--kv-heads" && i + 1 < argc) {
            pcfg.numKvHeads = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--head-dim" && i + 1 < argc) {
            pcfg.headDim = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--ffn" && i + 1 < argc) {
            pcfg.intermediateSize = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--pre-layers" && i + 1 < argc) {
            pcfg.preludeLayers = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--core-layers" && i + 1 < argc) {
            pcfg.coreLayers = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--coda-layers" && i + 1 < argc) {
            pcfg.codaLayers = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--phase-dim" && i + 1 < argc) {
            pcfg.phaseDim = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--batch-size" && i + 1 < argc) {
            pcfg.batchSize = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--bptt-steps" && i + 1 < argc) {
            int bs = QString::fromLocal8Bit(argv[++i]).toInt();
            pcfg.bpttSteps = bs;
            mcfg.bpttSteps = bs;
        } else if (a == "--aux-pass0" && i + 1 < argc) {
            pcfg.auxPass0Weight = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--aux-every" && i + 1 < argc) {
            pcfg.auxPass0Every = std::max(1, QString::fromLocal8Bit(argv[++i]).toInt());
        } else if (a == "--no-muon") {
            pcfg.useMuon = false;
        } else if (a == "--muon-lr-mult" && i + 1 < argc) {
            pcfg.muonLrMult = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--no-act-cache") {
            pcfg.cacheActivations = false;
        } else if (a == "--warmup" && i + 1 < argc) {
            pcfg.warmupSteps = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--stop-step" && i + 1 < argc) {
            pcfg.stopStep = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--eval-every" && i + 1 < argc) {
            pcfg.evalEvery = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--save-every" && i + 1 < argc) {
            pcfg.saveEvery = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--min-lr" && i + 1 < argc) {
            pcfg.minLr = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--wd" && i + 1 < argc) {
            pcfg.weightDecay = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--grad-clip" && i + 1 < argc) {
            pcfg.gradClip = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--seed" && i + 1 < argc) {
            uint64_t sd = QString::fromLocal8Bit(argv[++i]).toULongLong();
            pcfg.seed = sd;
            mcfg.seed = sd;
            reasonSeed = sd;
        } else if (a == "--resume") {
            pcfg.resume = true;
        } else if (a == "--no-symlink") {
            pcfg.exportSymlink = false;
            mcfg.exportSymlink = false;
        } else if (a == "--bench-passes" && i + 1 < argc) {
            benchPassesStr = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--fixed-dt" && i + 1 < argc) {
            benchFixedDt = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--host" && i + 1 < argc) {
            serveHost = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--port" && i + 1 < argc) {
            servePort = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--revision" && i + 1 < argc) {
            serveRev = QString::fromLocal8Bit(argv[++i]);
            revExplicit = true;
        } else if (a == "--gpu" && i + 1 < argc) {
            serveGpu = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--mode" && i + 1 < argc) {
            torusMode = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--output" && i + 1 < argc) {
            torusOut = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--passes" && i + 1 < argc) {
            int p = QString::fromLocal8Bit(argv[++i]).toInt();
            torusPasses = p;
            pcfg.maxPasses = p;
            mcfg.maxPasses = p;
        } else if (a == "--steps" && i + 1 < argc) {
            int s = QString::fromLocal8Bit(argv[++i]).toInt();
            torusSteps = s;
            pcfg.totalSteps = s;
        } else if (a == "--seq-len" && i + 1 < argc) {
            int sl = QString::fromLocal8Bit(argv[++i]).toInt();
            torusSeqLen = sl;
            pcfg.seqLen = sl;
            mcfg.seqLen = sl;
        } else if (a == "--grad-accum" && i + 1 < argc) {
            int ga = QString::fromLocal8Bit(argv[++i]).toInt();
            torusGradAccum = ga;
            pcfg.gradAccum = ga;
            mcfg.gradAccum = ga;
        } else if (a == "--delta-rank" && i + 1 < argc) {
            int dr = QString::fromLocal8Bit(argv[++i]).toInt();
            torusDeltaRank = dr;
            mcfg.deltaRank = dr;
        } else if (a == "--link-rank" && i + 1 < argc) {
            int lrk = QString::fromLocal8Bit(argv[++i]).toInt();
            torusLinkRank = lrk;
            mcfg.linkRank = lrk;
        } else if (a == "--out-rank" && i + 1 < argc) {
            torusOutRank = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--lr" && i + 1 < argc) {
            float l = QString::fromLocal8Bit(argv[++i]).toFloat();
            torusLr = l;
            pcfg.maxLr = l;
            mcfg.lr = l;
        } else if (a == "--gate-lr" && i + 1 < argc) {
            torusGateLr = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--multiself-mix" && i + 1 < argc) {
            torusMultiSelfMix = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--ablation-1pass") {
            torusAblation1P = true;
        } else if (a == "--full-ckpt") {
            torusSaveOverlay = false;
        } else if (a == "--random-passes") {
            torusFixedPasses = false;
        } else if (a == "--corpus" && i + 1 < argc) {
            torusCorpus.push_back(QString::fromLocal8Bit(argv[++i]).toStdString());
        } else if (a == "--snapshot" && i + 1 < argc) {
            snapshotPrefix = QString::fromLocal8Bit(argv[++i]);
            qputenv("QT_QPA_PLATFORM", "offscreen");
        }
    }

    // Native Pretraining Verification: Flash GQA + Toroid v2 Bridge/Leaky + End-to-End 7L GradCheck
    if (verifyPretrainGrads) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        return eng.verifyPretrainGradients() ? 0 : 1;
    }

    // Phase-2 Nine Greek Muses Toroid Choir Gradient Verification (`braid --verify-muse-grads`)
    if (verifyMuseGrads) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        return eng.verifyMuseGradients() ? 0 : 1;
    }

    // Phase-2 Nine Greek Muses Toroid Choir Trainer (`braid --train-muses`)
    if (trainMuses) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        if (!museBaseExplicit && revExplicit) mcfg.baseModel = serveRev.toStdString();
        gPretrainCancel.store(false);
        std::signal(SIGINT, handlePretrainSigInt);
        std::signal(SIGTERM, handlePretrainSigInt);
        QJsonObject res = eng.trainMuseChoir(mcfg, gPretrainCancel);
        fprintf(stdout, "\n=== MUSE CHOIR TRAIN RESULT ===\n%s\n",
                QJsonDocument(res).toJson(QJsonDocument::Indented).constData());
        fflush(stdout);
        return res.value("ok").toBool() ? 0 : 1;
    }

    // Phase-2 Nine Greek Muses Choir Multi-Pass Benchmark (`braid --bench-muses`)
    if (benchMuses) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        if (!eng.loadModel(serveRev.toStdString(), &err)) {
            fprintf(stderr, "[braid] Model load failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> passes;
        for (const QString &tok : benchPassesStr.split(',', Qt::SkipEmptyParts)) {
            int p = tok.trimmed().toInt();
            if (p >= 1 && p <= 64) passes.push_back(p);
        }
        if (passes.empty()) passes = {1, 2, 4, 8};
        QJsonObject res = eng.evalMuseChoir(mcfg.musesDir, passes);
        fprintf(stdout, "\n=== MUSE CHOIR BENCH RESULT ===\n%s\n",
                QJsonDocument(res).toJson(QJsonDocument::Indented).constData());
        fflush(stdout);
        return res.value("ok").toBool() ? 0 : 1;
    }

    // Multi-threaded Binary Token Shard Builder (`fetch_corpus.py | braid --tokenize-stream`)
    if (tokenizeStream) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stderr, "%s\n", s.c_str());
            fflush(stderr);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] init failed: %s\n", err.c_str());
            return 1;
        }
        return eng.tokenizeStreamToShards(tokOutDir.toStdString(), tokPrefix.toStdString(),
                                          tokShardTokens, tokValTokens, tokThreads) ? 0 : 1;
    }

    // Pure-C++ Synthetic Latent-Reasoning Token Shard Generator (`braid --gen-reasoning-shard`)
    if (genReasoningShard) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] init failed: %s\n", err.c_str());
            return 1;
        }
        return eng.generateReasoningShard(reasonOutFile.toStdString(), reasonTargetTokens, reasonSeed) ? 0 : 1;
    }

    // Native Platonic Representation Stability & Compositional Reasoning Probe (`braid --probe-platonic`)
    if (probePlatonic) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        QJsonObject res = eng.probePlatonicRepresentations(serveRev.toStdString(), outJsonPath.toStdString());
        if (outJsonPath.isEmpty()) {
            // Print summary without bulky gram arrays
            QJsonObject compact = res;
            compact.remove("gram_n1");
            compact.remove("gram_n4");
            fprintf(stdout, "\n=== PLATONIC PROBE RESULT ===\n%s\n",
                    QJsonDocument(compact).toJson(QJsonDocument::Indented).constData());
        } else {
            fprintf(stdout, "Saved full Platonic probe JSON (with 20x20 Gram matrices) -> %s\n",
                    outJsonPath.toUtf8().constData());
        }
        fflush(stdout);
        return res.value("ok").toBool() ? 0 : 1;
    }

    // Standalone Multi-Tier Toroid Validation Suite Evaluator (`braid --eval-toroid`)
    if (evalToroid) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> passes;
        for (const QString &tok : benchPassesStr.split(',', Qt::SkipEmptyParts)) {
            int p = tok.trimmed().toInt();
            if (p >= 1 && p <= 64) passes.push_back(p);
        }
        if (passes.empty()) passes = {1, 2, 4, 8};
        std::string sDir = pcfg.evalSuiteDir.empty() ? "/run/media/m/Lore/braid_pretrain/curriculum/val" : pcfg.evalSuiteDir;
        QJsonObject res = eng.evalToroidSuite(serveRev.toStdString(), sDir, passes, pcfg.batchSize, pcfg.seqLen, evalBatches);
        fprintf(stdout, "\n=== EVAL SUITE RESULT ===\n%s\n",
                QJsonDocument(res).toJson(QJsonDocument::Indented).constData());
        fflush(stdout);
        return res.value("ok").toBool() ? 0 : 1;
    }

    // From-Scratch Native Single-Stream Toroid v2 Pretrainer (`braid --pretrain-toroid`)
    if (pretrainToroid) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        gPretrainCancel.store(false);
        std::signal(SIGINT, handlePretrainSigInt);
        std::signal(SIGTERM, handlePretrainSigInt);
        QJsonObject res = eng.pretrainToroidFromScratch(pcfg, gPretrainCancel);
        fprintf(stdout, "\n=== PRETRAIN RESULT ===\n%s\n",
                QJsonDocument(res).toJson(QJsonDocument::Indented).constData());
        fflush(stdout);
        return res.value("ok").toBool() ? 0 : 1;
    }

    // Numerical Finite-Difference Verification of Exact CUDA Backward Kernels & 40L Multi-Lap BPTT
    if (verifyGrads) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        if (!eng.loadModel(serveRev.toStdString(), &err)) {
            fprintf(stderr, "[braid] Model load failed: %s\n", err.c_str());
            return 1;
        }
        return eng.verifyTorusGradients() ? 0 : 1;
    }

    // Native CUDA Toroidal Failure-Horizon & Capability Benchmark (`braid --bench-torus`)
    if (benchTorus) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        if (!eng.loadModel(serveRev.toStdString(), &err)) {
            fprintf(stderr, "[braid] Model load failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> passes;
        for (const QString &tok : benchPassesStr.split(',', Qt::SkipEmptyParts)) {
            int p = tok.trimmed().toInt();
            if (p >= 1 && p <= 64) passes.push_back(p);
        }
        if (passes.empty()) passes = {1, 2, 3, 4, 6, 8, 12};
        std::string mOv = (torusMode == "strand" || torusMode == "torus") ? torusMode.toStdString() : "";
        eng.runToroidalBenchmark(passes, mOv, benchFixedDt);
        return 0;
    }

    // Native CUDA Toroidal Trainer & Head-to-Head Benchmark (`braid --train-torus`)
    if (trainTorus) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "%s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<std::string> modes;
        if (torusMode == "both") modes = {"strand", "torus"};
        else modes = {torusMode.isEmpty() ? std::string("strand") : torusMode.toStdString()};

        std::atomic<bool> cancel{false};
        for (const auto &m : modes) {
            braid::TorusTrainConfig tc;
            tc.baseModel = serveRev.toStdString();
            tc.mode = m;
            tc.outputName = (modes.size() > 1) ? (torusOut.toStdString() + "-" + m) : torusOut.toStdString();
            tc.maxPasses = torusPasses;
            tc.loopStart = (m == "torus") ? 10 : 18;
            tc.loopEnd = 30;
            tc.deltaRank = torusDeltaRank;
            tc.linkRank = torusLinkRank;
            tc.outRank = torusOutRank;
            tc.steps = torusSteps;
            tc.seqLen = torusSeqLen;
            tc.gradAccum = torusGradAccum;
            tc.lr = torusLr;
            tc.gateLr = torusGateLr;
            tc.multiSelfMix = torusMultiSelfMix;
            tc.ablationOnePass = torusAblation1P;
            tc.saveOverlayOnly = torusSaveOverlay;
            tc.fixedPasses = torusFixedPasses;
            tc.corpusPaths = torusCorpus;
            QJsonObject res = eng.trainToroidalModel(tc, cancel);
            fprintf(stdout, "\n=== RESULT (%s) ===\n%s\n", m.c_str(),
                    QJsonDocument(res).toJson(QJsonDocument::Indented).constData());
            fflush(stdout);
        }
        return 0;
    }

    // Headless native C++/CUDA API server mode (`braid --serve`)
    if (serveMode) {
        QCoreApplication app(argc, argv);
        braid::BraidEngine eng;
        eng.setLogCallback([](const std::string &s) {
            fprintf(stdout, "[braid-cuda] %s\n", s.c_str());
            fflush(stdout);
        });
        QString root = qEnvironmentVariable("BRAID_HOME");
        if (root.isEmpty()) root = QDir::homePath() + "/Code/Braid";
        std::string err;
        if (!eng.init(root.toStdString(), serveGpu, &err)) {
            fprintf(stderr, "[braid] CUDA init failed: %s\n", err.c_str());
            return 1;
        }
        if (!eng.loadModel(serveRev.toStdString(), &err)) {
            fprintf(stderr, "[braid] Model load failed: %s\n", err.c_str());
            return 1;
        }
        braid::EmbeddedHttpApi api(&eng);
        api.setLogCallback([](const QString &s) {
            fprintf(stdout, "[braid-api] %s\n", s.toUtf8().constData());
            fflush(stdout);
        });
        QString apiErr;
        if (!api.start(serveHost, servePort, &apiErr)) {
            fprintf(stderr, "[braid] HTTP listen failed: %s\n", apiErr.toUtf8().constData());
            return 1;
        }
        return app.exec();
    }

#ifdef BRAID_HEADLESS_CLI
    fprintf(stderr, "braid_cli (headless CUDA build) requires a CLI mode: --pretrain-toroid, --eval-toroid, --probe-platonic, --train-muses, --bench-muses, --gen-reasoning-shard, --verify-pretrain-grads, --serve\n");
    return 1;
#else
    QQuickStyle::setStyle("Material");
    QGuiApplication app(argc, argv);
    app.setApplicationName("Braid");
    app.setDesktopFileName("braid");

    qmlRegisterType<LinkMassCanvas>("Braid", 1, 0, "LinkMassCanvas");
    qmlRegisterType<StrandLensCanvas>("Braid", 1, 0, "StrandLensCanvas");

    Theme theme;
    BraidBackend backend;

    QQmlApplicationEngine engine;
    engine.rootContext()->setContextProperty("theme", &theme);
    engine.rootContext()->setContextProperty("backend", &backend);

    QObject::connect(&engine, &QQmlApplicationEngine::objectCreationFailed,
                     &app, []() { QCoreApplication::exit(-1); }, Qt::QueuedConnection);
    engine.load(QUrl(QStringLiteral("qrc:/Main.qml")));

    if (!snapshotPrefix.isEmpty() && !engine.rootObjects().isEmpty()) {
        auto *win = qobject_cast<QQuickWindow *>(engine.rootObjects().first());
        if (win) {
            win->resize(1280, 860);
            win->show();
            const QStringList names = {"weave", "selves", "links", "levers", "logs", "grow", "lens", "affect"};
            int idx = 0;
            auto *timer = new QTimer(&app);
            timer->setInterval(260);
            QObject::connect(timer, &QTimer::timeout, &app, [snapshotPrefix, names, idx, win, timer]() mutable {
                if (idx >= names.size()) {
                    timer->stop();
                    QCoreApplication::quit();
                    return;
                }
                const QString name = names[idx];
                win->setProperty("activeTab", idx);
                QCoreApplication::processEvents();
                QTimer::singleShot(120, win, [snapshotPrefix, win, name]() {
                    win->grabWindow().save(snapshotPrefix + "_" + name + ".png");
                });
                ++idx;
            });
            QTimer::singleShot(350, timer, qOverload<>(&QTimer::start));
        }
    }

    return app.exec();
#endif
}
