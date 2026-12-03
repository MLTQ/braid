#include <QCoreApplication>
#include <QDir>
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>

#include <QJsonDocument>
#include <QJsonObject>
#include <atomic>
#include <cstdio>

#include "backend.h"
#include "engine/braid_engine.h"
#include "engine/http_api.h"
#include "lens_canvas.h"
#include "link_canvas.h"
#include "theme.h"

int main(int argc, char *argv[]) {
    bool serveMode = false;
    bool trainTorus = false;
    bool benchTorus = false;
    QString serveHost = "127.0.0.1";
    int servePort = 8011;
    QString serveRev = "main";
    int serveGpu = -1;
    QString snapshotPrefix;

    // --train-torus / --bench-torus options
    QString torusMode = "both"; // "strand" | "torus" | "both"
    QString torusOut = "torus";
    QString benchPassesStr = "1,2,3,4,5,6,8,10,12";
    int torusPasses = 3;
    int torusSteps = 60;
    int torusSeqLen = 128;
    float torusLr = 4e-4f;
    float torusGateLr = 4e-3f;
    std::vector<std::string> torusCorpus;

    for (int i = 1; i < argc; ++i) {
        const QString a = QString::fromLocal8Bit(argv[i]);
        if (a == "--serve") {
            serveMode = true;
        } else if (a == "--train-torus") {
            trainTorus = true;
        } else if (a == "--bench-torus") {
            benchTorus = true;
        } else if (a == "--bench-passes" && i + 1 < argc) {
            benchPassesStr = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--host" && i + 1 < argc) {
            serveHost = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--port" && i + 1 < argc) {
            servePort = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--revision" && i + 1 < argc) {
            serveRev = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--gpu" && i + 1 < argc) {
            serveGpu = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--mode" && i + 1 < argc) {
            torusMode = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--output" && i + 1 < argc) {
            torusOut = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--passes" && i + 1 < argc) {
            torusPasses = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--steps" && i + 1 < argc) {
            torusSteps = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--seq-len" && i + 1 < argc) {
            torusSeqLen = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--lr" && i + 1 < argc) {
            torusLr = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--gate-lr" && i + 1 < argc) {
            torusGateLr = QString::fromLocal8Bit(argv[++i]).toFloat();
        } else if (a == "--corpus" && i + 1 < argc) {
            torusCorpus.push_back(QString::fromLocal8Bit(argv[++i]).toStdString());
        } else if (a == "--snapshot" && i + 1 < argc) {
            snapshotPrefix = QString::fromLocal8Bit(argv[++i]);
            qputenv("QT_QPA_PLATFORM", "offscreen");
        }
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
            if (p >= 1 && p <= 12) passes.push_back(p);
        }
        if (passes.empty()) passes = {1, 2, 3, 4, 5, 6, 8, 10, 12};
        std::string mOv = (torusMode == "strand" || torusMode == "torus") ? torusMode.toStdString() : "";
        eng.runToroidalBenchmark(passes, mOv);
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
        else modes = {torusMode.toStdString()};

        std::atomic<bool> cancel{false};
        for (const auto &m : modes) {
            braid::TorusTrainConfig tc;
            tc.baseModel = serveRev.toStdString();
            tc.mode = m;
            tc.outputName = (modes.size() > 1) ? (torusOut.toStdString() + "-" + m) : torusOut.toStdString();
            tc.maxPasses = torusPasses;
            tc.loopStart = (m == "torus") ? 10 : 18;
            tc.loopEnd = 30;
            tc.steps = torusSteps;
            tc.seqLen = torusSeqLen;
            tc.lr = torusLr;
            tc.gateLr = torusGateLr;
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
}
