#include <QCoreApplication>
#include <QDir>
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>

#include <cstdio>

#include "backend.h"
#include "engine/braid_engine.h"
#include "engine/http_api.h"
#include "lens_canvas.h"
#include "link_canvas.h"
#include "theme.h"

int main(int argc, char *argv[]) {
    bool serveMode = false;
    QString serveHost = "127.0.0.1";
    int servePort = 8011;
    QString serveRev = "main";
    int serveGpu = -1;
    QString snapshotPrefix;

    for (int i = 1; i < argc; ++i) {
        const QString a = QString::fromLocal8Bit(argv[i]);
        if (a == "--serve") {
            serveMode = true;
        } else if (a == "--host" && i + 1 < argc) {
            serveHost = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--port" && i + 1 < argc) {
            servePort = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--revision" && i + 1 < argc) {
            serveRev = QString::fromLocal8Bit(argv[++i]);
        } else if (a == "--gpu" && i + 1 < argc) {
            serveGpu = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (a == "--snapshot" && i + 1 < argc) {
            snapshotPrefix = QString::fromLocal8Bit(argv[++i]);
            qputenv("QT_QPA_PLATFORM", "offscreen");
        }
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
