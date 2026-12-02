#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QTimer>

#include "backend.h"
#include "link_canvas.h"
#include "theme.h"

int main(int argc, char *argv[]) {
    QString snapshotPrefix;
    for (int i = 1; i < argc; ++i) {
        if (QString::fromLocal8Bit(argv[i]) == "--snapshot" && i + 1 < argc) {
            snapshotPrefix = QString::fromLocal8Bit(argv[i + 1]);
            qputenv("QT_QPA_PLATFORM", "offscreen");
            break;
        }
    }

    QQuickStyle::setStyle("Material");
    QGuiApplication app(argc, argv);
    app.setApplicationName("Braid");
    app.setDesktopFileName("braid");

    qmlRegisterType<LinkMassCanvas>("Braid", 1, 0, "LinkMassCanvas");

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
            const QStringList names = {"weave", "selves", "links", "levers", "logs", "grow"};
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
