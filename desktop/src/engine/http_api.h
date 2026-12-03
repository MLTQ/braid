#pragma once

#include <QObject>
#include <QTcpServer>
#include <QTcpSocket>

#include <functional>

namespace braid {

class BraidEngine;

// Lightweight embedded HTTP/1.1 API server exposing /health, /v1/state, /v1/chat/completions,
// /v1/weave, /v1/selves, /v1/lesion, /v1/lens/trace, /v1/affect, /v1/strands, /v1/levers.
// Runs inside the single braid binary with zero external runtime dependencies.
class EmbeddedHttpApi : public QObject {
    Q_OBJECT
public:
    explicit EmbeddedHttpApi(BraidEngine *engine, QObject *parent = nullptr);
    ~EmbeddedHttpApi() override;

    bool start(const QString &host, int port, QString *err = nullptr);
    void stop();
    bool isRunning() const { return m_server.isListening(); }
    int port() const { return m_server.serverPort(); }

    void setLogCallback(std::function<void(const QString &)> cb) { m_logCb = std::move(cb); }

private slots:
    void onNewConnection();

private:
    void handleRequest(QTcpSocket *sock, const QByteArray &raw);
    static void sendJson(QTcpSocket *sock, int status, const QByteArray &json);

    BraidEngine *m_engine = nullptr;
    QTcpServer m_server;
    std::function<void(const QString &)> m_logCb;
};

} // namespace braid
