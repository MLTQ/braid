#include "http_api.h"
#include "braid_engine.h"

#include <QHostAddress>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <chrono>

namespace braid {

EmbeddedHttpApi::EmbeddedHttpApi(BraidEngine *engine, QObject *parent)
    : QObject(parent), m_engine(engine) {
    connect(&m_server, &QTcpServer::newConnection, this, &EmbeddedHttpApi::onNewConnection);
}

EmbeddedHttpApi::~EmbeddedHttpApi() {
    stop();
}

bool EmbeddedHttpApi::start(const QString &host, int port, QString *err) {
    stop();
    QHostAddress addr = (host == "0.0.0.0") ? QHostAddress::Any : QHostAddress(host);
    if (addr.isNull()) addr = QHostAddress::LocalHost;
    if (!m_server.listen(addr, quint16(port))) {
        if (err) *err = m_server.errorString();
        return false;
    }
    if (m_logCb) m_logCb(QString("Embedded HTTP API listening on http://%1:%2").arg(addr.toString()).arg(port));
    return true;
}

void EmbeddedHttpApi::stop() {
    if (m_server.isListening()) {
        m_server.close();
        if (m_logCb) m_logCb("Embedded HTTP API stopped");
    }
}

void EmbeddedHttpApi::onNewConnection() {
    while (QTcpSocket *sock = m_server.nextPendingConnection()) {
        auto *buf = new QByteArray();
        connect(sock, &QTcpSocket::readyRead, this, [this, sock, buf]() {
            buf->append(sock->readAll());
            int hdrEnd = buf->indexOf("\r\n\r\n");
            if (hdrEnd < 0) return;
            QByteArray hdr = buf->left(hdrEnd);
            int contentLen = 0;
            for (const QByteArray &line : hdr.split('\n')) {
                if (line.toLower().startsWith("content-length:")) {
                    contentLen = line.mid(15).trimmed().toInt();
                }
            }
            if (buf->size() < hdrEnd + 4 + contentLen) return;
            QByteArray req = *buf;
            buf->clear();
            handleRequest(sock, req);
        });
        connect(sock, &QTcpSocket::disconnected, sock, [sock, buf]() {
            delete buf;
            sock->deleteLater();
        });
    }
}

void EmbeddedHttpApi::sendJson(QTcpSocket *sock, int status, const QByteArray &json) {
    QByteArray reason = (status == 200) ? "OK" : (status == 404 ? "Not Found" : "Bad Request");
    QByteArray resp;
    resp.append("HTTP/1.1 " + QByteArray::number(status) + " " + reason + "\r\n");
    resp.append("Content-Type: application/json\r\n");
    resp.append("Access-Control-Allow-Origin: *\r\n");
    resp.append("Content-Length: " + QByteArray::number(json.size()) + "\r\n");
    resp.append("Connection: close\r\n\r\n");
    resp.append(json);
    sock->write(resp);
    sock->flush();
    sock->disconnectFromHost();
}

void EmbeddedHttpApi::handleRequest(QTcpSocket *sock, const QByteArray &raw) {
    int hdrEnd = raw.indexOf("\r\n\r\n");
    QByteArray firstLine = raw.left(raw.indexOf("\r\n"));
    QList<QByteArray> parts = firstLine.split(' ');
    if (parts.size() < 2) {
        sendJson(sock, 400, "{\"error\":\"malformed request\"}");
        return;
    }
    QByteArray method = parts[0];
    QByteArray path = parts[1];
    int qIdx = path.indexOf('?');
    if (qIdx >= 0) path = path.left(qIdx);
    QByteArray bodyBytes = (hdrEnd >= 0) ? raw.mid(hdrEnd + 4) : QByteArray();
    QJsonObject body = QJsonDocument::fromJson(bodyBytes).object();

    if (method == "OPTIONS") {
        QByteArray resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                          "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                          "Access-Control-Allow-Headers: Content-Type, Authorization\r\n\r\n";
        sock->write(resp);
        sock->disconnectFromHost();
        return;
    }

    if (!m_engine) {
        sendJson(sock, 500, "{\"error\":\"engine unavailable\"}");
        return;
    }

    if (path == "/health") {
        QJsonObject h;
        h["ok"] = true;
        h["backend"] = "native-cuda";
        h["loaded"] = m_engine->isLoaded();
        h["revision"] = QString::fromStdString(m_engine->currentRevision());
        sendJson(sock, 200, QJsonDocument(h).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/state" || path == "/v1/braid/state") {
        QJsonObject st = m_engine->stateJson();
        st["affect"] = m_engine->affectBankJson();
        st["egv"] = m_engine->egvInfoJson();
        sendJson(sock, 200, QJsonDocument(st).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/models") {
        QJsonObject o;
        o["object"] = "list";
        o["data"] = m_engine->listAvailableModels();
        sendJson(sock, 200, QJsonDocument(o).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/weave" && method == "POST") {
        QJsonObject out = m_engine->runWeave(body);
        sendJson(sock, 200, QJsonDocument(out).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/chat/completions" && method == "POST") {
        QString prompt;
        for (const QJsonValue &mv : body.value("messages").toArray()) {
            QJsonObject m = mv.toObject();
            prompt += m.value("content").toString() + "\n";
        }
        QJsonObject wReq = body;
        wReq["prompt"] = prompt.trimmed();
        if (!wReq.contains("max_tokens")) wReq["max_tokens"] = 128;
        QJsonObject wOut = m_engine->runWeave(wReq);

        QJsonObject choice;
        choice["index"] = 0;
        QJsonObject msg;
        msg["role"] = "assistant";
        msg["content"] = wOut.value("text").toString();
        choice["message"] = msg;
        choice["finish_reason"] = "stop";
        QJsonArray choices;
        choices.append(choice);

        QJsonObject resp;
        resp["id"] = "braid-cuda";
        resp["object"] = "chat.completion";
        resp["created"] = qint64(std::chrono::system_clock::to_time_t(std::chrono::system_clock::now()));
        resp["model"] = QString::fromStdString(m_engine->currentRevision());
        resp["choices"] = choices;
        resp["braid"] = wOut;
        sendJson(sock, 200, QJsonDocument(resp).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/selves" && method == "POST") {
        QJsonObject out = m_engine->runSelves(body);
        sendJson(sock, 200, QJsonDocument(out).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/lesion" && method == "POST") {
        QJsonObject out = m_engine->runLesion(body);
        sendJson(sock, 200, QJsonDocument(out).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/lens/trace" && method == "POST") {
        QJsonObject out = m_engine->runLensTrace(body);
        sendJson(sock, 200, QJsonDocument(out).toJson(QJsonDocument::Compact));
        return;
    }

    if ((path == "/v1/strands" || path == "/v1/levers") && method == "POST") {
        m_engine->setControl(body);
        sendJson(sock, 200, QJsonDocument(m_engine->stateJson()).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/affect" && method == "POST") {
        m_engine->setAffectMatrix(body);
        QJsonObject st = m_engine->stateJson();
        st["affect"] = m_engine->affectBankJson();
        sendJson(sock, 200, QJsonDocument(st).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/affect/build" && method == "POST") {
        m_engine->ensureAffectBank();
        QJsonObject st = m_engine->stateJson();
        st["affect"] = m_engine->affectBankJson();
        sendJson(sock, 200, QJsonDocument(st).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/egv/build" && method == "POST") {
        m_engine->ensureEgvBank();
        QJsonObject st = m_engine->stateJson();
        st["egv"] = m_engine->egvInfoJson();
        sendJson(sock, 200, QJsonDocument(st).toJson(QJsonDocument::Compact));
        return;
    }

    if (path == "/v1/model/switch" && method == "POST") {
        std::string rev = body.value("revision").toString("main").toStdString();
        std::string err;
        if (!m_engine->loadModel(rev, &err)) {
            QJsonObject eo; eo["error"] = QString::fromStdString(err);
            sendJson(sock, 400, QJsonDocument(eo).toJson(QJsonDocument::Compact));
            return;
        }
        sendJson(sock, 200, QJsonDocument(m_engine->stateJson()).toJson(QJsonDocument::Compact));
        return;
    }

    sendJson(sock, 404, "{\"error\":\"not found\"}");
}

} // namespace braid
