#include "pdf_reader.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>

#include <poppler/cpp/poppler-document.h>
#include <poppler/cpp/poppler-page.h>

#include <algorithm>
#include <filesystem>
#include <memory>

namespace fs = std::filesystem;

namespace braid {

namespace {

bool isHiddenRel(const fs::path &fp, const fs::path &root) {
    std::error_code ec;
    fs::path rel = fs::relative(fp, root, ec);
    if (ec) rel = fp.filename();
    for (const auto &part : rel) {
        const std::string s = part.string();
        if (!s.empty() && (s[0] == '.' || s == "__MACOSX"))
            return true;
    }
    return false;
}

std::string readSingleNative(const fs::path &fp, const fs::path &cacheDir) {
    std::string ext = fp.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });

    if (ext == ".pdf") {
        std::error_code ec;
        const auto fsize = fs::file_size(fp, ec);
        const auto fmtime = fs::last_write_time(fp, ec).time_since_epoch().count();
        const QString sig = QString("%1|%2|%3").arg(QString::fromStdString(fs::weakly_canonical(fp, ec).string()))
                                               .arg(qulonglong(fsize)).arg(qlonglong(fmtime));
        const QByteArray hash = QCryptographicHash::hash(sig.toUtf8(), QCryptographicHash::Sha1).toHex().left(16);
        const fs::path cpath = cacheDir / (hash.toStdString() + ".txt");

        if (!cacheDir.empty() && fs::exists(cpath)) {
            QFile cf(QString::fromStdString(cpath.string()));
            if (cf.open(QIODevice::ReadOnly))
                return cf.readAll().toStdString();
        }

        std::unique_ptr<poppler::document> doc(poppler::document::load_from_file(fp.string()));
        if (!doc || doc->is_locked())
            return "";
        std::string out;
        const int nPages = doc->pages();
        for (int i = 0; i < nPages; ++i) {
            std::unique_ptr<poppler::page> page(doc->create_page(i));
            if (!page) continue;
            const auto u8 = page->text().to_utf8();
            if (!u8.empty()) {
                out.append(u8.data(), u8.size());
                out.append("\n\n");
            }
        }
        if (!cacheDir.empty() && !out.empty()) {
            fs::create_directories(cacheDir, ec);
            const fs::path tmp = cpath.string() + ".tmp";
            QFile tf(QString::fromStdString(tmp.string()));
            if (tf.open(QIODevice::WriteOnly)) {
                tf.write(out.data(), qint64(out.size()));
                tf.close();
                fs::rename(tmp, cpath, ec);
            }
        }
        return out;
    }

    QFile f(QString::fromStdString(fp.string()));
    if (!f.open(QIODevice::ReadOnly))
        return "";
    const QByteArray raw = f.readAll();

    if (ext == ".jsonl") {
        std::string out;
        for (const QByteArray &line : raw.split('\n')) {
            const QByteArray trimmed = line.trimmed();
            if (trimmed.isEmpty()) continue;
            const QJsonObject obj = QJsonDocument::fromJson(trimmed).object();
            QString txt = obj.value("text").toString();
            if (txt.isEmpty()) txt = obj.value("content").toString();
            if (txt.isEmpty()) txt = obj.value("body").toString();
            if (!txt.isEmpty()) {
                out += txt.toStdString();
                out += "\n\n";
            }
        }
        return out;
    }
    return raw.toStdString();
}

} // namespace

std::vector<std::string> loadCorpusNative(
    const std::vector<std::string> &paths,
    const std::string &inlineText,
    const std::string &cacheDir,
    const std::function<void(int, int, const std::string &)> &progressCb,
    const std::function<bool()> &cancelCheck,
    std::string *err) {

    const std::vector<std::string> validExts = {".pdf", ".md", ".txt", ".tex", ".rst", ".jsonl"};
    auto hasValidExt = [&](const fs::path &p) {
        std::string e = p.extension().string();
        std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return std::find(validExts.begin(), validExts.end(), e) != validExts.end();
    };

    std::vector<fs::path> files;
    for (std::string raw : paths) {
        while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front()))) raw.erase(raw.begin());
        while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.pop_back();
        if (raw.empty()) continue;
        if (raw[0] == '~') raw = QDir::homePath().toStdString() + raw.substr(1);
        fs::path p(raw);
        if (!fs::exists(p)) {
            if (err) *err = "Input path not found: " + raw;
            return {};
        }
        if (fs::is_directory(p)) {
            for (const auto &entry : fs::recursive_directory_iterator(p, fs::directory_options::skip_permission_denied)) {
                if (entry.is_regular_file() && hasValidExt(entry.path()) && !isHiddenRel(entry.path(), p))
                    files.push_back(entry.path());
            }
        } else if (!p.filename().string().empty() && p.filename().string()[0] != '.') {
            files.push_back(p);
        }
    }
    std::sort(files.begin(), files.end());

    std::vector<std::string> docs;
    const fs::path cdir(cacheDir);
    const int total = int(files.size());
    for (int i = 0; i < total; ++i) {
        if (cancelCheck && cancelCheck())
            break;
        if (progressCb)
            progressCb(i + 1, total, files[size_t(i)].filename().string());
        std::string txt = readSingleNative(files[size_t(i)], cdir);
        if (!txt.empty())
            docs.push_back(std::move(txt));
    }
    if (!inlineText.empty()) {
        std::string t = inlineText;
        while (!t.empty() && std::isspace(static_cast<unsigned char>(t.front()))) t.erase(t.begin());
        if (!t.empty())
            docs.push_back(std::move(t));
    }
    return docs;
}

} // namespace braid
