#include "safetensors.h"

#include <QByteArray>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace braid {

SafeTensorsFile::~SafeTensorsFile() { close(); }

void SafeTensorsFile::close() {
    if (m_map && m_map != MAP_FAILED) {
        munmap(m_map, m_fileSize);
        m_map = nullptr;
    }
    if (m_fd >= 0) {
        ::close(m_fd);
        m_fd = -1;
    }
    m_fileSize = 0;
    m_dataBase = 0;
    m_tensors.clear();
}

bool SafeTensorsFile::open(const std::string &path, std::string *err) {
    close();
    m_fd = ::open(path.c_str(), O_RDONLY);
    if (m_fd < 0) {
        if (err) *err = "Failed to open safetensors: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(m_fd, &st) != 0 || st.st_size < 16) {
        if (err) *err = "Invalid safetensors file size: " + path;
        close();
        return false;
    }
    m_fileSize = size_t(st.st_size);
    m_map = mmap(nullptr, m_fileSize, PROT_READ, MAP_PRIVATE, m_fd, 0);
    if (m_map == MAP_FAILED) {
        m_map = nullptr;
        if (err) *err = "mmap failed on: " + path;
        close();
        return false;
    }

    uint64_t hdrLen = 0;
    std::memcpy(&hdrLen, m_map, sizeof(uint64_t));
    if (8 + hdrLen > m_fileSize) {
        if (err) *err = "Corrupt safetensors header length";
        close();
        return false;
    }
    m_dataBase = 8 + size_t(hdrLen);

    const char *hdrPtr = static_cast<const char *>(m_map) + 8;
    QJsonParseError jerr{};
    const QJsonDocument doc = QJsonDocument::fromJson(QByteArray::fromRawData(hdrPtr, int(hdrLen)), &jerr);
    if (jerr.error != QJsonParseError::NoError || !doc.isObject()) {
        if (err) *err = "Invalid safetensors JSON header: " + jerr.errorString().toStdString();
        close();
        return false;
    }

    const QJsonObject root = doc.object();
    for (auto it = root.begin(); it != root.end(); ++it) {
        if (it.key() == "__metadata__")
            continue;
        if (!it.value().isObject())
            continue;
        const QJsonObject obj = it.value().toObject();
        TensorMeta tm;
        tm.name = it.key().toStdString();
        tm.dtype = obj.value("dtype").toString().toStdString();
        for (const QJsonValue &sv : obj.value("shape").toArray())
            tm.shape.push_back(int64_t(sv.toDouble()));
        const QJsonArray offs = obj.value("data_offsets").toArray();
        if (offs.size() != 2)
            continue;
        const uint64_t s0 = uint64_t(offs[0].toDouble());
        const uint64_t s1 = uint64_t(offs[1].toDouble());
        if (m_dataBase + s1 > m_fileSize || s1 < s0)
            continue;
        tm.offset = size_t(s0);
        tm.nbytes = size_t(s1 - s0);
        m_tensors[tm.name] = std::move(tm);
    }
    return true;
}

bool SafeTensorsFile::has(const std::string &name) const {
    return m_tensors.find(name) != m_tensors.end();
}

const TensorMeta *SafeTensorsFile::meta(const std::string &name) const {
    auto it = m_tensors.find(name);
    return it == m_tensors.end() ? nullptr : &it->second;
}

const void *SafeTensorsFile::dataPtr(const std::string &name) const {
    auto it = m_tensors.find(name);
    if (it == m_tensors.end() || !m_map)
        return nullptr;
    return static_cast<const uint8_t *>(m_map) + m_dataBase + it->second.offset;
}

std::vector<std::string> SafeTensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(m_tensors.size());
    for (const auto &kv : m_tensors)
        out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

bool writeSafeTensors(const std::string &path, const std::vector<WriteTensor> &tensors, std::string *err) {
    QJsonObject hdr;
    size_t cursor = 0;
    for (const auto &t : tensors) {
        QJsonObject entry;
        entry["dtype"] = QString::fromStdString(t.dtype);
        QJsonArray shp;
        for (int64_t d : t.shape) shp.append(double(d));
        entry["shape"] = shp;
        QJsonArray offs;
        offs.append(double(cursor));
        offs.append(double(cursor + t.nbytes));
        entry["data_offsets"] = offs;
        hdr[QString::fromStdString(t.name)] = entry;
        cursor += t.nbytes;
    }

    QByteArray hdrBytes = QJsonDocument(hdr).toJson(QJsonDocument::Compact);
    while (hdrBytes.size() % 8 != 0)
        hdrBytes.append(' ');

    const std::string tmpPath = path + ".tmp";
    FILE *fp = std::fopen(tmpPath.c_str(), "wb");
    if (!fp) {
        if (err) *err = "Failed to open output safetensors for writing: " + tmpPath;
        return false;
    }
    const uint64_t hdrLen = uint64_t(hdrBytes.size());
    bool ok = (std::fwrite(&hdrLen, sizeof(uint64_t), 1, fp) == 1) &&
              (std::fwrite(hdrBytes.constData(), 1, size_t(hdrLen), fp) == size_t(hdrLen));
    for (const auto &t : tensors) {
        if (!ok) break;
        if (t.nbytes > 0)
            ok = (std::fwrite(t.data, 1, t.nbytes, fp) == t.nbytes);
    }
    std::fclose(fp);
    if (!ok) {
        std::remove(tmpPath.c_str());
        if (err) *err = "Write error while saving safetensors: " + path;
        return false;
    }
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
        std::remove(tmpPath.c_str());
        if (err) *err = "Rename failed for safetensors: " + path;
        return false;
    }
    return true;
}

} // namespace braid
