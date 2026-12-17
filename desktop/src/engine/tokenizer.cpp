#include "tokenizer.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QString>

#include <algorithm>
#include <atomic>
#include <climits>

namespace braid {

namespace {
std::atomic<uint64_t> g_tokLoadGen{1};

std::string utf8EncodeCodepoint(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        s.push_back(char(0xE0 | (cp >> 12)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(char(0xF0 | (cp >> 18)));
        s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}
} // namespace

bool BpeTokenizer::load(const std::string &tokenizerJsonPath, std::string *err) {
    m_tokenToId.clear();
    m_idToToken.clear();
    m_mergeRanks.clear();
    m_specialTokens.clear();
    m_unicodeToByte.clear();

    // Standard GPT-2 / ByteLevel byte <-> unicode bijection
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;
    uint32_t nextCp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? uint32_t(b) : nextCp++;
        std::string u = utf8EncodeCodepoint(cp);
        m_byteToUnicode[b] = u;
        m_unicodeToByte[u] = uint8_t(b);
    }

    QFile file(QString::fromStdString(tokenizerJsonPath));
    if (!file.open(QIODevice::ReadOnly)) {
        if (err) *err = "Failed to open tokenizer.json: " + tokenizerJsonPath;
        return false;
    }
    QJsonParseError jerr{};
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &jerr);
    if (jerr.error != QJsonParseError::NoError || !doc.isObject()) {
        if (err) *err = "Invalid tokenizer.json: " + jerr.errorString().toStdString();
        return false;
    }
    const QJsonObject root = doc.object();
    const QJsonObject model = root.value("model").toObject();
    const QJsonObject vocab = model.value("vocab").toObject();

    int maxId = -1;
    for (auto it = vocab.begin(); it != vocab.end(); ++it)
        maxId = std::max(maxId, it.value().toInt());
    for (const QJsonValue &av : root.value("added_tokens").toArray()) {
        const QJsonObject ao = av.toObject();
        maxId = std::max(maxId, ao.value("id").toInt());
    }
    m_idToToken.resize(size_t(maxId + 1));

    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const std::string tok = it.key().toStdString();
        const int32_t id = int32_t(it.value().toInt());
        m_tokenToId[tok] = id;
        if (id >= 0 && size_t(id) < m_idToToken.size())
            m_idToToken[size_t(id)] = tok;
    }
    for (const QJsonValue &av : root.value("added_tokens").toArray()) {
        const QJsonObject ao = av.toObject();
        const std::string content = ao.value("content").toString().toStdString();
        const int32_t id = int32_t(ao.value("id").toInt());
        if (id >= 0 && size_t(id) < m_idToToken.size())
            m_idToToken[size_t(id)] = content;
        m_tokenToId[content] = id;
        if (ao.value("special").toBool())
            m_specialTokens[content] = id;
        if (content == "<|endoftext|>")
            m_eosId = id;
        if (content == "<|im_start|>")
            m_bosId = id;
    }

    const QJsonArray merges = model.value("merges").toArray();
    m_mergeRanks.reserve(size_t(merges.size()) * 2);
    for (int i = 0; i < merges.size(); ++i) {
        if (merges[i].isString()) {
            m_mergeRanks[merges[i].toString().toStdString()] = i;
        } else if (merges[i].isArray()) {
            const QJsonArray pair = merges[i].toArray();
            if (pair.size() == 2) {
                m_mergeRanks[pair[0].toString().toStdString() + " " + pair[1].toString().toStdString()] = i;
            }
        }
    }
    m_loadGen = g_tokLoadGen.fetch_add(1, std::memory_order_relaxed);
    return !m_idToToken.empty();
}

std::vector<int32_t> BpeTokenizer::bpeWord(const std::string &word) const {
    if (word.empty())
        return {};

    // Thread-local memoization cache (100% bit-exact pure function cache -> ~12-15x faster multi-thread BPE!)
    thread_local uint64_t tlGen = 0;
    thread_local std::unordered_map<std::string, std::vector<int32_t>> tlCache;
    if (tlGen != m_loadGen) {
        tlCache.clear();
        tlCache.reserve(65536);
        tlGen = m_loadGen;
    }
    auto cit = tlCache.find(word);
    if (cit != tlCache.end())
        return cit->second;

    // Split into UTF-8 characters (each representing 1 byte-level symbol)
    std::vector<std::string> syms;
    for (size_t i = 0; i < word.size();) {
        unsigned char c = static_cast<unsigned char>(word[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > word.size()) len = word.size() - i;
        syms.push_back(word.substr(i, len));
        i += len;
    }

    while (syms.size() > 1) {
        int bestRank = INT_MAX;
        size_t bestIdx = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = m_mergeRanks.find(syms[i] + " " + syms[i + 1]);
            if (it != m_mergeRanks.end() && it->second < bestRank) {
                bestRank = it->second;
                bestIdx = i;
            }
        }
        if (bestRank == INT_MAX)
            break;
        const std::string a = syms[bestIdx];
        const std::string b = syms[bestIdx + 1];
        const std::string merged = a + b;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(syms[i]);
                ++i;
            }
        }
        syms = std::move(next);
    }

    std::vector<int32_t> out;
    out.reserve(syms.size());
    for (const std::string &s : syms) {
        auto it = m_tokenToId.find(s);
        if (it != m_tokenToId.end())
            out.push_back(it->second);
    }
    if (tlCache.size() < 65536) {
        tlCache.emplace(word, out);
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string &text) const {
    if (text.empty() || m_idToToken.empty())
        return {};

    // SmolLM2 pre-tokenizer: Digits(individual_digits=true) then ByteLevel(GPT-2 regex)
    thread_local const QRegularExpression reGpt2(
        QStringLiteral(R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"),
        QRegularExpression::UseUnicodePropertiesOption);
    thread_local const QRegularExpression reDigit(QStringLiteral(R"(\p{Nd})"), QRegularExpression::UseUnicodePropertiesOption);

    const QString qtext = QString::fromStdString(text);
    // First split around individual digits (Digits(individual_digits=true))
    std::vector<QString> segments;
    int last = 0;
    auto dit = reDigit.globalMatch(qtext);
    while (dit.hasNext()) {
        const auto m = dit.next();
        if (m.capturedStart() > last)
            segments.push_back(qtext.mid(last, m.capturedStart() - last));
        segments.push_back(m.captured(0));
        last = m.capturedEnd();
    }
    if (last < qtext.size())
        segments.push_back(qtext.mid(last));

    std::vector<int32_t> out;
    for (const QString &seg : segments) {
        auto it = reGpt2.globalMatch(seg);
        while (it.hasNext()) {
            const QByteArray bytes = it.next().captured(0).toUtf8();
            std::string encoded;
            encoded.reserve(size_t(bytes.size()) * 2);
            for (unsigned char b : bytes)
                encoded += m_byteToUnicode[b];
            auto ids = bpeWord(encoded);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
    return out;
}

std::string BpeTokenizer::decodeOne(int32_t id) const {
    if (id < 0 || size_t(id) >= m_idToToken.size())
        return "";
    const std::string &tok = m_idToToken[size_t(id)];
    if (m_specialTokens.find(tok) != m_specialTokens.end())
        return tok;
    std::string bytes;
    bytes.reserve(tok.size());
    for (size_t i = 0; i < tok.size();) {
        unsigned char c = static_cast<unsigned char>(tok[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > tok.size()) len = tok.size() - i;
        std::string ch = tok.substr(i, len);
        auto it = m_unicodeToByte.find(ch);
        if (it != m_unicodeToByte.end())
            bytes.push_back(char(it->second));
        else
            bytes += ch;
        i += len;
    }
    return bytes;
}

std::string BpeTokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string out;
    for (int32_t id : ids)
        out += decodeOne(id);
    return out;
}

} // namespace braid
