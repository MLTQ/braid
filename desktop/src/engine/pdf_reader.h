#pragma once

#include <functional>
#include <string>
#include <vector>

namespace braid {

// Native C++ PDF/MD/TXT/JSONL corpus loader using libpoppler-cpp with disk caching.
// Ignores dotfiles/dotdirs (._*, .git, __MACOSX) and skips unreadable PDFs cleanly.
std::vector<std::string> loadCorpusNative(
    const std::vector<std::string> &paths,
    const std::string &inlineText,
    const std::string &cacheDir,
    const std::function<void(int idx, int total, const std::string &name)> &progressCb = nullptr,
    const std::function<bool()> &cancelCheck = nullptr,
    std::string *err = nullptr);

} // namespace braid
