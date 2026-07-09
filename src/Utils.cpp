// ==============================================================================
// Utils.cpp
// ==============================================================================
#include "Utils.hpp"
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace adas {
namespace utils {

namespace {
// Strips leading/trailing whitespace.
std::string trim(const std::string& s) {
    const auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}
}  // namespace

SimpleConfig SimpleConfig::load(const std::string& path) {
    SimpleConfig cfg;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("SimpleConfig: cannot open " + path);
    }

    // Tracks the current indent-based key path, e.g. "detection" so that
    // "  confidence_threshold: 0.45" becomes "detection.confidence_threshold".
    std::vector<std::pair<int, std::string>> pathStack;  // (indent, key)
    std::string line;

    while (std::getline(ifs, line)) {
        // Strip comments (naive: '#' not inside quotes, sufficient for this config).
        auto hashPos = line.find('#');
        if (hashPos != std::string::npos) line = line.substr(0, hashPos);
        if (trim(line).empty()) continue;

        int indent = 0;
        while (indent < static_cast<int>(line.size()) && line[indent] == ' ') ++indent;

        auto colonPos = line.find(':');
        if (colonPos == std::string::npos) continue;

        std::string key = trim(line.substr(indent, colonPos - indent));
        std::string value = trim(line.substr(colonPos + 1));

        // Pop stack entries with indent >= current (we've dedented or are a sibling).
        while (!pathStack.empty() && pathStack.back().first >= indent) {
            pathStack.pop_back();
        }

        std::string fullKey;
        for (const auto& p : pathStack) fullKey += p.second + ".";
        fullKey += key;

        // Strip inline list brackets for simple scalar sub-values like
        // `vehicles: ["car", "truck"]` — stored as raw string; callers that
        // need the list can re-split on comma via getString().
        if (!value.empty() && (value.front() == '"' || value.front() == '\'')) {
            value = value.substr(1, value.size() - 2 >= 0 ? value.size() - 2 : 0);
        }

        if (value.empty()) {
            // This is a parent/map key; push onto stack, no leaf value stored.
            pathStack.emplace_back(indent, key);
        } else {
            cfg.values_[fullKey] = value;
        }
    }
    return cfg;
}

std::string SimpleConfig::getString(const std::string& dottedKey, const std::string& def) const {
    auto it = values_.find(dottedKey);
    return (it != values_.end()) ? it->second : def;
}

float SimpleConfig::getFloat(const std::string& dottedKey, float def) const {
    auto it = values_.find(dottedKey);
    if (it == values_.end()) return def;
    try {
        return std::stof(it->second);
    } catch (...) {
        return def;
    }
}

int SimpleConfig::getInt(const std::string& dottedKey, int def) const {
    auto it = values_.find(dottedKey);
    if (it == values_.end()) return def;
    try {
        return std::stoi(it->second);
    } catch (...) {
        return def;
    }
}

bool SimpleConfig::getBool(const std::string& dottedKey, bool def) const {
    auto it = values_.find(dottedKey);
    if (it == values_.end()) return def;
    std::string v = it->second;
    return (v == "true" || v == "True" || v == "1");
}

void drawRiskAssessedObject(cv::Mat& frame, const RiskAssessedObject& obj) {
    cv::Scalar color;
    switch (obj.level) {
        case RiskLevel::CRITICAL: color = cv::Scalar(0, 0, 255);   break;  // red (BGR)
        case RiskLevel::MODERATE: color = cv::Scalar(0, 165, 255); break;  // orange
        case RiskLevel::LOW:      color = cv::Scalar(0, 200, 0);   break;  // green
    }

    cv::rectangle(frame, obj.detection.box, color, 2);

    std::ostringstream label;
    label << obj.detection.className << " " << static_cast<int>(obj.detection.confidence * 100)
          << "% | " << toString(obj.proximity) << " | risk=" << std::fixed
          << std::setprecision(2) << obj.riskScore;

    int baseline = 0;
    cv::Size textSize = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &baseline);
    cv::Point textOrigin(obj.detection.box.x, std::max(0, obj.detection.box.y - 6));

    cv::rectangle(frame,
                  textOrigin + cv::Point(0, baseline + 4),
                  textOrigin + cv::Point(textSize.width, -textSize.height - 4),
                  color, cv::FILLED);
    cv::putText(frame, label.str(), textOrigin, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

CsvLogger::CsvLogger(const std::string& path) : file_(path) {
    if (file_.is_open()) {
        file_ << "frame_id,class,confidence,zone,proximity,risk_score,risk_level,"
                 "box_x,box_y,box_w,box_h\n";
    }
}

CsvLogger::~CsvLogger() {
    if (file_.is_open()) file_.close();
}

void CsvLogger::logFrame(int frameId, const std::vector<RiskAssessedObject>& objects) {
    if (!file_.is_open()) return;
    for (const auto& o : objects) {
        file_ << frameId << ','
              << o.detection.className << ','
              << o.detection.confidence << ','
              << toString(o.zone) << ','
              << toString(o.proximity) << ','
              << o.riskScore << ','
              << toString(o.level) << ','
              << o.detection.box.x << ',' << o.detection.box.y << ','
              << o.detection.box.width << ',' << o.detection.box.height << '\n';
    }
    file_.flush();
}

}  // namespace utils
}  // namespace adas
