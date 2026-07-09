// ==============================================================================
// Utils.hpp
// Shared helpers: minimal YAML-ish config reader, drawing, CSV logging.
// Kept dependency-free (no external YAML lib) so the project builds with
// just OpenCV + a C++11 compiler.
// ==============================================================================
#ifndef ADAS_UTILS_HPP
#define ADAS_UTILS_HPP

#include "Detector.hpp"
#include "RiskAssessment.hpp"
#include <opencv2/opencv.hpp>
#include <string>
#include <unordered_map>
#include <fstream>

namespace adas {
namespace utils {

// A tiny "flat key: value" YAML subset reader. It intentionally does NOT
// support full YAML (no nested lists of maps) — it's enough to pull scalar
// parameters out of config/adas_config.yaml without dragging in yaml-cpp.
// For nested keys (e.g. `detection.confidence_threshold`) it flattens with
// '.' just like the dotted lookups used below.
class SimpleConfig {
public:
    static SimpleConfig load(const std::string& path);

    std::string getString(const std::string& dottedKey, const std::string& def = "") const;
    float getFloat(const std::string& dottedKey, float def = 0.0f) const;
    int getInt(const std::string& dottedKey, int def = 0) const;
    bool getBool(const std::string& dottedKey, bool def = false) const;

private:
    std::unordered_map<std::string, std::string> values_;
};

// Draws a labeled bounding box color-coded by risk level:
//   CRITICAL -> red, MODERATE -> orange, LOW -> green
void drawRiskAssessedObject(cv::Mat& frame, const RiskAssessedObject& obj);

// Appends one row per detection to a CSV log for offline analysis /
// threshold tuning (frame_id, class, confidence, zone, proximity, risk).
class CsvLogger {
public:
    explicit CsvLogger(const std::string& path);
    ~CsvLogger();
    void logFrame(int frameId, const std::vector<RiskAssessedObject>& objects);

private:
    std::ofstream file_;
};

}  // namespace utils
}  // namespace adas

#endif  // ADAS_UTILS_HPP
