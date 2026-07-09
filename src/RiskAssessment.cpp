// ==============================================================================
// RiskAssessment.cpp
// ==============================================================================
#include "RiskAssessment.hpp"
#include <algorithm>

namespace adas {

RiskAssessor::RiskAssessor(const RiskConfig& config) : config_(config) {}

Zone RiskAssessor::classifyZone(const cv::Rect& box, const cv::Size& frameSize) const {
    const float cx = box.x + box.width / 2.0f;
    const float frameCenter = frameSize.width / 2.0f;
    const float halfBand = (config_.egoLaneFraction * frameSize.width) / 2.0f;

    const float dist = std::abs(cx - frameCenter);
    if (dist <= halfBand) return Zone::EGO_LANE;
    if (dist <= halfBand * 2.2f) return Zone::ADJACENT;
    return Zone::PERIPHERAL;
}

Proximity RiskAssessor::classifyProximity(const cv::Rect& box, const cv::Size& frameSize) const {
    const float heightFraction = static_cast<float>(box.height) / frameSize.height;
    if (heightFraction >= config_.nearBoxHeightFraction) return Proximity::NEAR;
    if (heightFraction >= config_.midBoxHeightFraction) return Proximity::MID;
    return Proximity::FAR;
}

float RiskAssessor::classWeightFor(const std::string& className) const {
    auto it = config_.classWeight.find(className);
    return (it != config_.classWeight.end()) ? it->second : 0.4f;  // conservative default
}

std::vector<RiskAssessedObject> RiskAssessor::assess(
    const std::vector<Detection>& detections, const cv::Size& frameSize) const {
    std::vector<RiskAssessedObject> results;
    results.reserve(detections.size());

    for (const Detection& det : detections) {
        RiskAssessedObject obj;
        obj.detection = det;
        obj.zone = classifyZone(det.box, frameSize);
        obj.proximity = classifyProximity(det.box, frameSize);

        const float cw = classWeightFor(det.className);

        const std::string zoneKey =
            (obj.zone == Zone::EGO_LANE) ? "ego_lane" :
            (obj.zone == Zone::ADJACENT) ? "adjacent" : "peripheral";
        const std::string proxKey =
            (obj.proximity == Proximity::NEAR) ? "near" :
            (obj.proximity == Proximity::MID) ? "mid" : "far";

        auto zw = config_.zoneWeight.find(zoneKey);
        auto dw = config_.distanceWeight.find(proxKey);
        const float zoneWeight = (zw != config_.zoneWeight.end()) ? zw->second : 0.5f;
        const float distWeight = (dw != config_.distanceWeight.end()) ? dw->second : 0.5f;

        // Weighted combination: class relevance * zone relevance * proximity,
        // additionally scaled by detector confidence so a low-confidence
        // detection cannot alone trigger a CRITICAL alert.
        float score = cw * zoneWeight * distWeight * det.confidence;
        score = std::min(1.0f, std::max(0.0f, score));
        obj.riskScore = score;

        if (score >= config_.criticalScoreThreshold) {
            obj.level = RiskLevel::CRITICAL;
        } else if (score >= config_.criticalScoreThreshold * 0.5f) {
            obj.level = RiskLevel::MODERATE;
        } else {
            obj.level = RiskLevel::LOW;
        }

        results.push_back(obj);
    }

    std::sort(results.begin(), results.end(),
              [](const RiskAssessedObject& a, const RiskAssessedObject& b) {
                  return a.riskScore > b.riskScore;
              });

    return results;
}

std::vector<RiskAssessedObject> RiskAssessor::selectCritical(
    const std::vector<RiskAssessedObject>& scored) const {
    std::vector<RiskAssessedObject> critical;
    for (const auto& o : scored) {
        if (o.level == RiskLevel::CRITICAL) critical.push_back(o);
    }
    return critical;
}

std::string toString(Zone z) {
    switch (z) {
        case Zone::EGO_LANE: return "EGO_LANE";
        case Zone::ADJACENT: return "ADJACENT";
        case Zone::PERIPHERAL: return "PERIPHERAL";
    }
    return "UNKNOWN";
}

std::string toString(Proximity p) {
    switch (p) {
        case Proximity::NEAR: return "NEAR";
        case Proximity::MID: return "MID";
        case Proximity::FAR: return "FAR";
    }
    return "UNKNOWN";
}

std::string toString(RiskLevel r) {
    switch (r) {
        case RiskLevel::LOW: return "LOW";
        case RiskLevel::MODERATE: return "MODERATE";
        case RiskLevel::CRITICAL: return "CRITICAL";
    }
    return "UNKNOWN";
}

}  // namespace adas
