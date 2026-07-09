// ==============================================================================
// RiskAssessment.hpp
// Converts raw detections into a risk/criticality score for downstream
// ADAS decision logic (object selection, forward-collision warning input).
// C++11
// ==============================================================================
#ifndef ADAS_RISK_ASSESSMENT_HPP
#define ADAS_RISK_ASSESSMENT_HPP

#include "Detector.hpp"
#include <string>
#include <unordered_map>
#include <vector>

namespace adas {

enum class Zone { EGO_LANE, ADJACENT, PERIPHERAL };
enum class Proximity { NEAR, MID, FAR };
enum class RiskLevel { LOW, MODERATE, CRITICAL };

struct RiskAssessedObject {
    Detection detection;
    Zone zone;
    Proximity proximity;
    float riskScore;      // normalized 0..1
    RiskLevel level;
};

struct RiskConfig {
    float egoLaneFraction        = 0.34f;
    float nearBoxHeightFraction  = 0.45f;
    float midBoxHeightFraction   = 0.22f;
    float criticalScoreThreshold = 0.70f;

    std::unordered_map<std::string, float> classWeight;
    std::unordered_map<std::string, float> zoneWeight;   // keys: "ego_lane","adjacent","peripheral"
    std::unordered_map<std::string, float> distanceWeight; // keys: "near","mid","far"
};

// Stateless scorer: given a frame size and a set of detections, produces a
// risk-ranked object list. Kept separate from Detector so it can be unit
// tested independently of the neural network.
class RiskAssessor {
public:
    explicit RiskAssessor(const RiskConfig& config);

    std::vector<RiskAssessedObject> assess(const std::vector<Detection>& detections,
                                            const cv::Size& frameSize) const;

    // Convenience: returns only objects at CRITICAL level, sorted by
    // descending risk score — this is the "downstream object selection"
    // list a collision-warning / braking-assist module would consume.
    std::vector<RiskAssessedObject> selectCritical(
        const std::vector<RiskAssessedObject>& scored) const;

private:
    Zone classifyZone(const cv::Rect& box, const cv::Size& frameSize) const;
    Proximity classifyProximity(const cv::Rect& box, const cv::Size& frameSize) const;
    float classWeightFor(const std::string& className) const;

    RiskConfig config_;
};

std::string toString(Zone z);
std::string toString(Proximity p);
std::string toString(RiskLevel r);

}  // namespace adas

#endif  // ADAS_RISK_ASSESSMENT_HPP
