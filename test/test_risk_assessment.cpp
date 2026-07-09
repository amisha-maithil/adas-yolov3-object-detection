// ==============================================================================
// test_risk_assessment.cpp
// Minimal hand-rolled test harness (no gtest dependency) validating the
// zone/proximity/risk-scoring logic against synthetic detections that mimic
// real test scenarios (near pedestrian in ego lane, far car in periphery...).
// ==============================================================================
#include "RiskAssessment.hpp"
#include <iostream>
#include <cassert>
#include <cmath>

using namespace adas;

namespace {
int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "  [FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "  [PASS] " << msg << "\n";
    }
}

RiskConfig defaultConfig() {
    RiskConfig rc;
    rc.egoLaneFraction = 0.34f;
    rc.nearBoxHeightFraction = 0.45f;
    rc.midBoxHeightFraction = 0.22f;
    rc.criticalScoreThreshold = 0.70f;
    rc.classWeight = {{"person", 1.0f}, {"car", 0.6f}, {"traffic light", 0.2f}};
    rc.zoneWeight = {{"ego_lane", 1.0f}, {"adjacent", 0.55f}, {"peripheral", 0.25f}};
    rc.distanceWeight = {{"near", 1.0f}, {"mid", 0.55f}, {"far", 0.25f}};
    return rc;
}

Detection makeDetection(const std::string& cls, cv::Rect box, float conf) {
    Detection d;
    d.className = cls;
    d.box = box;
    d.confidence = conf;
    d.classId = 0;
    return d;
}
}  // namespace

int main() {
    const cv::Size frame(1280, 720);
    RiskAssessor assessor(defaultConfig());

    // --- Scenario 1: pedestrian close, centered in ego lane -> expect CRITICAL ---
    {
        std::cout << "Scenario 1: near pedestrian, ego lane\n";
        // height 400/720 = 0.55 -> NEAR; centered -> EGO_LANE
        Detection d = makeDetection("person", cv::Rect(600, 200, 150, 400), 0.9f);
        auto scored = assessor.assess({d}, frame);
        expectTrue(scored.size() == 1, "one object scored");
        expectTrue(scored[0].zone == Zone::EGO_LANE, "classified as EGO_LANE");
        expectTrue(scored[0].proximity == Proximity::NEAR, "classified as NEAR");
        expectTrue(scored[0].level == RiskLevel::CRITICAL,
                   "near centered pedestrian is CRITICAL (score=" +
                   std::to_string(scored[0].riskScore) + ")");
    }

    // --- Scenario 2: car far away, peripheral -> expect LOW ---
    {
        std::cout << "Scenario 2: far car, peripheral\n";
        // height 60/720 = 0.083 -> FAR; far left edge -> PERIPHERAL
        Detection d = makeDetection("car", cv::Rect(10, 300, 90, 60), 0.7f);
        auto scored = assessor.assess({d}, frame);
        expectTrue(scored[0].proximity == Proximity::FAR, "classified as FAR");
        expectTrue(scored[0].zone == Zone::PERIPHERAL, "classified as PERIPHERAL");
        expectTrue(scored[0].level == RiskLevel::LOW,
                   "far peripheral car is LOW (score=" +
                   std::to_string(scored[0].riskScore) + ")");
    }

    // --- Scenario 3: traffic light, low class weight -> never CRITICAL even if near ---
    {
        std::cout << "Scenario 3: near traffic light (low class weight)\n";
        Detection d = makeDetection("traffic light", cv::Rect(600, 100, 100, 400), 0.95f);
        auto scored = assessor.assess({d}, frame);
        expectTrue(scored[0].level != RiskLevel::CRITICAL,
                   "traffic light suppressed to non-critical despite proximity");
    }

    // --- Scenario 4: selectCritical() filters and sorts correctly ---
    {
        std::cout << "Scenario 4: selectCritical ordering\n";
        Detection near1 = makeDetection("person", cv::Rect(600, 200, 150, 400), 0.95f);
        Detection near2 = makeDetection("person", cv::Rect(620, 210, 140, 380), 0.80f);
        Detection farCar = makeDetection("car", cv::Rect(10, 300, 90, 60), 0.7f);
        auto scored = assessor.assess({near1, near2, farCar}, frame);
        auto critical = assessor.selectCritical(scored);
        expectTrue(critical.size() == 2, "two critical pedestrians selected");
        expectTrue(critical[0].riskScore >= critical[1].riskScore,
                   "critical list sorted by descending risk score");
    }

    // --- Scenario 5: multiple detections preserve independent scoring ---
    {
        std::cout << "Scenario 5: mixed scene ordering\n";
        Detection ped = makeDetection("person", cv::Rect(600, 200, 150, 400), 0.9f);
        Detection car = makeDetection("car", cv::Rect(50, 300, 100, 80), 0.85f);
        auto scored = assessor.assess({car, ped}, frame);  // input order reversed
        expectTrue(scored[0].detection.className == "person",
                   "higher-risk pedestrian ranked before lower-risk car");
    }

    std::cout << "\n" << (g_failures == 0 ? "ALL TESTS PASSED" :
                           std::to_string(g_failures) + " TEST(S) FAILED") << "\n";
    return g_failures == 0 ? 0 : 1;
}
