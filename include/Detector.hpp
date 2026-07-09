// ==============================================================================
// Detector.hpp
// YOLOv3 object detector wrapper built on OpenCV's DNN module.
// C++11
// ==============================================================================
#ifndef ADAS_DETECTOR_HPP
#define ADAS_DETECTOR_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <string>
#include <vector>
#include <memory>
#include <unordered_set>

namespace adas {

// A single detection after confidence filtering + NMS, in original-frame
// pixel coordinates.
struct Detection {
    cv::Rect box;
    int classId;
    std::string className;
    float confidence;
};

struct DetectorConfig {
    std::string cfgPath;
    std::string weightsPath;
    std::string namesPath;
    int inputWidth   = 416;
    int inputHeight  = 416;
    double scale     = 1.0 / 255.0;
    bool swapRB      = true;
    bool useCuda     = false;
    float confThreshold = 0.45f;
    float nmsThreshold   = 0.40f;
    int minBoxAreaPx      = 400;
};

// Loads a Darknet YOLOv3 model and runs inference frame-by-frame.
// Thread-safety: a single Detector instance is NOT safe to call from
// multiple threads concurrently (cv::dnn::Net::forward is not reentrant);
// construct one Detector per worker thread if you parallelize.
class Detector {
public:
    explicit Detector(const DetectorConfig& config);

    // Runs one forward pass and returns filtered, NMS-suppressed detections.
    std::vector<Detection> detect(const cv::Mat& frame);

    // Restrict output to a whitelist of class names (e.g. ADAS-relevant
    // classes only). Pass an empty set to disable filtering.
    void setClassFilter(const std::unordered_set<std::string>& allowedClasses);

    const std::vector<std::string>& classNames() const { return classNames_; }

    // Runtime threshold tuning (used by the tuning workflow / live sliders).
    void setConfidenceThreshold(float t) { config_.confThreshold = t; }
    void setNmsThreshold(float t)        { config_.nmsThreshold = t; }

private:
    std::vector<std::string> loadClassNames(const std::string& path) const;
    std::vector<std::string> getOutputLayerNames() const;

    DetectorConfig config_;
    cv::dnn::Net net_;
    std::vector<std::string> classNames_;
    std::unordered_set<std::string> classFilter_;
    std::vector<std::string> outputLayerNames_;
};

}  // namespace adas

#endif  // ADAS_DETECTOR_HPP
