// ==============================================================================
// Detector.cpp
// ==============================================================================
#include "Detector.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>

namespace adas {

Detector::Detector(const DetectorConfig& config) : config_(config) {
    net_ = cv::dnn::readNetFromDarknet(config_.cfgPath, config_.weightsPath);
    if (net_.empty()) {
        throw std::runtime_error(
            "Detector: failed to load Darknet model from cfg='" + config_.cfgPath +
            "' weights='" + config_.weightsPath + "'");
    }

    if (config_.useCuda) {
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
    } else {
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }

    classNames_ = loadClassNames(config_.namesPath);
    outputLayerNames_ = getOutputLayerNames();
}

std::vector<std::string> Detector::loadClassNames(const std::string& path) const {
    std::vector<std::string> names;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Detector: cannot open class names file: " + path);
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) names.push_back(line);
    }
    return names;
}

std::vector<std::string> Detector::getOutputLayerNames() const {
    std::vector<std::string> names;
    std::vector<int> outLayers = net_.getUnconnectedOutLayers();
    std::vector<std::string> layersNames = net_.getLayerNames();
    names.resize(outLayers.size());
    for (size_t i = 0; i < outLayers.size(); ++i) {
        // getUnconnectedOutLayers() is 1-indexed
        names[i] = layersNames[outLayers[i] - 1];
    }
    return names;
}

void Detector::setClassFilter(const std::unordered_set<std::string>& allowedClasses) {
    classFilter_ = allowedClasses;
}

std::vector<Detection> Detector::detect(const cv::Mat& frame) {
    if (frame.empty()) return {};

    cv::Mat blob;
    cv::dnn::blobFromImage(frame, blob, config_.scale,
                            cv::Size(config_.inputWidth, config_.inputHeight),
                            cv::Scalar(0, 0, 0), config_.swapRB, /*crop=*/false);
    net_.setInput(blob);

    std::vector<cv::Mat> outputs;
    net_.forward(outputs, outputLayerNames_);

    // Decode YOLO output layers. Each row is
    // [cx, cy, w, h, objectness, class_score_0, class_score_1, ...]
    // with cx,cy,w,h normalized to [0,1] relative to the network input size.
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<int> classIds;

    const int frameW = frame.cols;
    const int frameH = frame.rows;

    for (const cv::Mat& output : outputs) {
        for (int r = 0; r < output.rows; ++r) {
            const float* rowPtr = output.ptr<float>(r);
            const float objectness = rowPtr[4];
            if (objectness < 1e-3f) continue;

            const float* classScores = rowPtr + 5;
            const int numClasses = output.cols - 5;
            int bestClassId = 0;
            float bestClassScore = 0.0f;
            for (int c = 0; c < numClasses; ++c) {
                if (classScores[c] > bestClassScore) {
                    bestClassScore = classScores[c];
                    bestClassId = c;
                }
            }

            const float confidence = objectness * bestClassScore;
            if (confidence < config_.confThreshold) continue;

            const float cx = rowPtr[0] * frameW;
            const float cy = rowPtr[1] * frameH;
            const float w  = rowPtr[2] * frameW;
            const float h  = rowPtr[3] * frameH;

            int left = static_cast<int>(cx - w / 2.0f);
            int top  = static_cast<int>(cy - h / 2.0f);

            boxes.emplace_back(left, top, static_cast<int>(w), static_cast<int>(h));
            confidences.push_back(confidence);
            classIds.push_back(bestClassId);
        }
    }

    std::vector<int> keptIndices;
    cv::dnn::NMSBoxes(boxes, confidences, config_.confThreshold, config_.nmsThreshold,
                       keptIndices);

    std::vector<Detection> results;
    results.reserve(keptIndices.size());
    for (int idx : keptIndices) {
        cv::Rect box = boxes[idx] & cv::Rect(0, 0, frameW, frameH);  // clamp to frame
        if (box.area() < config_.minBoxAreaPx) continue;

        const int classId = classIds[idx];
        const std::string className =
            (classId >= 0 && classId < static_cast<int>(classNames_.size()))
                ? classNames_[classId]
                : "unknown";

        if (!classFilter_.empty() && classFilter_.find(className) == classFilter_.end()) {
            continue;  // not an ADAS-relevant class
        }

        Detection d;
        d.box = box;
        d.classId = classId;
        d.className = className;
        d.confidence = confidences[idx];
        results.push_back(std::move(d));
    }

    std::sort(results.begin(), results.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });

    return results;
}

}  // namespace adas
