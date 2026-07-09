// ==============================================================================
// main.cpp
// ADAS Object Detection Pipeline (YOLOv3 + risk scoring), C++11 / OpenCV.
//
// Usage:
//   ./adas_detector --source <video_or_image_or_0_for_webcam>
//                    [--config config/adas_config.yaml]
//                    [--conf 0.45] [--nms 0.40]
//                    [--no-display] [--save-video results/out.mp4]
//
// Example:
//   ./adas_detector --source data/sample_video/drive_clip.mp4
// ==============================================================================
#include "Detector.hpp"
#include "RiskAssessment.hpp"
#include "Utils.hpp"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <unordered_set>
#include <cstring>

using namespace adas;

namespace {

struct CliArgs {
    std::string source = "0";
    std::string configPath = "config/adas_config.yaml";
    float confOverride = -1.0f;
    float nmsOverride = -1.0f;
    bool display = true;
    std::string saveVideoPath;
};

CliArgs parseArgs(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* argName) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + argName);
            }
            return argv[++i];
        };
        if (a == "--source") args.source = next("--source");
        else if (a == "--config") args.configPath = next("--config");
        else if (a == "--conf") args.confOverride = std::stof(next("--conf"));
        else if (a == "--nms") args.nmsOverride = std::stof(next("--nms"));
        else if (a == "--no-display") args.display = false;
        else if (a == "--save-video") args.saveVideoPath = next("--save-video");
        else if (a == "--help" || a == "-h") {
            std::cout <<
                "Usage: adas_detector --source <path|0> [--config path] "
                "[--conf f] [--nms f] [--no-display] [--save-video path]\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
        }
    }
    return args;
}

DetectorConfig buildDetectorConfig(const utils::SimpleConfig& cfg, const CliArgs& args) {
    DetectorConfig dc;
    dc.cfgPath      = cfg.getString("model.cfg_path", "models/yolov3.cfg");
    dc.weightsPath  = cfg.getString("model.weights_path", "models/yolov3.weights");
    dc.namesPath    = cfg.getString("model.names_path", "config/coco.names");
    dc.inputWidth   = cfg.getInt("model.input_width", 416);
    dc.inputHeight  = cfg.getInt("model.input_height", 416);
    dc.scale        = cfg.getFloat("model.scale", 1.0f / 255.0f);
    dc.swapRB       = cfg.getBool("model.swap_rb", true);
    dc.useCuda      = cfg.getBool("model.use_cuda", false);
    dc.confThreshold = args.confOverride > 0 ? args.confOverride
                                              : cfg.getFloat("detection.confidence_threshold", 0.45f);
    dc.nmsThreshold  = args.nmsOverride > 0 ? args.nmsOverride
                                             : cfg.getFloat("detection.nms_threshold", 0.40f);
    dc.minBoxAreaPx  = cfg.getInt("detection.min_box_area_px", 400);
    return dc;
}

RiskConfig buildRiskConfig(const utils::SimpleConfig& cfg) {
    RiskConfig rc;
    rc.egoLaneFraction        = cfg.getFloat("zones.ego_lane_fraction", 0.34f);
    rc.nearBoxHeightFraction  = cfg.getFloat("risk_assessment.near_box_height_fraction", 0.45f);
    rc.midBoxHeightFraction   = cfg.getFloat("risk_assessment.mid_box_height_fraction", 0.22f);
    rc.criticalScoreThreshold = cfg.getFloat("risk_assessment.critical_score_threshold", 0.70f);

    // Hard-coded to mirror config/adas_config.yaml's class_weight table; the
    // SimpleConfig reader flattens scalars, so per-class weights are re-listed
    // here rather than parsed generically (keeps the reader dependency-free).
    rc.classWeight = {
        {"person", 1.0f}, {"bicycle", 0.85f}, {"motorbike", 0.85f},
        {"car", 0.6f}, {"bus", 0.7f}, {"truck", 0.7f}, {"train", 0.7f},
        {"traffic light", 0.2f}, {"stop sign", 0.2f}
    };
    rc.zoneWeight = {{"ego_lane", 1.0f}, {"adjacent", 0.55f}, {"peripheral", 0.25f}};
    rc.distanceWeight = {{"near", 1.0f}, {"mid", 0.55f}, {"far", 0.25f}};
    return rc;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CliArgs args = parseArgs(argc, argv);
        utils::SimpleConfig cfg = utils::SimpleConfig::load(args.configPath);

        DetectorConfig detCfg = buildDetectorConfig(cfg, args);
        RiskConfig riskCfg = buildRiskConfig(cfg);

        std::cout << "[ADAS] Loading YOLOv3 model...\n";
        Detector detector(detCfg);

        const std::unordered_set<std::string> adasClasses = {
            "car", "truck", "bus", "motorbike", "bicycle", "train",
            "person", "traffic light", "stop sign"
        };
        detector.setClassFilter(adasClasses);

        RiskAssessor riskAssessor(riskCfg);

        cv::VideoCapture cap;
        if (args.source == "0") {
            cap.open(0);
        } else {
            cap.open(args.source);
        }
        if (!cap.isOpened()) {
            std::cerr << "[ADAS] ERROR: could not open source: " << args.source << "\n";
            return 1;
        }

        cv::VideoWriter writer;
        if (!args.saveVideoPath.empty()) {
            int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
            double fps = cap.get(cv::CAP_PROP_FPS);
            if (fps <= 1.0) fps = 25.0;
            cv::Size frameSize(static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH)),
                                static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT)));
            writer.open(args.saveVideoPath, fourcc, fps, frameSize);
        }

        utils::CsvLogger csvLogger(cfg.getString("logging.csv_log", "results/detections_log.csv"));

        cv::Mat frame;
        int frameId = 0;
        double totalMs = 0.0;

        while (cap.read(frame)) {
            if (frame.empty()) break;
            ++frameId;

            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<Detection> detections = detector.detect(frame);
            std::vector<RiskAssessedObject> scored = riskAssessor.assess(detections, frame.size());
            auto t1 = std::chrono::high_resolution_clock::now();

            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            totalMs += ms;

            for (const auto& obj : scored) {
                utils::drawRiskAssessedObject(frame, obj);
            }

            std::vector<RiskAssessedObject> critical = riskAssessor.selectCritical(scored);
            if (!critical.empty()) {
                cv::putText(frame,
                            "CRITICAL OBJECTS: " + std::to_string(critical.size()),
                            cv::Point(15, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                            cv::Scalar(0, 0, 255), 2);
            }

            std::ostringstream fpsLabel;
            fpsLabel << "inference: " << std::fixed << std::setprecision(1) << ms << " ms";
            cv::putText(frame, fpsLabel.str(), cv::Point(15, frame.rows - 15),
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1);

            csvLogger.logFrame(frameId, scored);

            if (writer.isOpened()) writer.write(frame);

            if (args.display) {
                cv::imshow("ADAS - YOLOv3 Object Detection", frame);
                int key = cv::waitKey(1);
                if (key == 27 || key == 'q') break;  // ESC or 'q' to quit
            }
        }

        if (frameId > 0) {
            std::cout << "[ADAS] Processed " << frameId << " frames, avg inference "
                      << (totalMs / frameId) << " ms/frame ("
                      << (1000.0 * frameId / totalMs) << " FPS)\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ADAS] Fatal error: " << e.what() << "\n";
        return 1;
    }
}
