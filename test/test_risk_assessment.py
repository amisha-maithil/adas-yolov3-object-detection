"""
test_risk_assessment.py
Unit tests for python/risk_assessment.py — mirrors test/test_risk_assessment.cpp
so both language implementations are validated against the same scenarios.

Run with:
    python3 -m pytest test/test_risk_assessment.py -v
or directly:
    python3 test/test_risk_assessment.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from detector import Detection  # noqa: E402
from risk_assessment import RiskAssessor, RiskConfig, RiskLevel, Zone, Proximity  # noqa: E402


def default_config() -> RiskConfig:
    return RiskConfig(
        ego_lane_fraction=0.34,
        near_box_height_fraction=0.45,
        mid_box_height_fraction=0.22,
        critical_score_threshold=0.70,
        class_weight={"person": 1.0, "car": 0.6, "traffic light": 0.2},
        zone_weight={"ego_lane": 1.0, "adjacent": 0.55, "peripheral": 0.25},
        distance_weight={"near": 1.0, "mid": 0.55, "far": 0.25},
    )


FRAME = (1280, 720)


def make_detection(class_name, box, conf):
    return Detection(box=box, class_id=0, class_name=class_name, confidence=conf)


def test_near_centered_pedestrian_is_critical():
    assessor = RiskAssessor(default_config())
    d = make_detection("person", (600, 200, 150, 400), 0.9)  # height frac = 0.556
    scored = assessor.assess([d], FRAME)
    assert len(scored) == 1
    assert scored[0].zone == Zone.EGO_LANE
    assert scored[0].proximity == Proximity.NEAR
    assert scored[0].level == RiskLevel.CRITICAL


def test_far_peripheral_car_is_low():
    assessor = RiskAssessor(default_config())
    d = make_detection("car", (10, 300, 90, 60), 0.7)  # height frac = 0.083
    scored = assessor.assess([d], FRAME)
    assert scored[0].proximity == Proximity.FAR
    assert scored[0].zone == Zone.PERIPHERAL
    assert scored[0].level == RiskLevel.LOW


def test_traffic_light_never_critical_even_if_near():
    assessor = RiskAssessor(default_config())
    d = make_detection("traffic light", (600, 100, 100, 400), 0.95)
    scored = assessor.assess([d], FRAME)
    assert scored[0].level != RiskLevel.CRITICAL


def test_select_critical_filters_and_sorts():
    assessor = RiskAssessor(default_config())
    near1 = make_detection("person", (600, 200, 150, 400), 0.95)
    near2 = make_detection("person", (620, 210, 140, 380), 0.80)
    far_car = make_detection("car", (10, 300, 90, 60), 0.7)
    scored = assessor.assess([near1, near2, far_car], FRAME)
    critical = RiskAssessor.select_critical(scored)
    assert len(critical) == 2
    assert critical[0].risk_score >= critical[1].risk_score


def test_mixed_scene_ranks_pedestrian_above_car():
    assessor = RiskAssessor(default_config())
    ped = make_detection("person", (600, 200, 150, 400), 0.9)
    car = make_detection("car", (50, 300, 100, 80), 0.85)
    scored = assessor.assess([car, ped], FRAME)  # input order reversed
    assert scored[0].detection.class_name == "person"


if __name__ == "__main__":
    tests = [
        test_near_centered_pedestrian_is_critical,
        test_far_peripheral_car_is_low,
        test_traffic_light_never_critical_even_if_near,
        test_select_critical_filters_and_sorts,
        test_mixed_scene_ranks_pedestrian_above_car,
    ]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"  [PASS] {t.__name__}")
        except AssertionError as e:
            print(f"  [FAIL] {t.__name__}: {e}")
            failures += 1
    print("\nALL TESTS PASSED" if failures == 0 else f"\n{failures} TEST(S) FAILED")
    sys.exit(0 if failures == 0 else 1)
