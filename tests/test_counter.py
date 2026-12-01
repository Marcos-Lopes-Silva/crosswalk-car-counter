import numpy as np

from src.counter import CrosswalkCounter
from src.detector import Detection, Wheel, assign_wheels
from src.geometry import CrosswalkLayout, Zone
from src.tracker import TrackManager


def make_layout() -> CrosswalkLayout:
    """Faixa horizontal com duas listras finas verticais em x=300 e x=500."""
    stripes = [
        Zone(1, np.array([[295, 0], [305, 0], [305, 1000], [295, 1000]], np.int32)),
        Zone(2, np.array([[495, 0], [505, 0], [505, 1000], [495, 1000]], np.int32)),
    ]
    crosswalk = Zone(0, np.array([[280, 0], [520, 0], [520, 1000], [280, 1000]], np.int32))
    return CrosswalkLayout((1000, 1000), crosswalk, stripes)


def car(tid: int, x1: float, y2: float = 600, w: float = 200, h: float = 100, cls: str = "car") -> Detection:
    """Veículo com duas rodas visíveis, uma em cada ponta da caixa."""
    wheels = [
        Wheel((x1 + 20, y2 - 40, x1 + 60, y2), 0.9),
        Wheel((x1 + w - 60, y2 - 40, x1 + w - 20, y2), 0.9),
    ]
    return Detection(tid, 2, cls, 0.9, (x1, y2 - h, x1 + w, y2), wheels)


def stripe_counts(counter: CrosswalkCounter) -> dict[int, int]:
    return {s["id"]: s["count"] for s in counter.snapshot()["stripes"]}


def test_vehicle_counted_once_per_stripe():
    c = CrosswalkCounter(make_layout())
    for x in range(0, 700, 25):
        c.update([car(1, x)])
    snap = c.snapshot()
    assert snap["total"] == 1
    assert snap["by_class"] == {"car": 1}
    assert stripe_counts(c) == {1: 1, 2: 1}


def test_fast_vehicle_does_not_skip_thin_stripe():
    c = CrosswalkCounter(make_layout())
    c.update([car(1, 100)])
    c.update([car(1, 230)])
    assert stripe_counts(c)[1] == 1


def test_vehicle_outside_crosswalk_is_not_counted():
    c = CrosswalkCounter(make_layout())
    for x in range(0, 60, 10):
        c.update([car(1, x)])
    assert c.snapshot()["total"] == 0


def test_stationary_vehicle_is_ignored():
    c = CrosswalkCounter(make_layout())
    det = car(1, 260)
    det.stationary = True
    c.update([det])
    assert c.snapshot()["total"] == 0
    assert stripe_counts(c) == {1: 0, 2: 0}


def test_class_change_moves_count():
    c = CrosswalkCounter(make_layout())
    c.update([car(1, 260, cls="car")])
    c.update([car(1, 270, cls="truck")])
    assert c.snapshot()["by_class"] == {"truck": 1}


def test_expired_tracks_become_events_and_reset():
    c = CrosswalkCounter(make_layout())
    c.update([car(1, 260), car(2, 460, y2=800, cls="bus")])
    c.update([], expired_ids=[1, 2])
    assert len(c.snapshot()["recent_events"]) == 2
    c.reset()
    assert c.snapshot()["total"] == 0


def test_track_manager_marks_parked_vehicle():
    tm = TrackManager(stationary_frames=5)
    for _ in range(5):
        det = car(1, 100)
        tm.update([det])
    assert det.stationary
    assert tm.stationary_count == 1 and tm.active_count == 0

    det = car(1, 180)
    tm.update([det])
    assert not det.stationary
    assert tm.active_count == 1


def test_track_manager_restores_hidden_wheels():
    tm = TrackManager()
    tm.update([car(1, 100)])
    hidden = Detection(1, 2, "car", 0.9, (150, 500, 350, 600))
    tm.update([hidden])
    assert len(hidden.wheels) == 2
    assert all(w.estimated for w in hidden.wheels)
    assert hidden.wheels[0].bbox[0] == 170


def test_track_manager_stabilizes_class():
    tm = TrackManager()
    for _ in range(4):
        tm.update([car(1, 100, cls="truck")])
    det = car(1, 100, cls="car")
    tm.update([det])
    assert det.class_name == "truck"


def test_assign_wheels_prefers_vehicle_in_front():
    back = Detection(1, 2, "car", 0.9, (100, 380, 400, 500))
    front = Detection(2, 2, "car", 0.9, (150, 450, 450, 600))
    boxes = np.array([[200, 560, 240, 600], [120, 460, 160, 500], [600, 560, 640, 600]], float)
    assign_wheels([back, front], boxes, np.array([0.9, 0.9, 0.9]))
    assert [w.bbox[0] for w in front.wheels] == [200]
    assert [w.bbox[0] for w in back.wheels] == [120]


def test_layout_scaling_and_area():
    layout = make_layout().scaled_to(500, 500)
    assert layout.stripes[0].polygon[0].tolist() == [148, 0]
    assert layout.area.contains((200, 250))


def test_new_track_inherits_parked_state():
    tm = TrackManager(stationary_frames=3, max_missing_frames=2)
    for _ in range(3):
        tm.update([car(1, 100)])
    for _ in range(3):
        tm.update([])
    reborn = car(7, 102)
    tm.update([reborn])
    assert reborn.stationary
