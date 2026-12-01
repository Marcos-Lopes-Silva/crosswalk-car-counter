import numpy as np

from src.detector import TrackerInput


def test_buffered_boxes_keep_center_and_grow_per_box():
    xyxy = np.array([[0, 0, 10, 20], [100, 100, 110, 120]], float)
    data = TrackerInput.buffered(xyxy, np.array([0.9, 0.8]), np.array([2, 3]), np.array([0.0, 0.5]))
    assert np.allclose(data.xywh[0], [5, 10, 10, 20])
    assert np.allclose(data.xywh[1], [105, 110, 20, 40])


def test_tracker_input_supports_boolean_indexing():
    data = TrackerInput.buffered(np.zeros((3, 4)), np.array([0.1, 0.5, 0.9]), np.array([2, 3, 7]), 0.0)
    subset = data[data.conf > 0.3]
    assert len(subset) == 2
    assert subset.cls.tolist() == [3, 7]
