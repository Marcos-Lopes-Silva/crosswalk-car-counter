import numpy as np

from src.detector import Detection, Wheel
from src.geometry import CrosswalkLayout, Zone
from src.ground import FarWheelEstimator, GroundPlane


def to_image(u: float, v: float) -> tuple[float, float]:
    """Mapeamento afim conhecido do chão para a imagem, com ``v`` crescendo para baixo."""
    return 300 + 300 * u + 100 * v, 100 + 150 * u + 80 * v


def make_layout() -> CrosswalkLayout:
    """Faixa diagonal com seis listras igualmente espaçadas e 1 m entre centros."""
    stripes = []
    for k in range(6):
        corners = [to_image(u, k + dv) for u, dv in ((0, -0.2), (1, -0.2), (1, 0.2), (0, 0.2))]
        stripes.append(Zone(k + 1, np.round(corners).astype(np.int32)))
    crosswalk = Zone(0, stripes[0].polygon)
    return CrosswalkLayout((1400, 1000), crosswalk, stripes, stripe_pitch_m=1.0)


def wheel_at(x: float, y: float, lift: float = 0.08) -> Wheel:
    """Roda de 40x40 px cujo ponto de contato fica em ``(x, y)``."""
    bottom = y + 40 * lift
    return Wheel((x - 20, bottom - 40, x + 20, bottom), 0.9)


def estimator() -> FarWheelEstimator:
    ground = GroundPlane.from_layout(make_layout())
    return FarWheelEstimator(ground, {"car": 1.55, "motorcycle": 0.0}, 1.0, 6)


def test_ground_plane_recovers_known_mapping():
    ground = GroundPlane.from_layout(make_layout())
    g = ground.to_ground(np.array([to_image(0.5, 2.0)]))[0]
    assert np.allclose(g, (0.5, 2.0), atol=0.02)


def test_far_wheel_is_added_on_the_side_away_from_camera():
    det = Detection(1, 2, "car", 0.9, (500, 150, 800, 360), [wheel_at(*to_image(0.5, 2.0))])
    estimator().apply([det])
    far = [w for w in det.wheels if w.far_side]
    assert len(far) == 1
    assert np.allclose(far[0].contact_point(), to_image(0.5, 2.0 - 1.55), atol=2)


def test_no_far_wheel_when_both_sides_are_visible():
    wheels = [wheel_at(*to_image(0.5, 2.0)), wheel_at(*to_image(0.5, 2.0 - 1.55))]
    det = Detection(1, 2, "car", 0.9, (400, 100, 800, 360), wheels)
    estimator().apply([det])
    assert not any(w.far_side for w in det.wheels)


def test_motorcycle_gets_no_far_wheel():
    det = Detection(1, 3, "motorcycle", 0.9, (500, 150, 800, 360), [wheel_at(*to_image(0.5, 2.0))])
    estimator().apply([det])
    assert len(det.wheels) == 1


def test_round_logo_on_truck_body_is_dropped():
    wheels = [wheel_at(*to_image(0.5, 2.0)), wheel_at(*to_image(0.2, 2.1)), wheel_at(*to_image(0.3, -4.0))]
    det = Detection(1, 7, "car", 0.9, (0, 0, 900, 400), wheels)
    estimator().apply([det])
    visible = [w for w in det.wheels if not w.far_side]
    assert len(visible) == 2
