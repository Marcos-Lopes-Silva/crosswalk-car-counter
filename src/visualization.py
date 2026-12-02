from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection
from .geometry import CrosswalkLayout
from .tracker import TrackManager

CROSSWALK_COLOR = (0, 200, 255)
STRIPE_COLOR = (230, 230, 230)
STRIPE_ACTIVE_COLOR = (214, 120, 42)
STATIONARY_COLOR = (140, 140, 140)
WHEEL_COLOR = (0, 0, 255)
FAR_WHEEL_COLOR = (0, 165, 255)
TEXT_BG = (20, 20, 20)
CLASS_COLORS = {
    "car": (90, 220, 90),
    "motorcycle": (255, 180, 0),
    "bus": (0, 140, 255),
    "truck": (200, 80, 220),
}
CLASS_LABELS = {"car": "carro", "motorcycle": "moto", "bus": "onibus", "truck": "caminhao"}


def _label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.5) -> None:
    """Escreve um texto branco sobre um fundo escuro.

    Args:
        img: Imagem a ser anotada no lugar.
        text: Texto a escrever.
        org: Canto inferior esquerdo do texto.
        scale: Escala da fonte.
    """
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + 2), TEXT_BG, -1)
    cv2.putText(img, text, (x + 2, y - base + 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def _draw_vehicle(img: np.ndarray, det: Detection, contact_lift: float) -> None:
    """Desenha a caixa, o rótulo, as rodas e os pontos de contato de um veículo.

    Args:
        img: Imagem a ser anotada no lugar.
        det: Veículo rastreado.
        contact_lift: Fração da altura da roda usada para o ponto de contato.
    """
    x1, y1, x2, y2 = map(int, det.bbox)
    color = STATIONARY_COLOR if det.stationary else CLASS_COLORS.get(det.class_name, (90, 220, 90))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1 if det.stationary else 2)
    name = CLASS_LABELS.get(det.class_name, det.class_name)
    suffix = " parado" if det.stationary else ""
    _label(img, f"#{det.track_id} {name}{suffix}", (x1, max(y1, 16)), 0.5)
    if det.stationary:
        return

    for wheel in det.wheels:
        wx1, wy1, wx2, wy2 = map(int, wheel.bbox)
        px, py = map(int, wheel.contact_point(contact_lift))
        if wheel.far_side:
            cv2.circle(img, (px, py), 5, FAR_WHEEL_COLOR, 2)
            continue
        if not wheel.estimated:
            cv2.rectangle(img, (wx1, wy1), (wx2, wy2), WHEEL_COLOR, 1)
        cv2.circle(img, (px, py), 5, WHEEL_COLOR, 1 if wheel.estimated else -1)
    if not det.wheels:
        for px, py in det.box_ground_points().astype(int):
            cv2.circle(img, (px, py), 5, WHEEL_COLOR, 1)


def draw_frame(
    frame: np.ndarray,
    layout: CrosswalkLayout,
    detections: list[Detection],
    tracks: TrackManager,
    snapshot: dict,
    contact_lift: float = 0.08,
) -> np.ndarray:
    """Gera o frame anotado com a faixa, as listras, os veículos e as contagens.

    Args:
        frame: Imagem BGR original.
        layout: Layout da faixa na resolução do frame.
        detections: Veículos rastreados no frame.
        tracks: Histórico dos tracks, usado para os contadores do cabeçalho.
        snapshot: Contagens atuais retornadas por ``CrosswalkCounter.snapshot``.
        contact_lift: Fração da altura da roda usada para o ponto de contato.

    Returns:
        Nova imagem anotada.
    """
    out = frame.copy()
    overlay = out.copy()
    counts = {s["id"]: s["count"] for s in snapshot["stripes"]}
    active = set(snapshot["active_stripes"])

    for stripe in layout.stripes:
        color = STRIPE_ACTIVE_COLOR if stripe.id in active else STRIPE_COLOR
        cv2.fillPoly(overlay, [stripe.polygon], color)
    cv2.addWeighted(overlay, 0.35, out, 0.65, 0, out)

    cv2.polylines(out, [layout.crosswalk.polygon], True, CROSSWALK_COLOR, 2)
    for stripe in layout.stripes:
        cv2.polylines(out, [stripe.polygon], True, STRIPE_COLOR, 1)
        cx, cy = stripe.centroid
        _label(out, f"L{stripe.id}:{counts.get(stripe.id, 0)}", (cx - 18, cy), 0.45)

    for det in sorted(detections, key=lambda d: d.bbox[3]):
        _draw_vehicle(out, det, contact_lift)

    _label(out, f"Total: {snapshot['total']}", (10, 30), 0.8)
    _label(
        out,
        f"Em movimento: {tracks.active_count}  Parados: {tracks.stationary_count}",
        (10, 62),
        0.6,
    )
    return out
