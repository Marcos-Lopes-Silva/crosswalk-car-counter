from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .detector import Detection, Wheel


def _iou(a, b) -> float:
    """Interseção sobre união entre duas caixas ``xyxy``.

    Args:
        a: Primeira caixa.
        b: Segunda caixa.

    Returns:
        Valor entre 0 e 1.
    """
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TrackInfo:
    track_id: int
    last_seen: int
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    class_votes: Counter = field(default_factory=Counter)
    positions: deque = field(default_factory=deque)
    wheel_layout: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    stationary: bool = False
    anchor: np.ndarray | None = None

    @property
    def class_name(self) -> str:
        """Classe mais votada ao longo da vida do track."""
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "vehicle"


class TrackManager:
    def __init__(
        self,
        max_missing_frames: int = 30,
        stationary_frames: int = 21,
        stationary_ratio: float = 0.2,
        parked_memory_frames: int = 70,
    ) -> None:
        """Mantém o histórico dos veículos rastreados entre os frames.

        Args:
            max_missing_frames: Frames sem detecção até o track ser descartado.
            stationary_frames: Janela, em frames, usada para decidir se o veículo está parado.
            stationary_ratio: Deslocamento máximo na janela, como fração da altura
                do veículo, para considerá-lo parado.
            parked_memory_frames: Por quantos frames um veículo parado que sumiu
                (por exemplo, encoberto por outro) é lembrado para que o track
                novo no mesmo lugar já nasça parado.
        """
        self.max_missing = max_missing_frames
        self.stationary_frames = max(2, stationary_frames)
        self.stationary_ratio = stationary_ratio
        self.parked_memory_frames = parked_memory_frames
        self.frame_idx = 0
        self.tracks: dict[int, TrackInfo] = {}
        self._parked: list[tuple[int, tuple, np.ndarray]] = []

    def update(self, detections: list[Detection]) -> list[int]:
        """Incorpora as detecções do frame atual.

        Estabiliza a classe de cada veículo por votação, completa as rodas que não
        foram vistas neste frame com a última posição conhecida delas e marca os
        veículos parados.

        Args:
            detections: Veículos rastreados no frame; são atualizados no lugar.

        Returns:
            IDs dos tracks que expiraram neste frame.
        """
        self.frame_idx += 1
        for det in detections:
            info = self.tracks.get(det.track_id)
            if info is None:
                info = self.tracks[det.track_id] = TrackInfo(
                    det.track_id,
                    self.frame_idx,
                    positions=deque(maxlen=self.stationary_frames),
                )
                self._inherit_parked(info, det)
            info.last_seen = self.frame_idx
            info.bbox = det.bbox
            info.class_votes[det.class_name] += det.confidence
            det.class_name = info.class_name
            info.positions.append(det.bottom_center)
            self._sync_wheels(info, det)
            det.stationary = self._update_stationary(info, det)

        expired = [
            tid for tid, info in self.tracks.items()
            if self.frame_idx - info.last_seen > self.max_missing
        ]
        for tid in expired:
            info = self.tracks.pop(tid)
            if info.stationary:
                self._parked.append((info.last_seen, info.bbox, info.anchor))
        self._parked = [
            p for p in self._parked if self.frame_idx - p[0] <= self.parked_memory_frames
        ]
        return expired

    def _inherit_parked(self, info: TrackInfo, det: Detection) -> None:
        """Marca como parado um track novo que surge onde havia um veículo parado.

        Considera tanto os tracks parados que não apareceram neste frame quanto os
        que expiraram há pouco tempo.

        Args:
            info: Histórico recém-criado do track.
            det: Detecção que originou o track.
        """
        candidates = [
            (t.bbox, t.anchor) for t in self.tracks.values()
            if t.stationary and t.last_seen < self.frame_idx
        ]
        candidates += [(bbox, anchor) for _, bbox, anchor in self._parked]
        for bbox, anchor in candidates:
            if _iou(bbox, det.bbox) >= 0.6:
                info.stationary, info.anchor = True, anchor
                return

    def _sync_wheels(self, info: TrackInfo, det: Detection) -> None:
        """Guarda a posição relativa das rodas vistas ou restaura a última conhecida.

        Args:
            info: Histórico do track.
            det: Detecção do frame atual.
        """
        x1, y1, x2, y2 = det.bbox
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        if det.wheels:
            info.wheel_layout = []
            for wheel in det.wheels:
                wx1, wy1, wx2, wy2 = wheel.bbox
                info.wheel_layout.append(
                    ((wx1 - x1) / w, (wy1 - y1) / h, (wx2 - x1) / w, (wy2 - y1) / h, wheel.confidence)
                )
            return
        det.wheels = [
            Wheel((x1 + u1 * w, y1 + v1 * h, x1 + u2 * w, y1 + v2 * h), conf, estimated=True)
            for u1, v1, u2, v2, conf in info.wheel_layout
        ]

    def _update_stationary(self, info: TrackInfo, det: Detection) -> bool:
        """Decide se o veículo está parado, com histerese para evitar oscilação.

        O veículo passa a ser considerado parado quando, durante toda a janela, a
        base da caixa não se afasta da mediana das posições mais que
        ``stationary_ratio`` da sua altura. Volta a ser considerado em movimento
        quando se afasta mais que o dobro desse limite do ponto em que parou.

        Args:
            info: Histórico do track.
            det: Detecção do frame atual.

        Returns:
            ``True`` se o veículo estiver parado.
        """
        limit = self.stationary_ratio * max(det.height, 1.0)
        current = np.asarray(det.bottom_center)
        if info.stationary:
            if np.linalg.norm(current - info.anchor) > 2 * limit:
                info.stationary, info.anchor = False, None
            return info.stationary

        if len(info.positions) < self.stationary_frames:
            return False
        pts = np.asarray(info.positions)
        median = np.median(pts, axis=0)
        if np.linalg.norm(pts - median, axis=1).max() <= limit:
            info.stationary, info.anchor = True, median
        return info.stationary

    @property
    def active_count(self) -> int:
        """Quantidade de veículos em movimento visíveis no frame atual."""
        return sum(
            1 for t in self.tracks.values()
            if t.last_seen == self.frame_idx and not t.stationary
        )

    @property
    def stationary_count(self) -> int:
        """Quantidade de veículos parados visíveis no frame atual."""
        return sum(
            1 for t in self.tracks.values()
            if t.last_seen == self.frame_idx and t.stationary
        )

    def reset(self) -> None:
        """Descarta todo o histórico."""
        self.frame_idx = 0
        self.tracks.clear()
        self._parked.clear()
