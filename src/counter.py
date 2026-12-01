from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from .detector import Detection
from .geometry import CrosswalkLayout


@dataclass
class _TrackState:
    class_name: str = "vehicle"
    counted: bool = False
    stripes: set[int] = field(default_factory=set)
    points: np.ndarray | None = None
    anchor: np.ndarray | None = None


@dataclass
class CrossingEvent:
    timestamp: float
    track_id: int
    class_name: str
    stripes: list[int]


class CrosswalkCounter:
    def __init__(
        self,
        layout: CrosswalkLayout,
        contact_lift: float = 0.08,
        tolerance: float = 3.0,
    ) -> None:
        """Conta os veículos que cruzam a faixa e as listras pisadas por cada um.

        Args:
            layout: Polígonos da faixa e das listras.
            contact_lift: Fração da altura da roda usada para achar o ponto de contato.
            tolerance: Distância, em pixels, que um ponto pode estar fora da listra e
                ainda assim ser considerado sobre ela.
        """
        self.layout = layout
        self.contact_lift = contact_lift
        self.tolerance = tolerance
        self._area = layout.area
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Zera todas as contagens e o estado dos veículos."""
        with self._lock:
            self._states: dict[int, _TrackState] = {}
            self.total = 0
            self.by_class: Counter[str] = Counter()
            self.stripe_counts: dict[int, int] = {s.id: 0 for s in self.layout.stripes}
            self.events: deque[CrossingEvent] = deque(maxlen=50)
            self.started_at = time.time()
            self.active_stripes: set[int] = set()

    def set_layout(self, layout: CrosswalkLayout) -> None:
        """Troca o layout em uso, mantendo as contagens já feitas.

        Args:
            layout: Novo layout, normalmente o mesmo reescalado para o vídeo.
        """
        with self._lock:
            self.layout = layout
            self._area = layout.area
            for s in layout.stripes:
                self.stripe_counts.setdefault(s.id, 0)

    def update(self, detections: list[Detection], expired_ids: list[int] = ()) -> None:
        """Processa os veículos de um frame.

        Args:
            detections: Veículos rastreados no frame.
            expired_ids: Tracks encerrados, que viram eventos de travessia se contaram.
        """
        with self._lock:
            self.active_stripes = set()
            for det in detections:
                self._update_track(det)
            for tid in expired_ids:
                self._finish_track(tid)

    def _paths(self, state: _TrackState, det: Detection, points: np.ndarray) -> list[tuple]:
        """Monta o trajeto de cada ponto de contato desde o frame anterior.

        Cada ponto atual é ligado ao ponto anterior mais próximo da posição prevista
        pelo deslocamento do veículo. Sem histórico, ou com um salto grande demais,
        o trajeto vira um único ponto.

        Args:
            state: Estado do track com os pontos do frame anterior.
            det: Detecção atual.
            points: Pontos de contato atuais.

        Returns:
            Lista de pares ``(início, fim)``.
        """
        anchor = np.asarray(det.bottom_center)
        if state.points is None or len(state.points) == 0:
            return [(p, p) for p in points]

        width = det.bbox[2] - det.bbox[0]
        shift = anchor - state.anchor
        if np.linalg.norm(shift) > 3 * max(width, 1.0):
            return [(p, p) for p in points]

        predicted = state.points + shift
        paths = []
        for p in points:
            dist = np.linalg.norm(predicted - p, axis=1)
            i = int(dist.argmin())
            start = state.points[i] if dist[i] <= 0.5 * width else p
            paths.append((start, p))
        return paths

    def _update_track(self, det: Detection) -> None:
        """Atualiza as contagens com um veículo do frame atual.

        Args:
            det: Veículo rastreado.
        """
        state = self._states.setdefault(det.track_id, _TrackState())
        self._sync_class(state, det.class_name)

        points = det.ground_points(self.contact_lift)
        paths = self._paths(state, det, points)
        state.points, state.anchor = points, np.asarray(det.bottom_center)
        if det.stationary:
            return

        tol = self.tolerance
        if not state.counted and any(self._area.crossed_by(a, b, tol) for a, b in paths):
            state.counted = True
            self.total += 1
            self.by_class[state.class_name] += 1

        for stripe in self.layout.stripes:
            if any(stripe.crossed_by(a, b, tol) for a, b in paths):
                if stripe.contains_any(points, tol):
                    self.active_stripes.add(stripe.id)
                if stripe.id not in state.stripes:
                    state.stripes.add(stripe.id)
                    self.stripe_counts[stripe.id] += 1

    def _sync_class(self, state: _TrackState, class_name: str) -> None:
        """Mantém a contagem por classe coerente quando a classe do veículo muda.

        Args:
            state: Estado do track.
            class_name: Classe estabilizada no frame atual.
        """
        if class_name == state.class_name:
            return
        if state.counted:
            self.by_class[state.class_name] -= 1
            if self.by_class[state.class_name] <= 0:
                del self.by_class[state.class_name]
            self.by_class[class_name] += 1
        state.class_name = class_name

    def _finish_track(self, track_id: int) -> None:
        """Encerra um track e registra o evento de travessia se ele foi contado.

        Args:
            track_id: ID do track expirado.
        """
        state = self._states.pop(track_id, None)
        if state and state.counted:
            self.events.appendleft(
                CrossingEvent(
                    timestamp=time.time(),
                    track_id=track_id,
                    class_name=state.class_name,
                    stripes=sorted(state.stripes),
                )
            )

    def snapshot(self) -> dict:
        """Retorna uma cópia das contagens atuais pronta para serializar.

        Returns:
            Dicionário com total, contagem por classe, por listra, listras ativas e
            eventos recentes.
        """
        with self._lock:
            return {
                "total": self.total,
                "by_class": dict(self.by_class),
                "stripes": [
                    {"id": sid, "count": self.stripe_counts[sid]}
                    for sid in sorted(self.stripe_counts)
                ],
                "active_stripes": sorted(self.active_stripes),
                "recent_events": [
                    {
                        "timestamp": e.timestamp,
                        "track_id": e.track_id,
                        "class_name": e.class_name,
                        "stripes": e.stripes,
                    }
                    for e in list(self.events)[:15]
                ],
                "started_at": self.started_at,
            }
