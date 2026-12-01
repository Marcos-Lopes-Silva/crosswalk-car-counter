from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_STRIPE_PITCH_M = 1.0


@dataclass
class Zone:
    id: int
    polygon: np.ndarray

    def contains(self, point, tol: float = 0.0) -> bool:
        """Verifica se um ponto está dentro do polígono.

        Args:
            point: Coordenadas ``(x, y)`` em pixels.
            tol: Distância máxima, em pixels, que o ponto pode estar fora da borda.

        Returns:
            ``True`` se o ponto estiver dentro do polígono ou a até ``tol`` pixels dele.
        """
        d = cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), True)
        return d >= -tol

    def contains_any(self, points: np.ndarray, tol: float = 0.0) -> bool:
        """Verifica se algum dos pontos está dentro do polígono.

        Args:
            points: Array ``(N, 2)`` de coordenadas em pixels.
            tol: Tolerância em pixels repassada para :meth:`contains`.

        Returns:
            ``True`` se pelo menos um ponto estiver dentro do polígono.
        """
        return any(self.contains(p, tol) for p in points)

    def crossed_by(self, start, end, tol: float = 0.0, step: float = 4.0) -> bool:
        """Verifica se o segmento entre dois pontos passa pelo polígono.

        O segmento é amostrado a cada ``step`` pixels, o que cobre o caso em que um
        ponto pula uma listra fina entre dois frames consecutivos.

        Args:
            start: Ponto inicial ``(x, y)``.
            end: Ponto final ``(x, y)``.
            tol: Tolerância em pixels repassada para :meth:`contains`.
            step: Distância, em pixels, entre as amostras do segmento.

        Returns:
            ``True`` se alguma amostra do segmento estiver dentro do polígono.
        """
        a = np.asarray(start, dtype=float)
        b = np.asarray(end, dtype=float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        return self.contains_any(np.linspace(a, b, n), tol)

    @property
    def centroid(self) -> tuple[int, int]:
        """Centro de massa do polígono em pixels inteiros."""
        m = cv2.moments(self.polygon)
        if m["m00"] == 0:
            x, y = self.polygon.mean(axis=0)
            return int(x), int(y)
        return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])


@dataclass
class CrosswalkLayout:
    frame_size: tuple[int, int]
    crosswalk: Zone
    stripes: list[Zone]
    stripe_pitch_m: float = DEFAULT_STRIPE_PITCH_M

    @classmethod
    def load(cls, path: Path) -> "CrosswalkLayout":
        """Carrega o layout da faixa a partir de um arquivo JSON.

        Args:
            path: Caminho do JSON com ``frame_size``, ``crosswalk``, ``stripes`` e,
                opcionalmente, ``stripe_pitch_m`` (distância em metros entre os
                centros de duas listras vizinhas).

        Returns:
            Layout com as listras ordenadas pelo ``id``.

        Raises:
            ValueError: Se o arquivo não definir nenhuma listra.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        stripes = [
            Zone(id=int(s["id"]), polygon=np.asarray(s["polygon"], dtype=np.int32))
            for s in data["stripes"]
        ]
        if not stripes:
            raise ValueError(f"{path}: nenhuma listra definida em 'stripes'")
        stripes.sort(key=lambda z: z.id)

        if data.get("crosswalk"):
            cw_poly = np.asarray(data["crosswalk"], dtype=np.int32)
        else:
            cw_poly = cv2.convexHull(np.vstack([s.polygon for s in stripes])).reshape(-1, 2)

        return cls(
            frame_size=tuple(data.get("frame_size", (0, 0))),
            crosswalk=Zone(id=0, polygon=cw_poly),
            stripes=stripes,
            stripe_pitch_m=float(data.get("stripe_pitch_m", DEFAULT_STRIPE_PITCH_M)),
        )

    @property
    def area(self) -> Zone:
        """Região total da faixa: envoltória convexa da faixa e de todas as listras."""
        points = np.vstack([self.crosswalk.polygon] + [s.polygon for s in self.stripes])
        return Zone(id=0, polygon=cv2.convexHull(points).reshape(-1, 2))

    def scaled_to(self, width: int, height: int) -> "CrosswalkLayout":
        """Reescala o layout para outra resolução de vídeo.

        Args:
            width: Largura do frame de destino.
            height: Altura do frame de destino.

        Returns:
            Novo layout reescalado, ou o próprio layout se a resolução já for a mesma.
        """
        ref_w, ref_h = self.frame_size
        if not ref_w or not ref_h or (ref_w, ref_h) == (width, height):
            return self
        factor = np.array([width / ref_w, height / ref_h])

        def scale(z: Zone) -> Zone:
            return Zone(z.id, np.round(z.polygon * factor).astype(np.int32))

        return CrosswalkLayout(
            frame_size=(width, height),
            crosswalk=scale(self.crosswalk),
            stripes=[scale(s) for s in self.stripes],
            stripe_pitch_m=self.stripe_pitch_m,
        )

    def to_dict(self) -> dict:
        """Serializa o layout em um dicionário compatível com JSON.

        Returns:
            Dicionário com ``frame_size``, ``crosswalk``, ``stripes`` e ``stripe_pitch_m``.
        """
        return {
            "frame_size": list(self.frame_size),
            "crosswalk": self.crosswalk.polygon.tolist(),
            "stripes": [{"id": s.id, "polygon": s.polygon.tolist()} for s in self.stripes],
            "stripe_pitch_m": self.stripe_pitch_m,
        }
