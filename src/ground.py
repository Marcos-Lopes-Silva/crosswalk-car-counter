from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection, Wheel
from .geometry import CrosswalkLayout, Zone

LATERAL_MARGIN_M = 0.75


def _stripe_ends(zone: Zone) -> tuple[np.ndarray, np.ndarray]:
    """Pontos médios das duas pontas de uma listra.

    Args:
        zone: Polígono da listra.

    Returns:
        Par ``(ponta de cima, ponta de baixo)`` em pixels, onde "de cima" é a
        ponta com o menor ``y`` na imagem.
    """
    pts = np.unique(zone.polygon.reshape(-1, 2), axis=0).astype(np.float32)
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(float)
    center = hull.mean(axis=0)
    axis = np.linalg.svd(hull - center)[2][0]
    order = np.argsort((hull - center) @ axis)
    a = hull[order[:2]].mean(axis=0)
    b = hull[order[-2:]].mean(axis=0)
    return (a, b) if a[1] < b[1] else (b, a)


class GroundPlane:
    def __init__(self, to_ground: np.ndarray) -> None:
        """Plano do chão definido pelas listras da faixa.

        No plano, ``u`` corre ao longo das listras (uma unidade é o comprimento de
        uma listra) e ``v`` atravessa as listras (uma unidade é a distância entre
        os centros de duas listras vizinhas). Como as listras ficam paralelas ao
        sentido do tráfego, ``v`` é a direção lateral dos veículos.

        Args:
            to_ground: Homografia 3x3 da imagem para o plano.
        """
        self.to_ground_h = to_ground
        self.to_image_h = np.linalg.inv(to_ground)

    @classmethod
    def from_layout(cls, layout: CrosswalkLayout, margin: int = 15) -> "GroundPlane | None":
        """Calcula o plano a partir dos polígonos das listras.

        As listras são consideradas igualmente espaçadas, com o mesmo comprimento
        e com as pontas alinhadas, como numa faixa pintada no padrão. Pontas
        cortadas pela borda do frame são ignoradas.

        Args:
            layout: Layout com as listras na ordem em que aparecem na faixa.
            margin: Distância da borda, em pixels, abaixo da qual uma ponta é
                considerada cortada.

        Returns:
            Plano do chão, ou ``None`` se as listras não bastarem para o cálculo.
        """
        width, height = layout.frame_size
        image_pts, ground_pts = [], []
        for k, stripe in enumerate(layout.stripes):
            top, bottom = _stripe_ends(stripe)
            for u, point in ((0.0, top), (1.0, bottom)):
                x, y = point
                cut = width and height and (x > width - margin or y > height - margin or x < margin or y < margin)
                if not cut:
                    image_pts.append(point)
                    ground_pts.append((u, float(k)))
        if len(image_pts) < 4 or len({u for u, _ in ground_pts}) < 2:
            return None
        h, _ = cv2.findHomography(np.array(image_pts), np.array(ground_pts))
        return cls(h) if h is not None else None

    def to_ground(self, points: np.ndarray) -> np.ndarray:
        """Projeta pontos da imagem no plano do chão.

        Args:
            points: Array ``(N, 2)`` em pixels.

        Returns:
            Array ``(N, 2)`` com as coordenadas ``(u, v)``.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.to_ground_h).reshape(-1, 2)

    def to_image(self, points: np.ndarray) -> np.ndarray:
        """Projeta pontos do plano do chão na imagem.

        Args:
            points: Array ``(N, 2)`` com coordenadas ``(u, v)``.

        Returns:
            Array ``(N, 2)`` em pixels.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.to_image_h).reshape(-1, 2)


class FarWheelEstimator:
    def __init__(
        self,
        ground: GroundPlane,
        track_widths: dict[str, float],
        stripe_pitch: float,
        stripe_count: int,
        contact_lift: float = 0.08,
    ) -> None:
        """Usa o plano do chão para validar as rodas e estimar as que estão escondidas.

        Args:
            ground: Plano do chão da faixa.
            track_widths: Bitola, em metros, de cada classe; classes ausentes ou
                com zero (motos) não recebem rodas estimadas.
            stripe_pitch: Distância, em metros, entre os centros de duas listras.
            stripe_count: Quantidade de listras, usada para limitar a estimativa
                aos arredores da faixa, onde o plano é confiável.
            contact_lift: Fração da altura da roda usada para o ponto de contato.
        """
        self.ground = ground
        self.track_widths = {k: v / stripe_pitch for k, v in track_widths.items()}
        self.lateral_margin = LATERAL_MARGIN_M / stripe_pitch
        self.stripe_count = stripe_count
        self.contact_lift = contact_lift

    def _near_crosswalk(self, point: np.ndarray) -> bool:
        """Indica se um ponto do plano está perto o bastante da faixa.

        Args:
            point: Coordenadas ``(u, v)``.

        Returns:
            ``True`` se o ponto estiver na região em que o plano é confiável.
        """
        u, v = point
        return -1.0 <= u <= 2.0 and -3.0 <= v <= self.stripe_count + 2.0

    def _drop_off_ground(self, det: Detection, track: float) -> None:
        """Descarta rodas que não podem estar no chão junto com as demais.

        A roda mais baixa na imagem é tomada como referência, por ser a que com
        certeza toca o chão. Rodas cujo ponto de contato, projetado no plano,
        fique lateralmente mais longe dela do que a bitola mais uma margem são
        descartadas; isso elimina objetos redondos na carroceria, como logotipos
        em baús de caminhão.

        Args:
            det: Veículo cujas rodas são filtradas no lugar.
            track: Bitola da classe do veículo, em unidades do plano.
        """
        if len(det.wheels) < 2:
            return
        contacts = np.array([w.contact_point(self.contact_lift) for w in det.wheels])
        ground = self.ground.to_ground(contacts)
        ref = int(np.argmax(contacts[:, 1]))
        if not self._near_crosswalk(ground[ref]):
            return
        limit = track + self.lateral_margin
        det.wheels = [
            w for w, g in zip(det.wheels, ground) if abs(g[1] - ground[ref][1]) <= limit
        ]

    def apply(self, detections: list[Detection]) -> None:
        """Filtra as rodas de cada veículo e acrescenta as do lado oposto à câmera.

        Para cada roda visível, a roda do mesmo eixo fica a uma bitola de
        distância na direção lateral do plano, do lado que aparece mais acima na
        imagem (mais longe da câmera). Nada é acrescentado quando já há uma roda
        detectada perto desse ponto, nem quando a própria roda já é a do lado de
        lá de outra roda detectada, como num veículo visto de frente.

        Args:
            detections: Veículos do frame; a lista ``wheels`` é atualizada no lugar.
        """
        for det in detections:
            track = self.track_widths.get(det.class_name, 0.0)
            self._drop_off_ground(det, track)
            visible = [w for w in det.wheels if not w.far_side]
            if track <= 0 or not visible:
                continue
            contacts = np.array([w.contact_point(self.contact_lift) for w in visible])
            ground = self.ground.to_ground(contacts)
            for wheel, contact, g in zip(visible, contacts, ground):
                if not self._near_crosswalk(g):
                    continue
                options = self.ground.to_image(np.array([g + (0.0, track), g - (0.0, track)]))
                far_index = int(np.argmin(options[:, 1]))
                far, near = options[far_index], options[1 - far_index]
                x1, y1, x2, y2 = wheel.bbox
                w, h = x2 - x1, y2 - y1
                limit = 0.6 * w
                if (np.linalg.norm(contacts - far, axis=1) < limit).any():
                    continue
                if (np.linalg.norm(contacts - near, axis=1) < limit).any():
                    continue
                bottom = far[1] + h * self.contact_lift
                det.wheels.append(
                    Wheel(
                        (far[0] - w / 2, bottom - h, far[0] + w / 2, bottom),
                        wheel.confidence,
                        estimated=True,
                        far_side=True,
                    )
                )
