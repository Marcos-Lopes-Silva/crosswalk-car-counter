from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Wheel:
    bbox: tuple[float, float, float, float]
    confidence: float
    estimated: bool = False
    far_side: bool = False

    def contact_point(self, lift: float = 0.08) -> tuple[float, float]:
        """Ponto onde o pneu toca o chão.

        Args:
            lift: Fração da altura da roda subtraída da base da caixa, para
                compensar a sombra e a folga da detecção.

        Returns:
            Coordenadas ``(x, y)`` do ponto de contato em pixels.
        """
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2 - (y2 - y1) * lift


@dataclass
class Detection:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    wheels: list[Wheel] = field(default_factory=list)
    stationary: bool = False

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ponto central da base da caixa do veículo."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2

    @property
    def height(self) -> float:
        """Altura da caixa do veículo em pixels."""
        return self.bbox[3] - self.bbox[1]

    def box_ground_points(self, margin: float = 0.18, lift: float = 0.03) -> np.ndarray:
        """Estima as rodas a partir da caixa do veículo quando nenhuma roda foi vista.

        Args:
            margin: Fração da largura descartada em cada lado da caixa.
            lift: Fração da altura subtraída da base da caixa.

        Returns:
            Array ``(2, 2)`` com os pontos estimados das rodas traseira e dianteira.
        """
        x1, y1, x2, y2 = self.bbox
        w, h = x2 - x1, y2 - y1
        y = y2 - h * lift
        return np.array([[x1 + w * margin, y], [x2 - w * margin, y]])

    def ground_points(self, lift: float = 0.08) -> np.ndarray:
        """Pontos de contato do veículo com o chão.

        Usa as rodas associadas ao veículo; sem rodas, recai na estimativa pela caixa.

        Args:
            lift: Fração da altura da roda repassada para :meth:`Wheel.contact_point`.

        Returns:
            Array ``(N, 2)`` de pontos em pixels.
        """
        if self.wheels:
            return np.array([w.contact_point(lift) for w in self.wheels])
        return self.box_ground_points()


@dataclass
class TrackerInput:
    xywh: np.ndarray
    conf: np.ndarray
    cls: np.ndarray

    @classmethod
    def buffered(
        cls, xyxy: np.ndarray, conf: np.ndarray, classes: np.ndarray, buffer: np.ndarray | float
    ) -> "TrackerInput":
        """Monta a entrada do rastreador com as caixas ampliadas em volta do centro.

        Ampliar as caixas só para a associação (IoU com margem) mantém a
        sobreposição entre frames de veículos rápidos e pequenos, como motos, que
        a 7 fps andam quase o próprio tamanho de um frame para o outro.

        Args:
            xyxy: Caixas detectadas, ``(N, 4)``.
            conf: Confiança de cada caixa.
            classes: Classe de cada caixa.
            buffer: Fração da largura e da altura acrescentada em cada lado, uma
                para todas as caixas ou uma por caixa.

        Returns:
            Entrada pronta para ``BYTETracker.update``.
        """
        xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4)
        wh = xyxy[:, 2:] - xyxy[:, :2]
        center = xyxy[:, :2] + wh / 2
        scale = 1 + 2 * np.broadcast_to(np.asarray(buffer, dtype=float), (len(xyxy),)).reshape(-1, 1)
        return cls(np.hstack([center, wh * scale]), np.asarray(conf), np.asarray(classes))

    def __len__(self) -> int:
        """Quantidade de caixas."""
        return len(self.conf)

    def __getitem__(self, index) -> "TrackerInput":
        """Subconjunto das caixas, como espera o rastreador.

        Args:
            index: Máscara booleana ou índices.

        Returns:
            Nova entrada só com as caixas selecionadas.
        """
        return TrackerInput(self.xywh[index], self.conf[index], self.cls[index])


def assign_wheels(
    vehicles: list[Detection],
    wheel_boxes: np.ndarray,
    wheel_scores: np.ndarray,
    max_per_vehicle: int = 6,
) -> None:
    """Associa cada roda detectada ao veículo a que ela pertence.

    Uma roda é candidata a um veículo quando o seu centro está na parte inferior
    da caixa do veículo, a sua base está abaixo de 40% da altura dele e o seu
    tamanho é compatível com o do veículo. Entre os candidatos, vence o veículo
    cuja base está mais próxima da base da roda, o que resolve sobreposições
    entre um veículo à frente e outro atrás.

    Args:
        vehicles: Veículos rastreados no frame; a lista ``wheels`` de cada um é preenchida.
        wheel_boxes: Array ``(N, 4)`` com as caixas das rodas em ``xyxy``.
        wheel_scores: Array ``(N,)`` com a confiança de cada roda.
        max_per_vehicle: Quantidade máxima de rodas mantidas por veículo.
    """
    if not vehicles or len(wheel_boxes) == 0:
        return

    for box, score in zip(wheel_boxes, wheel_scores):
        wx1, wy1, wx2, wy2 = box
        cx, cy = (wx1 + wx2) / 2, (wy1 + wy2) / 2
        ww, wh = wx2 - wx1, wy2 - wy1
        best, best_cost = None, np.inf
        for det in vehicles:
            x1, y1, x2, y2 = det.bbox
            vw, vh = x2 - x1, y2 - y1
            pad = 0.05 * vw
            if not (x1 - pad <= cx <= x2 + pad and y1 + 0.25 * vh <= cy <= y2 + 0.1 * vh):
                continue
            if wh > 0.75 * vh or ww > 0.6 * vw or wh < 0.08 * vh or wy2 < y1 + 0.4 * vh:
                continue
            cost = abs(y2 - wy2) / max(vh, 1.0)
            if cost < best_cost:
                best, best_cost = det, cost
        if best is not None:
            best.wheels.append(Wheel(tuple(map(float, box)), float(score)))

    for det in vehicles:
        if len(det.wheels) > max_per_vehicle:
            det.wheels.sort(key=lambda w: w.confidence, reverse=True)
            del det.wheels[max_per_vehicle:]
        det.wheels.sort(key=lambda w: w.bbox[0])


class VehicleDetector:
    def __init__(
        self,
        model_path: str,
        vehicle_classes: tuple[str, ...],
        wheel_class: str = "wheel",
        conf: float = 0.3,
        wheel_conf: float = 0.35,
        imgsz: int = 960,
        device: str | None = None,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        """Carrega o modelo YOLO e prepara o rastreador de veículos.

        Args:
            model_path: Caminho ou nome dos pesos YOLO.
            vehicle_classes: Nomes das classes tratadas como veículos.
            wheel_class: Nome da classe de roda; ignorada se o modelo não a tiver.
            conf: Confiança mínima para iniciar o rastreamento de um veículo.
            wheel_conf: Confiança mínima para aceitar uma roda.
            imgsz: Tamanho de entrada da rede.
            device: Dispositivo do PyTorch (``"cpu"``, ``"0"``...); ``None`` escolhe sozinho.
            tracker_cfg: Arquivo YAML do ByteTrack.

        Raises:
            ValueError: Se o modelo não tiver nenhuma das classes de veículo.
        """
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.names: dict[int, str] = self.model.names
        ids = {name: i for i, name in self.names.items()}
        self.vehicle_ids = [ids[n] for n in vehicle_classes if n in ids]
        if not self.vehicle_ids:
            raise ValueError(f"O modelo {model_path} não tem nenhuma das classes {vehicle_classes}")
        self.wheel_id = ids.get(wheel_class)
        self.conf = conf
        self.wheel_conf = wheel_conf
        self.imgsz = imgsz
        self.device = device
        self.tracker_cfg = tracker_cfg
        self.tracker = self._build_tracker()

    @property
    def detects_wheels(self) -> bool:
        """Indica se o modelo carregado tem a classe de roda."""
        return self.wheel_id is not None

    def _build_tracker(self):
        """Cria um ByteTrack a partir do YAML configurado, com os limiares de confiança ajustados.

        Returns:
            Instância de ``BYTETracker``.
        """
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(self.tracker_cfg)))
        default = float(getattr(cfg, "association_buffer", 0.0))
        per_class = dict(getattr(cfg, "class_buffers", None) or {})
        ids = {name: i for i, name in self.names.items()}
        self.class_buffers = {i: float(per_class.get(name, default)) for name, i in ids.items()}
        cfg.track_high_thresh = self.conf
        cfg.new_track_thresh = max(self.conf, cfg.new_track_thresh)
        return BYTETracker(cfg)

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Detecta veículos e rodas no frame e atualiza o rastreamento.

        O NMS é feito sem distinguir classes para que o mesmo veículo não saia
        como carro e caminhão ao mesmo tempo e vire dois tracks. O rastreador
        associa caixas ampliadas (``association_buffer`` e ``class_buffers`` no
        YAML): mais para motos, que andam quase o próprio tamanho entre dois
        frames, e menos para os demais, para não confundir veículos vizinhos.
        Ele só fornece o ID; a caixa usada é a detectada no frame, e não a
        prevista pelo filtro de Kalman, que fica atrasada em veículos rápidos.

        Args:
            frame: Imagem BGR.

        Returns:
            Veículos rastreados no frame, cada um com as suas rodas associadas.
        """
        classes = self.vehicle_ids + ([self.wheel_id] if self.detects_wheels else [])
        result = self.model.predict(
            frame,
            classes=classes,
            conf=min(0.1, self.conf),
            imgsz=self.imgsz,
            device=self.device,
            agnostic_nms=True,
            verbose=False,
        )[0]

        boxes = result.boxes.cpu().numpy()
        cls = boxes.cls.astype(int)
        is_wheel = cls == self.wheel_id if self.detects_wheels else np.zeros(len(cls), bool)

        candidates = boxes[~is_wheel]
        buffers = np.array([self.class_buffers.get(int(c), 0.0) for c in candidates.cls])
        tracker_input = TrackerInput.buffered(candidates.xyxy, candidates.conf, candidates.cls, buffers)
        tracks = self.tracker.update(tracker_input, frame)
        vehicles = []
        for t in tracks:
            i = int(t[7])
            class_id = int(candidates.cls[i])
            vehicles.append(
                Detection(
                    track_id=int(t[4]),
                    class_id=class_id,
                    class_name=self.names.get(class_id, str(class_id)),
                    confidence=float(candidates.conf[i]),
                    bbox=tuple(map(float, candidates.xyxy[i])),
                )
            )

        wheel_mask = is_wheel & (boxes.conf >= self.wheel_conf)
        assign_wheels(vehicles, boxes.xyxy[wheel_mask], boxes.conf[wheel_mask])
        return vehicles

    def reset_tracker(self) -> None:
        """Descarta todos os tracks e reinicia a numeração dos IDs."""
        self.tracker = self._build_tracker()
