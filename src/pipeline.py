from __future__ import annotations

import logging
import threading
import time

import cv2

from .config import Settings
from .counter import CrosswalkCounter
from .detector import VehicleDetector
from .geometry import CrosswalkLayout
from .ground import FarWheelEstimator, GroundPlane
from .tracker import TrackManager
from .visualization import draw_frame

log = logging.getLogger(__name__)


class VideoPipeline:
    def __init__(self, settings: Settings) -> None:
        """Prepara o pipeline sem iniciar o processamento.

        Args:
            settings: Configurações carregadas por :func:`load_settings`.
        """
        self.settings = settings
        self.base_layout = CrosswalkLayout.load(settings.layout_path)
        self.layout = self.base_layout
        self.counter = CrosswalkCounter(self.layout, settings.contact_lift)
        self.far_wheels = self._make_far_wheels(self.layout)
        self.tracks = self._make_tracks(30.0)
        self.detector: VehicleDetector | None = None

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._frame_lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._frame_id = 0

        self.status = "idle"
        self.error: str | None = None
        self.fps = 0.0

    def _make_far_wheels(self, layout: CrosswalkLayout) -> FarWheelEstimator | None:
        """Cria o estimador das rodas do lado oposto à câmera para um layout.

        Args:
            layout: Layout na resolução do vídeo.

        Returns:
            Estimador, ou ``None`` se estiver desativado ou se as listras não
            permitirem calcular o plano do chão.
        """
        s = self.settings
        if not s.estimate_far_wheels:
            return None
        ground = GroundPlane.from_layout(layout)
        if ground is None:
            log.warning("Listras insuficientes para estimar as rodas do outro lado")
            return None
        return FarWheelEstimator(
            ground, s.track_widths, layout.stripe_pitch_m, len(layout.stripes), s.contact_lift
        )

    def _make_tracks(self, fps: float) -> TrackManager:
        """Cria o gerenciador de tracks com a janela de parada ajustada ao FPS do vídeo.

        Args:
            fps: Quadros por segundo da fonte de vídeo.

        Returns:
            Novo ``TrackManager``.
        """
        s = self.settings
        return TrackManager(
            s.max_missing_frames,
            stationary_frames=round(s.stationary_seconds * fps),
            stationary_ratio=s.stationary_ratio,
        )

    def start(self) -> None:
        """Inicia o processamento do vídeo em uma thread separada."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="video-pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Pede a parada da thread e aguarda até 5 segundos."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def reset_counts(self) -> None:
        """Zera as contagens sem interromper o vídeo."""
        self.counter.reset()

    def latest_jpeg(self) -> tuple[int, bytes | None]:
        """Último frame anotado.

        Returns:
            Par ``(id do frame, JPEG)``; o JPEG é ``None`` antes do primeiro frame.
        """
        with self._frame_lock:
            return self._frame_id, self._jpeg

    def stats(self) -> dict:
        """Estado do pipeline para a API.

        Returns:
            Dicionário com status, erro, FPS, veículos em movimento e parados e a fonte.
        """
        return {
            "status": self.status,
            "error": self.error,
            "fps": round(self.fps, 1),
            "active_tracks": self.tracks.active_count,
            "stationary_tracks": self.tracks.stationary_count,
            "wheel_model": bool(self.detector and self.detector.detects_wheels),
            "source": self.settings.video_source,
        }

    def _open_capture(self) -> cv2.VideoCapture:
        """Abre a fonte de vídeo configurada.

        Returns:
            Captura do OpenCV aberta.

        Raises:
            RuntimeError: Se a fonte não puder ser aberta.
        """
        src = self.settings.video_source
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {src}")
        return cap

    def _run(self) -> None:
        """Laço principal: lê, detecta, conta, anota e publica cada frame."""
        try:
            self.status = "loading_model"
            s = self.settings
            self.detector = VehicleDetector(
                s.model_path,
                s.vehicle_classes,
                s.wheel_class,
                s.conf,
                s.wheel_conf,
                s.imgsz,
                s.device,
                s.tracker_cfg,
            )
            cap = self._open_capture()
        except Exception as exc:  # noqa: BLE001
            log.exception("Falha ao iniciar pipeline")
            self.status, self.error = "error", str(exc)
            return

        is_file = not s.video_source.isdigit() and "://" not in s.video_source
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.tracks = self._make_tracks(src_fps)
        frame_interval = 1.0 / src_fps if is_file else 0.0
        self.status = "running"
        last_t = time.perf_counter()

        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if is_file and s.loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.counter.update([], list(self.tracks.tracks))
                        self.detector.reset_tracker()
                        self.tracks.reset()
                        continue
                    self.status = "finished"
                    break

                self._ensure_layout(frame.shape[1], frame.shape[0])

                detections = self.detector.track(frame)
                expired = self.tracks.update(detections)
                if self.far_wheels is not None:
                    self.far_wheels.apply(detections)
                self.counter.update(detections, expired)

                annotated = draw_frame(
                    frame,
                    self.layout,
                    detections,
                    self.tracks,
                    self.counter.snapshot(),
                    s.contact_lift,
                )
                ok, buf = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality]
                )
                if ok:
                    with self._frame_lock:
                        self._jpeg = buf.tobytes()
                        self._frame_id += 1

                now = time.perf_counter()
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - last_t, 1e-6))
                last_t = now

                sleep = frame_interval - (time.perf_counter() - t0)
                if sleep > 0:
                    time.sleep(sleep)
        except Exception as exc:  # noqa: BLE001
            log.exception("Erro no pipeline")
            self.status, self.error = "error", str(exc)
        finally:
            cap.release()

    def _ensure_layout(self, width: int, height: int) -> None:
        """Reescala o layout se a resolução do vídeo for diferente da calibrada.

        Args:
            width: Largura do frame.
            height: Altura do frame.
        """
        if self.layout.frame_size != (width, height):
            self.layout = self.base_layout.scaled_to(width, height)
            self.counter.set_layout(self.layout)
            self.far_wheels = self._make_far_wheels(self.layout)
