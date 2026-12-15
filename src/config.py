from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# No executável gerado pelo PyInstaller, configs/, models/, data/ e .env ficam
# ao lado do .exe; rodando do código-fonte, na raiz do projeto.
if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).resolve().parent
else:
    ROOT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_VEHICLE_CLASSES = ("car", "motorcycle", "bus", "truck")
DEFAULT_TRACK_WIDTHS = {"car": 1.55, "truck": 2.0, "bus": 2.1, "motorcycle": 0.0}
DEFAULT_MODEL = "models/crosswalk_yolo.pt"
FALLBACK_MODEL = "yolo11n.pt"


def _load_dotenv(path: Path) -> None:
    """Carrega variáveis de um arquivo ``.env`` sem sobrescrever as já definidas.

    Args:
        path: Caminho do arquivo ``.env``.
    """
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def _env(name: str, default: str) -> str:
    """Lê a variável ``CCC_<name>`` do ambiente.

    Args:
        name: Nome da variável sem o prefixo ``CCC_``.
        default: Valor usado quando a variável não existe ou está vazia.

    Returns:
        Valor da variável ou ``default``.
    """
    value = os.getenv(f"CCC_{name}", "").strip()
    return value if value else default


def _resolve(path: str) -> str:
    """Converte um caminho relativo à raiz do projeto em absoluto.

    Args:
        path: Caminho absoluto ou relativo à raiz do projeto.

    Returns:
        Caminho absoluto como string.
    """
    p = Path(path)
    return str(p if p.is_absolute() else ROOT_DIR / p)


def _default_model() -> str:
    """Escolhe o modelo treinado para a faixa, se existir, ou o YOLO genérico."""
    return DEFAULT_MODEL if (ROOT_DIR / DEFAULT_MODEL).exists() else FALLBACK_MODEL


@dataclass(frozen=True)
class Settings:
    video_source: str
    model_path: str
    layout_path: Path
    conf: float
    wheel_conf: float
    imgsz: int
    device: str | None
    loop_video: bool
    tracker_cfg: str
    stationary_seconds: float
    vehicle_classes: tuple[str, ...] = field(default=DEFAULT_VEHICLE_CLASSES)
    wheel_class: str = "wheel"
    jpeg_quality: int = 80
    contact_lift: float = 0.08
    stationary_ratio: float = 0.2
    max_missing_frames: int = 30
    estimate_far_wheels: bool = True
    track_widths: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TRACK_WIDTHS))


def load_settings() -> Settings:
    """Monta as configurações a partir das variáveis ``CCC_*`` e do arquivo ``.env``.

    Returns:
        Configurações prontas para o pipeline.
    """
    _load_dotenv(ROOT_DIR / ".env")

    source = _env("VIDEO_SOURCE", "data/exemplo.mp4")
    if not source.isdigit() and "://" not in source:
        source = _resolve(source)

    model = _env("MODEL_PATH", _default_model())
    if (ROOT_DIR / model).exists():
        model = str(ROOT_DIR / model)

    return Settings(
        video_source=source,
        model_path=model,
        layout_path=Path(_resolve(_env("LAYOUT_PATH", "configs/crosswalk.json"))),
        conf=float(_env("CONF", "0.3")),
        wheel_conf=float(_env("WHEEL_CONF", "0.35")),
        imgsz=int(_env("IMGSZ", "960")),
        device=_env("DEVICE", "") or None,
        loop_video=_env("LOOP_VIDEO", "true").lower() in {"1", "true", "yes"},
        tracker_cfg=_resolve(_env("TRACKER", "configs/bytetrack.yaml")),
        stationary_seconds=float(_env("STATIONARY_SECONDS", "3")),
        estimate_far_wheels=_env("FAR_WHEELS", "true").lower() in {"1", "true", "yes"},
    )
