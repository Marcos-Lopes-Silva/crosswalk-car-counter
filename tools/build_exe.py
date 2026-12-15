"""Gera o executável do Windows com o PyInstaller.

Uso (com o .venv ativo e ``pip install pyinstaller``):
    python tools/build_exe.py

Saída em ``dist/CrosswalkCarCounter/``. Configs, modelos e ``.env`` são
copiados para o lado do ``.exe`` e podem ser editados sem recompilar.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent
NAME = "CrosswalkCarCounter"
OUT = ROOT / "dist" / NAME


def _torchvision_binaries() -> list[str]:
    """Extensões nativas do torchvision (``_C_stable.pyd`` etc.).

    O hook padrão do PyInstaller não as encontra nas versões novas, e sem elas
    a detecção falha com ``operator torchvision::nms does not exist``.
    """
    import torchvision

    pkg = Path(torchvision.__file__).parent
    args: list[str] = []
    for f in [*pkg.glob("*.pyd"), *pkg.glob("*.dll")]:
        args += ["--add-binary", f"{f};torchvision"]
    return args


def build() -> None:
    PyInstaller.__main__.run([
        *_torchvision_binaries(),
        # usado só pelas ferramentas de treino, não pelo servidor
        "--exclude-module", "transformers",
        str(ROOT / "run.py"),
        "--name", NAME,
        "--onedir",
        "--noconfirm",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(ROOT / "build"),
        "--specpath", str(ROOT / "build"),
        "--add-data", f"{ROOT / 'src' / 'static'};src/static",
        "--collect-data", "ultralytics",
        "--collect-submodules", "uvicorn",
        "--hidden-import", "src.main",
    ])


def copy_runtime_files() -> None:
    shutil.copytree(ROOT / "configs", OUT / "configs", dirs_exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    for model in ("crosswalk_yolo.pt",):
        src = ROOT / "models" / model
        if src.exists():
            shutil.copy2(src, OUT / "models" / model)
    if (ROOT / "yolo11n.pt").exists():
        shutil.copy2(ROOT / "yolo11n.pt", OUT / "yolo11n.pt")
    shutil.copy2(ROOT / ".env.example", OUT / ".env.example")
    if (ROOT / ".env").exists():
        shutil.copy2(ROOT / ".env", OUT / ".env")


if __name__ == "__main__":
    build()
    copy_runtime_files()
    print(f"\nExecutável pronto em {OUT / (NAME + '.exe')}")
