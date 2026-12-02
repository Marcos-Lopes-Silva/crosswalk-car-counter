from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def cache_mode(value: str) -> str | bool:
    """Converte a opção ``--cache`` no valor esperado pelo ultralytics.

    Args:
        value: ``"disk"``, ``"ram"`` ou ``"none"``.

    Returns:
        O próprio modo, ou ``False`` para desativar o cache.
    """
    return False if value == "none" else value


def train(args: argparse.Namespace):
    """Treina a partir dos pesos iniciais com os hiperparâmetros do projeto.

    Args:
        args: Argumentos da linha de comando.

    Returns:
        Modelo YOLO após o treino.
    """
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=cache_mode(args.cache),
        freeze=args.freeze or None,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        patience=15,
        close_mosaic=5,
        fliplr=0.5,
        scale=0.4,
        degrees=0.0,
        mosaic=1.0,
        plots=True,
    )
    return model


def resume(args: argparse.Namespace):
    """Continua um treino interrompido a partir do ``last.pt``.

    O ultralytics retoma com os argumentos gravados no checkpoint; o cache, os
    workers, o total de épocas e as camadas congeladas são atualizados antes,
    para permitir retomar com menos memória ou em menos tempo.

    Args:
        args: Argumentos da linha de comando.

    Returns:
        Modelo YOLO após o treino.
    """
    import torch
    from ultralytics import YOLO

    last = ROOT / "runs" / args.name / "weights" / "last.pt"
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    ckpt["train_args"]["cache"] = cache_mode(args.cache)
    ckpt["train_args"]["workers"] = args.workers
    ckpt["train_args"]["epochs"] = args.epochs
    ckpt["train_args"]["freeze"] = args.freeze or None
    torch.save(ckpt, last)

    model = YOLO(str(last))
    model.train(resume=True)
    return model


def main() -> None:
    """Treina o detector de veículos e rodas e copia o melhor peso para ``models/``."""
    ap = argparse.ArgumentParser(description="Treina o YOLO de veículos e rodas da faixa.")
    ap.add_argument("--data", default=str(ROOT / "datasets" / "crosswalk" / "data.yaml"))
    ap.add_argument("--model", default="yolo11n.pt", help="pesos iniciais (COCO)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="none", choices=["disk", "ram", "none"],
                    help="cache das imagens; 'ram' consome vários GB e 'disk' grava um .npy por imagem")
    ap.add_argument("--freeze", type=int, default=10,
                    help="camadas iniciais congeladas (o backbone do COCO); 0 treina tudo")
    ap.add_argument("--resume", action="store_true", help="continua o último treino de runs/<name>")
    ap.add_argument("--name", default="crosswalk")
    ap.add_argument("--out", default=str(ROOT / "models" / "crosswalk_yolo.pt"))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = resume(args) if args.resume else train(args)
    best = Path(model.trainer.best)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)

    metrics = YOLO(args.out).val(data=args.data, imgsz=args.imgsz, device=args.device, plots=False)
    for i, ap50 in zip(metrics.box.ap_class_index, metrics.box.ap50):
        print(f"{metrics.names[int(i)]:>12}: mAP50 = {ap50:.3f}")
    print(f"Modelo salvo em {args.out}")


if __name__ == "__main__":
    main()
