from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import Detection, assign_wheels

COCO_TO_DATASET = {2: 0, 3: 1, 5: 2, 7: 3}
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_TRUCK = 7
COCO_BUS = 5
COCO_RARE = {3, 5, 7}
DATASET_NAMES = ["car", "motorcycle", "bus", "truck", "wheel"]
OVERSAMPLE_RARE = 4
OVERSAMPLE_MOTORCYCLE = 2
WHEEL_PROMPTS = [["a photo of a wheel", "a photo of a car wheel", "a photo of a tire"]]


def box_iou(a, b) -> float:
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
    return inter / union if union else 0.0


def video_key(path: str) -> str:
    """Prefixo usado nos arquivos do dataset que vêm de um vídeo.

    Args:
        path: Caminho do vídeo.

    Returns:
        Nome do arquivo sem extensão, só com letras, números, ``-`` e ``_``.
    """
    return re.sub(r"[^A-Za-z0-9_-]+", "-", Path(path).stem)


def scan_video(video: str, model_path: str, every: int, imgsz: int) -> dict[int, list]:
    """Passa um detector rápido pelo vídeo para descobrir onde há veículos.

    Args:
        video: Caminho do vídeo.
        model_path: Pesos YOLO treinados no COCO.
        every: Intervalo, em frames, entre as amostras.
        imgsz: Tamanho de entrada da rede.

    Returns:
        Dicionário ``frame -> [[classe, x1, y1, x2, y2, conf], ...]``.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    found: dict[int, list] = {}
    for i in range(total):
        if i % every:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, conf=0.25, classes=list(COCO_TO_DATASET), verbose=False)[0]
        found[i] = [
            [c, *b, s]
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())
        ]
        if len(found) % 200 == 0:
            print(f"varredura: frame {i}/{total}", flush=True)
    cap.release()
    return found


def select_frames(scan: dict[int, list], target: int, every: int, val_fraction: float, seed: int) -> dict[int, str]:
    """Escolhe os frames que vão para o dataset.

    Prioriza frames com veículos em movimento (caixas que não aparecem no mesmo
    lugar em nenhuma das duas amostras anteriores). Os ônibus, muito raros, entram
    primeiro; depois até 40% da cota vai para frames com moto, ônibus ou caminhão. Os candidatos são sorteados para
    cobrir o vídeo inteiro, com um espaçamento mínimo entre frames para evitar
    quase duplicatas, e a validação fica com o trecho final do vídeo.

    Args:
        scan: Resultado de :func:`scan_video`.
        target: Quantidade aproximada de frames desejada.
        every: Intervalo usado na varredura.
        val_fraction: Fração final do vídeo reservada para validação.
        seed: Semente do sorteio.

    Returns:
        Dicionário ``frame -> "train" | "val"``.
    """
    moving: dict[int, list] = {}
    history: list[list] = [[], []]
    for i in sorted(scan):
        boxes = [b for b in scan[i] if b[5] >= 0.35]
        seen = history[0] + history[1]
        moving[i] = [
            b for b in boxes
            if b[4] - b[2] > 50 and not any(box_iou(b[1:5], p[1:5]) > 0.6 for p in seen)
        ]
        history = [history[1], boxes]

    val_start = int(max(scan) * (1 - val_fraction))
    selected: dict[int, str] = {}

    def take(candidates: list[int], spacing: int, limit: int) -> None:
        for i in candidates:
            if limit <= 0:
                return
            if any(abs(i - j) < spacing * every for j in selected):
                continue
            selected[i] = "val" if i >= val_start else "train"
            limit -= 1

    rng = random.Random(seed)
    buses = [i for i, boxes in scan.items() if any(b[0] == COCO_BUS and b[5] >= 0.4 for b in boxes)]
    take(buses, 1, target // 10)
    rare = [i for i, m in moving.items() if any(b[0] in COCO_RARE for b in m)]
    rng.shuffle(rare)
    take(rare, 1, int(target * 0.4))
    common = [i for i, m in moving.items() if m and i not in selected]
    rng.shuffle(common)
    background = max(1, target // 20)
    take(common, 2, target - len(selected) - background)
    empty = [i for i, m in moving.items() if not m]
    rng.shuffle(empty)
    take(empty, 10, background)
    return dict(sorted(selected.items()))


class Teacher:
    def __init__(self, vehicle_model: str, owl_model: str) -> None:
        """Carrega os modelos usados para gerar os rótulos automaticamente.

        Args:
            vehicle_model: Pesos YOLO grandes treinados no COCO, usados para os veículos.
            owl_model: Nome do OWLv2 no Hugging Face, usado para as rodas.
        """
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        from ultralytics import YOLO

        self.torch = torch
        self.vehicles = YOLO(vehicle_model)
        self.processor = Owlv2Processor.from_pretrained(owl_model)
        self.owl = Owlv2ForObjectDetection.from_pretrained(owl_model).eval()

    def vehicles_in(self, frame: np.ndarray) -> list[list[float]]:
        """Detecta veículos e bicicletas no frame.

        Args:
            frame: Imagem BGR.

        Returns:
            Lista de ``[classe COCO, x1, y1, x2, y2, conf]``.
        """
        r = self.vehicles.predict(
            frame, imgsz=1280, conf=0.2, classes=[COCO_BICYCLE, *COCO_TO_DATASET],
            agnostic_nms=True, verbose=False,
        )[0]
        return [
            [c, *b, s]
            for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())
        ]

    def wheels_in(self, frame: np.ndarray, width: int = 1280) -> list[list[float]]:
        """Detecta rodas no frame com o OWLv2.

        Args:
            frame: Imagem BGR.
            width: Largura para a qual o frame é reduzido antes da inferência.

        Returns:
            Lista de ``[x1, y1, x2, y2, conf]`` nas coordenadas do frame original.
        """
        import torchvision
        from PIL import Image

        h, w = frame.shape[:2]
        scale = w / width
        small = cv2.resize(frame, (width, round(h / scale)))
        image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        inputs = self.processor(text=WHEEL_PROMPTS, images=image, return_tensors="pt")
        with self.torch.no_grad():
            outputs = self.owl(**inputs)
        side = max(image.size)
        res = self.processor.post_process_grounded_object_detection(
            outputs, threshold=0.08, target_sizes=self.torch.tensor([[side, side]])
        )[0]
        keep = torchvision.ops.nms(res["boxes"], res["scores"], 0.5)
        return [
            [*(v * scale for v in b), s]
            for b, s in zip(res["boxes"][keep].tolist(), res["scores"][keep].tolist())
        ]


class CarHeightModel:
    def __init__(self, coef: np.ndarray) -> None:
        """Modelo da altura esperada de um carro em cada posição da imagem.

        Args:
            coef: Coeficientes da regressão do log da altura sobre a posição.
        """
        self.coef = coef

    @staticmethod
    def _features(box, width: int, height: int) -> np.ndarray:
        """Termos da regressão para uma caixa.

        Args:
            box: Caixa ``xyxy`` em pixels.
            width: Largura do frame.
            height: Altura do frame.

        Returns:
            Vetor com termo constante, posição e termos quadráticos.
        """
        cx = (box[0] + box[2]) / 2 / width
        by = box[3] / height
        return np.array([1.0, cx, by, cx * by, cx * cx, by * by])

    @classmethod
    def fit(cls, raws: list[dict], min_conf: float = 0.6) -> "CarHeightModel | None":
        """Ajusta o modelo com os carros detectados pelo professor.

        Caixas cortadas pela borda do frame são ignoradas, pois a altura delas não
        representa o veículo inteiro.

        Args:
            raws: Saídas brutas dos professores, cada uma com ``size`` e ``vehicles``.
            min_conf: Confiança mínima dos carros usados no ajuste.

        Returns:
            Modelo ajustado, ou ``None`` se houver poucos carros.
        """
        xs, ys = [], []
        for raw in raws:
            w, h = raw["size"]
            for c, x1, y1, x2, y2, conf in raw["vehicles"]:
                inside = x1 > 5 and y1 > 5 and x2 < w - 5 and y2 < h - 5
                if c == COCO_CAR and conf >= min_conf and inside:
                    xs.append(cls._features((x1, y1, x2, y2), w, h))
                    ys.append(np.log(y2 - y1))
        if len(ys) < 30:
            return None
        coef, *_ = np.linalg.lstsq(np.array(xs), np.array(ys), rcond=None)
        return cls(coef)

    def ratio(self, box, width: int, height: int) -> float:
        """Altura da caixa dividida pela altura esperada de um carro na mesma posição.

        Args:
            box: Caixa ``xyxy`` em pixels.
            width: Largura do frame.
            height: Altura do frame.

        Returns:
            Razão entre a altura real e a esperada.
        """
        expected = float(np.exp(self._features(box, width, height) @ self.coef))
        return (box[3] - box[1]) / expected


def to_yolo_lines(
    vehicles: list,
    wheels: list,
    width: int,
    height: int,
    vehicle_conf: float,
    wheel_conf: float,
    max_wheel_ratio: float = 1.1,
    car_model: CarHeightModel | None = None,
    truck_ratio: float = 1.55,
) -> list[str]:
    """Converte as detecções dos professores em linhas de rótulo YOLO.

    Uma roda só é mantida quando pertence a algum veículo ou bicicleta, segundo
    as mesmas regras de associação usadas em tempo de execução, e quando a sua
    proporção é plausível.

    O COCO chama picapes e furgões de ``truck``. Com ``car_model``, um ``truck``
    com menos de ``truck_ratio`` vezes a altura esperada de um carro naquela
    posição é rotulado como ``car``, deixando ``truck`` para caminhões de fato.

    Args:
        vehicles: Saída de :meth:`Teacher.vehicles_in`.
        wheels: Saída de :meth:`Teacher.wheels_in`.
        width: Largura do frame.
        height: Altura do frame.
        vehicle_conf: Confiança mínima para manter um veículo.
        wheel_conf: Confiança mínima para manter uma roda.
        max_wheel_ratio: Proporção largura/altura máxima de uma roda; caixas mais
            largas costumam ser para-choques ou sombras.
        car_model: Modelo de altura dos carros usado para separar caminhões de picapes.
        truck_ratio: Razão de altura mínima para manter um ``truck``.

    Returns:
        Linhas ``classe cx cy w h`` normalizadas.
    """
    hosts = [
        Detection(n, int(v[0]), "", float(v[5]), tuple(v[1:5]))
        for n, v in enumerate(vehicles)
        if v[5] >= vehicle_conf
    ]
    plausible = [
        w for w in wheels
        if w[4] >= wheel_conf and 0.25 <= (w[2] - w[0]) / max(w[3] - w[1], 1.0) <= max_wheel_ratio
    ]
    assign_wheels(hosts, np.array([w[:4] for w in plausible]).reshape(-1, 4), np.array([w[4] for w in plausible]))

    boxes = []
    for d in hosts:
        if d.class_id not in COCO_TO_DATASET:
            continue
        coco_class = d.class_id
        if coco_class == COCO_TRUCK and car_model and car_model.ratio(d.bbox, width, height) < truck_ratio:
            coco_class = COCO_CAR
        boxes.append((COCO_TO_DATASET[coco_class], *d.bbox))
    boxes += [(4, *wheel.bbox) for d in hosts for wheel in d.wheels]

    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, x2 = max(0.0, x1), min(float(width), x2)
        y1, y2 = max(0.0, y1), min(float(height), y2)
        lines.append(
            f"{c} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return lines


def write_lines(path: Path, lines: list[str]) -> None:
    """Grava um arquivo de texto com uma entrada por linha.

    Args:
        path: Arquivo de destino.
        lines: Linhas a gravar, sem a quebra de linha.
    """
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_dataset_yaml(out: Path) -> None:
    """Grava a lista de treino e o ``data.yaml`` do dataset para o ultralytics.

    Imagens com ônibus ou caminhão entram 4 vezes na lista de treino e imagens
    com moto entram 2 vezes, para compensar a raridade dessas classes no vídeo.

    Args:
        out: Pasta raiz do dataset.
    """
    entries = []
    for image_file in sorted((out / "train" / "images").glob("*.jpg")):
        label_file = out / "train" / "labels" / f"{image_file.stem}.txt"
        lines = label_file.read_text().splitlines() if label_file.exists() else []
        classes = {line.split()[0] for line in lines}
        if classes & {"2", "3"}:
            repeat = OVERSAMPLE_RARE
        elif "1" in classes:
            repeat = OVERSAMPLE_MOTORCYCLE
        else:
            repeat = 1
        entries += [image_file.resolve().as_posix()] * repeat
    write_lines(out / "train.txt", entries)

    yaml_lines = [
        f"path: {out.resolve().as_posix()}",
        "train: train.txt",
        "val: val/images",
        "names:",
        *(f"  {i}: {n}" for i, n in enumerate(DATASET_NAMES)),
    ]
    write_lines(out / "data.yaml", yaml_lines)


def relabel(
    out: Path, vehicle_conf: float, wheel_conf: float, max_wheel_ratio: float, truck_ratio: float
) -> None:
    """Gera os rótulos de todas as imagens do dataset a partir do cache dos professores.

    Também é usada sozinha (``--relabel``) para testar outros limiares sem rodar
    os modelos de novo.

    Args:
        out: Pasta raiz do dataset.
        vehicle_conf: Confiança mínima para manter um veículo.
        wheel_conf: Confiança mínima para manter uma roda.
        max_wheel_ratio: Proporção largura/altura máxima de uma roda.
        truck_ratio: Razão de altura mínima para manter um ``truck``; 0 desativa a regra.
    """
    cache = out / "cache"
    items = []
    for image_file in sorted(out.glob("*/images/*.jpg")):
        raw_file = cache / f"{image_file.stem}.json"
        if not raw_file.exists():
            continue
        raw = json.loads(raw_file.read_text())
        raw.setdefault("size", list(cv2.imread(str(image_file)).shape[1::-1]))
        items.append((image_file, raw))

    car_model = CarHeightModel.fit([raw for _, raw in items]) if truck_ratio > 0 else None
    for image_file, raw in items:
        w, h = raw["size"]
        lines = to_yolo_lines(
            raw["vehicles"], raw["wheels"], w, h, vehicle_conf, wheel_conf, max_wheel_ratio,
            car_model, truck_ratio,
        )
        label_file = image_file.parent.parent / "labels" / f"{image_file.stem}.txt"
        label_file.parent.mkdir(parents=True, exist_ok=True)
        write_lines(label_file, lines)
    print(f"{len(items)} imagens rotuladas")


def label_video(source: str, key: str, selected: dict[int, str], teacher: Teacher, out: Path) -> None:
    """Extrai os frames escolhidos de um vídeo e guarda as detecções dos professores.

    Frames que já têm imagem e cache são pulados, o que permite continuar uma
    geração interrompida.

    Args:
        source: Caminho do vídeo.
        key: Prefixo dos arquivos desse vídeo, de :func:`video_key`.
        selected: Saída de :func:`select_frames`.
        teacher: Modelos que geram os rótulos.
        out: Pasta raiz do dataset.
    """
    cache = out / "cache"
    cap = cv2.VideoCapture(source)
    position = 0
    for n, (i, split) in enumerate(selected.items(), start=1):
        name = f"{key}_{i:06d}"
        raw_file = cache / f"{name}.json"
        image_file = out / split / "images" / f"{name}.jpg"
        if raw_file.exists() and image_file.exists():
            continue
        while position < i:
            cap.grab()
            position += 1
        ok, frame = cap.read()
        position += 1
        if not ok:
            break

        if not raw_file.exists():
            h, w = frame.shape[:2]
            raw = {
                "size": [w, h],
                "vehicles": teacher.vehicles_in(frame),
                "wheels": teacher.wheels_in(frame),
            }
            raw_file.write_text(json.dumps(raw))
        image_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{key} [{n}/{len(selected)}] frame {i}", flush=True)
    cap.release()


def main() -> None:
    """Gera um dataset rotulado de veículos e rodas a partir de vídeos da câmera."""
    ap = argparse.ArgumentParser(description="Gera um dataset de veículos e rodas a partir de vídeos.")
    ap.add_argument("--source", nargs="+", help="um ou mais vídeos da câmera")
    ap.add_argument("--out", default=str(ROOT / "datasets" / "crosswalk"))
    ap.add_argument("--frames", type=int, default=550, help="quantidade aproximada de frames por vídeo")
    ap.add_argument("--every", type=int, default=7, help="intervalo de frames da varredura")
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--scan-model", default="yolo11s.pt")
    ap.add_argument("--vehicle-model", default="yolo11x.pt")
    ap.add_argument("--owl-model", default="google/owlv2-base-patch16-ensemble")
    ap.add_argument("--vehicle-conf", type=float, default=0.35)
    ap.add_argument("--wheel-conf", type=float, default=0.18)
    ap.add_argument("--max-wheel-ratio", type=float, default=1.1)
    ap.add_argument("--truck-ratio", type=float, default=1.55, help="0 mantém os caminhões do COCO")
    ap.add_argument("--relabel", action="store_true", help="só gera os rótulos de novo a partir do cache")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    if args.relabel:
        relabel(out, args.vehicle_conf, args.wheel_conf, args.max_wheel_ratio, args.truck_ratio)
        write_dataset_yaml(out)
        return
    if not args.source:
        ap.error("--source é obrigatório para gerar o dataset")

    teacher = None
    for source in args.source:
        key = video_key(source)
        scan_file = cache / f"scan_{key}.json"
        if scan_file.exists():
            scan = {int(k): v for k, v in json.loads(scan_file.read_text()).items()}
        else:
            scan = scan_video(source, args.scan_model, args.every, 960)
            scan_file.write_text(json.dumps(scan))

        selected = select_frames(scan, args.frames, args.every, args.val_fraction, args.seed)
        print(f"{key}: {len(selected)} frames selecionados", flush=True)
        if teacher is None:
            teacher = Teacher(args.vehicle_model, args.owl_model)
        label_video(source, key, selected, teacher, out)

    relabel(out, args.vehicle_conf, args.wheel_conf, args.max_wheel_ratio, args.truck_ratio)
    write_dataset_yaml(out)
    print(f"Dataset pronto em {out}")


if __name__ == "__main__":
    main()
