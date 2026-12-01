from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def grab_frame(source: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if index:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Não foi possível ler um frame de {source}")
    return frame


def main() -> None:
    current: list[list[int]] = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "configs" / "crosswalk.json"))
    args = ap.parse_args()

    frame = grab_frame(args.source, args.frame)
    h, w = frame.shape[:2]
    polygons: list[list[list[int]]] = []
    win = "calibrar faixa"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        canvas = frame.copy()
        for i, poly in enumerate(polygons):
            if not poly:
                continue
            color = (0, 200, 255) if i == 0 else (214, 120, 42)
            cv2.polylines(canvas, [np.array(poly, np.int32)], True, color, 2)
            if i > 0:
                cx, cy = np.array(poly).mean(axis=0).astype(int)
                cv2.putText(canvas, f"L{i}", (cx - 10, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        for p in current:
            cv2.circle(canvas, tuple(p), 4, (0, 0, 255), -1)
        if len(current) > 1:
            cv2.polylines(canvas, [np.array(current, np.int32)], False, (0, 0, 255), 1)

        step = "FAIXA INTEIRA" if not polygons else f"LISTRA L{len(polygons)}"
        cv2.putText(canvas, f"Desenhando: {step} | ENTER fecha | z desfaz | s salva | q sai",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key in (13, ord("n")):
            if current and len(current) < 3:
                print("Um polígono precisa de pelo menos 3 pontos.")
                continue
            if not current and polygons:
                continue
            polygons.append(current.copy())
            current.clear()
        elif key == ord("z") and current:
            current.pop()
        elif key == ord("s"):
            if len(polygons) < 2:
                print("Desenhe ao menos uma listra antes de salvar.")
                continue
            data = {
                "frame_size": [w, h],
                "crosswalk": polygons[0] or None,
                "stripes": [{"id": i, "polygon": p} for i, p in enumerate(polygons[1:], start=1)],
            }
            Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"Layout salvo em {args.out} ({len(polygons) - 1} listras)")
            break
        elif key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
