"""Entraîne un détecteur de mains YOLOv8 sur le jeu converti par training/datasets/hands_on_wheel.py.

Test rapide, sur CPU :
    python training/train_hands_yolo.py --epochs 1 --fraction 0.02 --imgsz 320 --batch 4
Entraînement réel, sur GPU (Kaggle T4, ou un GPU local) :
    python training/train_hands_yolo.py --epochs 50 --device 0

Résultat : weights/hands_yolov8n.pt (utilisé par backend: yolo dans config/hands_off.yaml).
Nécessite : pip install ultralytics   (licence AGPL-3.0 : à vérifier avant tout partage public du code)
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/hands_yolo/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="modèle de départ (téléchargé automatiquement)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 pour le premier GPU, cpu pour le processeur")
    ap.add_argument("--fraction", type=float, default=1.0, help="part du jeu utilisée (test rapide)")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--project", default="runs/hands")
    ap.add_argument("--name", default="hands_yolov8n")
    ap.add_argument("--out", default="weights/hands_yolov8n.pt")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.is_file():
        raise SystemExit(f"{data} introuvable. Lancez d'abord : python -m training.datasets.hands_on_wheel "
                         "--root <dossier du jeu> --out data/hands_yolo")
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics n'est pas installé. Lancez : pip install ultralytics") from None

    model = YOLO(args.model)
    kwargs = {"data": str(data), "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
              "fraction": args.fraction, "patience": args.patience,
              "project": args.project, "name": args.name}
    if args.device:
        kwargs["device"] = args.device
    model.train(**kwargs)

    best = Path(model.trainer.best)
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    print(f"Poids copiés : {out}")

    if "test:" in data.read_text(encoding="utf-8"):     # évaluation finale sur des images jamais vues
        try:
            vkw = {"data": str(data), "split": "test", "imgsz": args.imgsz}
            if args.device:
                vkw["device"] = args.device
            m = YOLO(str(out)).val(**vkw).box
            result = {"precision": float(m.mp), "rappel": float(m.mr),
                      "mAP50": float(m.map50), "mAP50-95": float(m.map)}
            res_dir = ROOT / "evaluation" / "results"
            res_dir.mkdir(parents=True, exist_ok=True)
            (res_dir / "hands_yolo_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print("Évaluation sur le test :", json.dumps(result, indent=2))
        except Exception as exc:  # noqa: BLE001  (l'entraînement ne doit pas être perdu pour une évaluation ratée)
            print(f"[avertissement] évaluation impossible : {exc}")

    if args.export_onnx:
        YOLO(str(out)).export(format="onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
