"""Télécharge les 3 modèles pré-entraînés dans models/ (aucun entraînement nécessaire).

  - face_landmarker.task  (MediaPipe : 478 points, blendshapes, pose de la tête)
  - hand_landmarker.task  (MediaPipe : 21 points par main)
  - yolov8n.pt            (YOLOv8 COCO : cell phone, bottle, cup, wine glass)
"""
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
FILES = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}


def fetch(name, url):
    dest = MODELS / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[ok] {name} déjà présent")
        return
    print(f"Téléchargement de {name} ...")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:                                   # noqa: BLE001
        print(f"[ERREUR] {e}\n  Téléchargez à la main : {url}\n  puis placez le fichier dans {MODELS}")
        return
    print(f"[ok] {name} ({dest.stat().st_size / 1e6:.1f} Mo)")


def main():
    MODELS.mkdir(exist_ok=True)
    for n, u in FILES.items():
        fetch(n, u)
    w = sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt"
    if (MODELS / w).exists():
        print(f"[ok] {w} déjà présent")
        return
    try:
        from ultralytics import YOLO
        cwd = os.getcwd()
        os.chdir(MODELS)                                      # ultralytics télécharge dans le dossier courant
        try:
            YOLO(w)
        finally:
            os.chdir(cwd)
        print(f"[ok] {w} téléchargé dans models/")
    except Exception as e:                                   # noqa: BLE001
        print(f"[ERREUR] YOLO : {e}")


if __name__ == "__main__":
    main()
