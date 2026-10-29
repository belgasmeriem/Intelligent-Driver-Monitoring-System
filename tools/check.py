"""Vérifie l'environnement du projet hands_off (rien n'est modifié).

    python hands_off.py check            # versions, imports, configuration, modèle de mains
    python hands_off.py check --cameras  # teste aussi les index de caméra 0 à 4
"""
from __future__ import annotations

import importlib
import sys

OK, KO, WARN = "[OK]", "[ERREUR]", "[A VOIR]"
problems = 0


def say(tag: str, msg: str) -> None:
    global problems
    if tag == KO:
        problems += 1
    print(f"{tag:9s} {msg}")


def version_of(name: str) -> str:
    mod = importlib.import_module(name)
    return getattr(mod, "__version__", "?")


def main() -> int:
    v = sys.version_info
    say(OK if (v.major, v.minor) in ((3, 10), (3, 11), (3, 12)) else KO, f"Python {v.major}.{v.minor}.{v.micro} (3.10 à 3.12 ; 3.11 recommandé)")

    for name in ("numpy", "cv2", "mediapipe", "yaml", "matplotlib", "pytest"):
        try:
            ver = version_of(name)
        except Exception as exc:  # noqa: BLE001
            say(KO, f"import {name} impossible : {exc}")
            continue
        if name == "numpy" and ver.startswith("2"):
            say(KO, f"numpy {ver} : il faut numpy < 2 (pip install \"numpy<2\")")
        elif name == "mediapipe" and not ver.startswith("0.10"):
            say(KO, f"mediapipe {ver} : il faut 0.10.21 (pip install mediapipe==0.10.21)")
        else:
            say(OK, f"{name} {ver}")

    try:
        from mediapipe.tasks.python import vision

        say(OK if hasattr(vision, "HandLandmarker") else KO, "API MediaPipe Tasks : HandLandmarker")
    except Exception as exc:  # noqa: BLE001
        say(KO, f"API MediaPipe Tasks indisponible : {exc}")

    for mod in ("dms.core.config", "dms.core.types", "dms.axes.registry", "dms.perception.hands",
                "dms.perception.hand_types", "dms.calibration.wheel_zone",
                "dms.events.distraction.hands_off.detector", "dms.events.distraction.hands_off.signals",
                "training.datasets.hands_on_wheel"):
        try:
            importlib.import_module(mod)
            say(OK, f"import {mod}")
        except Exception as exc:  # noqa: BLE001
            say(KO, f"import {mod} : {exc}  (lance les commandes depuis la racine du projet)")

    try:
        from dms.core.config import load
        from dms.perception.hands import resolve

        cfg = load("hands_off")
        say(OK, f"config/hands_off.yaml lu (détecteur : {cfg['detection']['backend']})")
        model = resolve(cfg["detection"]["mediapipe"]["model_path"])
        if model.is_file():
            say(OK, f"modèle de mains présent : {model}")
        else:
            say(WARN, f"modèle de mains absent : {model}\n          téléchargé au premier lancement (réseau requis), sinon à placer à la main (voir weights/LISEZ_MOI.txt)")
    except Exception as exc:  # noqa: BLE001
        say(KO, f"configuration : {exc}")

    if "--cameras" in sys.argv:
        import cv2

        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(i)
            ok = cap.isOpened() and cap.read()[0]
            cap.release()
            say(OK if ok else WARN, f"caméra {i} : {'image reçue' if ok else 'indisponible'}")

    print()
    print("Tout est prêt." if problems == 0 else f"{problems} problème(s) à corriger avant de continuer.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
