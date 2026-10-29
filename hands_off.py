"""Point d'entrée unique du projet hands_off (aucune configuration de PYTHONPATH nécessaire).

    python hands_off.py start [--source N]    TOUT EN UN : modèle + démo (la caméra choisie est mémorisée)
    python hands_off.py check [--cameras]     vérifie l'environnement (versions, imports, modèle, caméras)
    python hands_off.py test                  lance les 28 tests
    python hands_off.py simulate [--out F]    simulation sans caméra (graphique dans reports/)
    python hands_off.py model                 télécharge (ou localise) le modèle de mains
    python hands_off.py demo --source 1       démo caméra ou vidéo (options : --calibrate, --no-dshow, --save, --mute)
    python hands_off.py calibrate --source 1  redessiner la zone du volant
    python hands_off.py cameras               teste les index de caméra 0 à 4
"""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
sys.dont_write_bytecode = True


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = sys.argv[1], sys.argv[2:]

    if cmd == "start":
        return start(rest)
    if cmd == "check":
        sys.argv = ["check"] + rest
        from tools.check import main as check_main
        return check_main()
    if cmd == "cameras":
        sys.argv = ["check", "--cameras"]
        from tools.check import main as check_main
        return check_main()
    if cmd == "test":
        import pytest
        return int(pytest.main(["-q", "-p", "no:cacheprovider", str(ROOT / "tests")] + rest))
    if cmd == "model":
        from dms.core.config import load
        from dms.perception.hands import ensure_model
        try:
            path = ensure_model(load("hands_off")["detection"]["mediapipe"]["model_path"])
        except RuntimeError as exc:
            print(f"[ERREUR] {exc}")
            return 1
        print(f"Modèle prêt : {path}")
        return 0
    if cmd in ("simulate", "demo", "calibrate"):
        script = "hands_off_simulate.py" if cmd == "simulate" else "hands_off_demo.py"
        sys.argv = [str(ROOT / "scripts" / script)] + rest + (["--calibrate"] if cmd == "calibrate" else [])
        runpy.run_path(sys.argv[0], run_name="__main__")
        return 0
    print(f"Commande inconnue : {cmd}\n{__doc__}")
    return 2


def start(rest: list[str]) -> int:
    """Lance la démo en une commande : vérifie le modèle, mémorise la caméra, démarre."""
    settings_file = ROOT / "profiles" / "settings.json"
    try:
        settings = json.loads(settings_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}

    if "--source" in rest:                                  # choix explicite : on le mémorise
        i = rest.index("--source")
        if i + 1 >= len(rest):
            print("[ERREUR] --source demande une valeur (numéro de caméra ou fichier vidéo).")
            return 2
        settings["source"] = rest[i + 1]
    else:
        if "source" not in settings:
            answer = input("Numéro de la caméra (0 = webcam du PC, 1 = Iriun en général) [0] : ").strip()
            settings["source"] = answer or "0"
        rest = ["--source", settings["source"]] + rest
    try:
        settings_file.parent.mkdir(parents=True, exist_ok=True)
        settings_file.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except OSError:
        pass
    print(f"Caméra/source : {settings['source']}  (pour changer : start.bat --source N)")

    from dms.core.config import load
    from dms.perception.hands import ensure_model
    try:
        ensure_model(load("hands_off")["detection"]["mediapipe"]["model_path"])
    except RuntimeError as exc:
        print(f"[ERREUR] {exc}")
        return 1
    sys.argv = [str(ROOT / "scripts" / "hands_off_demo.py")] + rest
    runpy.run_path(sys.argv[0], run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
