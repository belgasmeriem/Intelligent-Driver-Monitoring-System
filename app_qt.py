"""Point d'entrée de l'interface PySide6 du DMS.

    python app_qt.py                              # webcam avant 0 + caméra arrière 1 (config/cockpit.yaml)
    python app_qt.py --camera 0 --rear-camera 2   # autres numéros
    python app_qt.py --no-rear                    # sans caméra arrière
    python app_qt.py --demo                       # démo de 44 s SANS caméra (vraie détection scénarisée de main.py)
    python app_qt.py --fake                       # états factices, SANS rien (ni caméra, ni modèle) : pour l'interface seule
    python app_qt.py --fullscreen                 # plein écran (F11 pour basculer)

Les autres options de main.py (--video, --mute, --yolo-device, --no-phone-drink...) sont acceptées telles quelles.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))


def parse(argv=None):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--fake", action="store_true", help="états factices, sans caméra ni modèle")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--no-intro", action="store_true", help="démarrer directement sur la page Live")
    p.add_argument("--no-rear", action="store_true", help="pas de caméra arrière")
    p.add_argument("--config", default=None, help="fichier de réglages (défaut : config/cockpit.yaml)")
    p.add_argument("-h", "--help", action="store_true")
    own, rest = p.parse_known_args(argv)
    if own.help:
        print(__doc__)
        sys.exit(0)
    return own, rest


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    own, rest = parse(argv)

    from PySide6.QtWidgets import QApplication

    from cockpit import theme
    from cockpit.config import load as load_cfg
    from cockpit.main_window import MainWindow

    cfg = load_cfg(own.config)
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(theme.qss())

    if own.fake:
        from cockpit.demo_state import DemoStateService
        service = DemoStateService()
    else:
        import main as dms_main                              # main.py du projet : mêmes options en ligne de commande
        from cockpit.service import DetectionService
        args = dms_main.parse_args(rest)
        camera_explicit = "--camera" in rest
        if not camera_explicit and not args.video:
            args.camera = int(cfg["cameras"]["front"])
        if own.no_rear:
            args.rear_camera = None
        elif args.rear_camera is None and not args.rear_video and not args.demo:
            args.rear_camera = int(cfg["cameras"]["rear"])
        service = DetectionService(args, cfg, camera_explicit=camera_explicit)

    win = MainWindow(service, cfg, fullscreen=own.fullscreen, home=not own.no_intro)
    win.show()
    service.start()
    code = app.exec()
    service.stop()
    return code


if __name__ == "__main__":
    raise SystemExit(main())