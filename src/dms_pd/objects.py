"""Détection d'objets : YOLOv8 pré-entraîné COCO (téléphone, bouteille, verre, gobelet).

Aucun entraînement : les classes 'cell phone', 'bottle', 'cup', 'wine glass' existent dans COCO.
"""
from dataclasses import dataclass

# classe COCO -> (type interne)
COCO_CLASSES = {
    "cell phone": "phone",
    "bottle": "container",
    "cup": "container",
    "wine glass": "container",
}
CONF_KEY = {"cell phone": "phone", "bottle": "bottle", "cup": "cup", "wine glass": "wine glass"}


@dataclass
class Detection:
    kind: str        # 'phone' ou 'container'
    label: str       # nom COCO
    conf: float
    box: tuple       # (x1, y1, x2, y2) en pixels


class ObjectDetector:
    def __init__(self, cfg):
        from ultralytics import YOLO          # import tardif : les tests n'en ont pas besoin
        from .config import ROOT
        self.cfg = cfg
        w = cfg["weights"]
        local = ROOT / "models" / w          # poids téléchargés par download_models.py
        self.model = YOLO(str(local) if local.exists() else w)
        names = self.model.names
        self.class_ids = [i for i, n in names.items() if n in COCO_CLASSES]
        missing = set(COCO_CLASSES) - {names[i] for i in self.class_ids}
        if missing:
            raise RuntimeError(f"Le modèle {cfg['weights']} n'a pas les classes COCO : {missing}. "
                               "Utilisez un modèle COCO (yolov8n.pt, yolov8s.pt, yolo11n.pt...).")
        self.container_ids = [i for i in self.class_ids if COCO_CLASSES[names[i]] == "container"]
        self.min_conf = min(cfg["conf"].values())
        self.roi_enabled = bool(cfg.get("roi_enabled", True))
        self.every_n = max(1, int(cfg["run_every_n"]))

    def should_run(self, frame_idx, hands_present=True, active=False):
        if frame_idx % self.every_n != 0:
            return False
        if self.cfg.get("trigger_on_hands") and not hands_present and not active:
            return False
        return True

    def detect(self, frame_bgr):
        res = self.model.predict(frame_bgr, imgsz=self.cfg["imgsz"], conf=self.min_conf,
                                 classes=self.class_ids, device=self.cfg["device"],
                                 verbose=False)[0]
        out = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)
        for b, c, k in zip(xyxy, conf, cls):
            label = self.model.names[int(k)]
            if label not in COCO_CLASSES:
                continue
            if float(c) < self.cfg["conf"][CONF_KEY[label]]:
                continue
            out.append(Detection(COCO_CLASSES[label], label, float(c), tuple(float(v) for v in b)))
        return out

    def detect_roi(self, frame_bgr, center, half):
        """Passe dédiée autour de la bouche : seuil bas (la position filtre), récipients seulement.
        Les boîtes sont ramenées dans le repère de l'image entière."""
        h, w = frame_bgr.shape[:2]
        x1, y1 = int(max(0, center[0] - half)), int(max(0, center[1] - half))
        x2, y2 = int(min(w, center[0] + half)), int(min(h, center[1] + half))
        if x2 - x1 < 48 or y2 - y1 < 48:
            return []
        crop = frame_bgr[y1:y2, x1:x2]
        res = self.model.predict(crop, imgsz=int(self.cfg.get("roi_imgsz", 480)),
                                 conf=float(self.cfg.get("roi_conf", 0.15)),
                                 classes=self.container_ids, device=self.cfg["device"], verbose=False)[0]
        out = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                           res.boxes.cls.cpu().numpy().astype(int)):
            out.append(Detection("container", self.model.names[int(k)], float(c),
                                 (float(b[0]) + x1, float(b[1]) + y1, float(b[2]) + x1, float(b[3]) + y1)))
        return out
