"""Jeu de données HandsOnSteeringWheel (images pos/, annotations VOC posVOC/) -> format YOLO.

    python -m training.datasets.hands_on_wheel --root data/HandsOnSteeringWheel --out data/hands_yolo

Une seule classe : hand. Le découpage se fait par groupe (début du nom de fichier, avant le premier
« _ »), pour qu'un même enregistrement ne se retrouve pas à la fois dans l'entraînement et le test.
Hypothèse non vérifiée : ce préfixe identifie bien un enregistrement. Le script affiche le nombre
de groupes pour que vous puissiez le contrôler.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
IMG_DIR_NAMES = ("pos", "JPEGImages")
XML_DIR_NAMES = ("posVOC", "Annotations")
CLASS_NAMES = ("hand",)


def find_dataset_dirs(root: str | Path, max_depth: int = 3) -> tuple[Path, Path]:
    """Cherche les dossiers d'images et d'annotations, même s'ils sont plus profonds (Kaggle)."""
    root = Path(root)
    found_img = found_xml = None
    for dirpath, dirnames, _ in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > max_depth:
            dirnames[:] = []
            continue
        for d in dirnames:
            if d in IMG_DIR_NAMES and found_img is None:
                found_img = Path(dirpath) / d
            if d in XML_DIR_NAMES and found_xml is None:
                found_xml = Path(dirpath) / d
    if not found_img or not found_xml:
        raise FileNotFoundError(
            f"Dossiers introuvables sous {root} : il faut {IMG_DIR_NAMES} et {XML_DIR_NAMES}.")
    return found_img, found_xml


def parse_voc(xml_path: str | Path) -> tuple[int, int, list[tuple[str, float, float, float, float]]]:
    """Renvoie (largeur, hauteur, [(nom, xmin, ymin, xmax, ymax), ...])."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append((obj.findtext("name", "").strip(),
                      float(bb.findtext("xmin")), float(bb.findtext("ymin")),
                      float(bb.findtext("xmax")), float(bb.findtext("ymax"))))
    return w, h, boxes


def to_yolo_lines(width: int, height: int, boxes) -> list[str]:
    """Lignes « classe x_centre y_centre largeur hauteur », normalisées entre 0 et 1."""
    lines = []
    for name, x1, y1, x2, y2 in boxes:
        if name not in CLASS_NAMES:
            continue
        x1, x2 = sorted((min(max(x1, 0), width), min(max(x2, 0), width)))
        y1, y2 = sorted((min(max(y1, 0), height), min(max(y2, 0), height)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue                                   # boîte dégénérée
        lines.append(f"{CLASS_NAMES.index(name)} {(x1 + x2) / 2 / width:.6f} "
                     f"{(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def group_id(stem: str) -> str:
    return stem.split("_")[0]


def split_by_group(stems: list[str], ratios=(0.7, 0.1, 0.2), seed: int = 42,
                   min_groups: int = 5) -> dict[str, list[str]]:
    """Répartit les images en train/val/test sans couper un groupe en deux."""
    names = ("train", "val", "test")
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for s in stems:
        groups.setdefault(group_id(s), []).append(s)
    out: dict[str, list[str]] = {n: [] for n in names}
    n_total = len(stems)
    if len(groups) < min_groups:
        print(f"[avertissement] seulement {len(groups)} groupes : découpage aléatoire par image "
              "(risque de fuite entre entraînement et test).")
        shuffled = sorted(stems)
        rng.shuffle(shuffled)
        a, b = int(ratios[0] * n_total), int((ratios[0] + ratios[1]) * n_total)
        out["train"], out["val"], out["test"] = shuffled[:a], shuffled[a:b], shuffled[b:]
        return out
    ids = sorted(groups)
    rng.shuffle(ids)
    targets = dict(zip(names, (r * n_total for r in ratios)))
    for gid in ids:                                    # on remplit le découpage le plus en retard
        name = max(names, key=lambda n: (targets[n] - len(out[n])) / max(targets[n], 1))
        out[name].extend(groups[gid])
    return out


def build(root: str | Path, out: str | Path, ratios=(0.7, 0.1, 0.2), seed: int = 42,
          limit: int = 0) -> dict:
    img_dir, xml_dir = find_dataset_dirs(root)
    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    pairs, skipped = {}, 0
    for xml in sorted(xml_dir.glob("*.xml")):
        if xml.stem not in images:
            skipped += 1
            continue
        try:
            w, h, boxes = parse_voc(xml)
        except (ET.ParseError, TypeError, ValueError):
            skipped += 1
            continue
        if w <= 0 or h <= 0:                           # taille absente du XML : on la lit dans l'image
            try:
                from PIL import Image
                with Image.open(images[xml.stem]) as im:
                    w, h = im.size
            except (ImportError, OSError):
                skipped += 1
                continue
        lines = to_yolo_lines(w, h, boxes)
        if lines:
            pairs[xml.stem] = lines
        else:
            skipped += 1
    if not pairs:
        raise SystemExit("Aucune paire image/annotation valide.")
    stems = sorted(pairs)
    if limit:
        random.Random(seed).shuffle(stems)
        stems = sorted(stems[:limit])
    splits = split_by_group(stems, ratios, seed)

    out = Path(out)
    for split, names in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for s in names:
            shutil.copy2(images[s], out / "images" / split / images[s].name)
            (out / "labels" / split / f"{s}.txt").write_text("\n".join(pairs[s]) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: hand\n", encoding="utf-8")
    stats = {"images": len(stems), "ignorees": skipped,
             "groupes": len({group_id(s) for s in stems}),
             **{k: len(v) for k, v in splits.items()}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="dossier contenant pos/ et posVOC/")
    ap.add_argument("--out", default="data/hands_yolo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="ne garder que N images (test rapide)")
    args = ap.parse_args()
    stats = build(args.root, args.out, seed=args.seed, limit=args.limit)
    print(json.dumps(stats, indent=2))
    print(f"Fichier de configuration YOLO : {Path(args.out) / 'data.yaml'}")


if __name__ == "__main__":
    main()
