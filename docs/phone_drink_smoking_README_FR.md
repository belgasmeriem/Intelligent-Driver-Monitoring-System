# Téléphone, boisson et cigarette dans l'ADAS

Trois détections s'ajoutent à la caméra avant, sans toucher aux détections existantes (somnolence, tête, mains hors du volant).

| Détection | Paquet | Modèles |
|---|---|---|
| Téléphone (appel, en main), boisson | `src/dms_pd` | YOLOv8n COCO (`models/yolov8n.pt`) + MediaPipe visage / mains |
| Cigarette | `src/dms_cig` | YOLOv8s entraîné (`smoking_model/weights/best.pt`) + MediaPipe visage / mains |

Les paquets `dms_pd` et `dms_cig` sont ceux des projets d'origine. Le branchement est dans `driver_behaviors.py`
(un seul calcul MediaPipe par image, partagé par les deux modules) et quelques lignes dans `main.py`.

## Installation

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python download_models.py
```

Poids cigarette : copier `best.pt` dans `smoking_model/weights/`.
Si `import cv2` échoue après l'installation (conflit entre `opencv-python` et `opencv-contrib-python`) :
`pip uninstall -y opencv-python opencv-contrib-python` puis `pip install opencv-contrib-python`.

## Lancer

```
python main.py --camera 0 --rear-camera 1
python main.py --camera 0 --no-smoking
python main.py --camera 0 --no-phone-drink
python main.py --camera 0 --yolo-device 0
python main.py --camera 0 --smoking-weights chemin/best.pt
```

Si un modèle manque (poids cigarette, ultralytics, modèle MediaPipe), seule la détection concernée est coupée, avec un message au lancement.
Si un module plante en cours de route, il est coupé seul et le reste continue.

## Calibration

Au premier lancement : le module téléphone / boisson demande d'abord 3 s regard droit, puis tête baissée 3 s (détection du signe du pitch).
La calibration de la tête de l'ADAS démarre juste après. Le signe est enregistré dans `profiles/phone_drink.json` :
aux lancements suivants, seule l'étape regard droit reste (3 s, en même temps que la calibration de l'ADAS).
Touche `R` : recalibre les deux. Supprimer `profiles/phone_drink.json` pour refaire l'étape tête baissée.
Avec `--demo` ou une vidéo, l'étape tête baissée est sautée (signe par défaut).

## Alertes

| Situation | Niveau | Bandeau | Son | Cadre |
|---|---|---|---|---|
| Téléphone détecté (appel, en main, probable) | 1 (1 s) | `PHONE CALL` / `PHONE IN HAND` / `PHONE CALL (PROBABLE)` | `phone` (existant) | orange |
| Téléphone > 2 s | 2 | `PHONE CALL - HANG UP!` / `PHONE IN HAND - EYES ON THE ROAD!` | `phone_critical` (existant) | rouge pulsé |
| Gorgée confirmée | 1 | `DRINKING` (`REPEATED DRINKING` à 3 gorgées en 60 s) | `drink` | orange |
| Boisson > 6 s | 2 | `DRINKING - BOTH HANDS ON THE WHEEL!` | `drink_2` | rouge pulsé |
| Cigarette détectée | 1 | `CIGARETTE DETECTED` | `smoking` | orange |
| Cigarette : 3 bouffées en 60 s ou bouffée > 4 s | 2 | `SMOKING - PUT IT OUT!` | `smoking_2` | rouge pulsé |

Les seuils sont ceux des projets d'origine (`config/phone_drink.yaml`, `config/smoking.yaml`).

Règles d'affichage et de son, pour éviter les conflits avec l'existant :

- Les bandeaux utilisent la même échelle de gravité que les autres (deux bandeaux empilés au maximum). `NO CONTROL!` reste seul.
- `PHONE DISTRACTION` (tête baissée, yeux ouverts) est masqué tant qu'un téléphone est réellement détecté. `PHONE USE - EYES ON THE ROAD!` (tête baissée 3 s) garde la priorité sur le bandeau téléphone détecté.
- Un seul son joue à la fois : celui de plus haute priorité, entre l'alerte existante et les nouvelles.
- Une ligne d'état `PHONE | DRINK | SMOKE` est ajoutée en bas, entre le panneau des barres et le journal. Les boîtes de détection (téléphone, récipient, cigarette) sont dessinées sur l'image.
- Les événements sont ajoutés au journal `EVENTS` et au CSV de `--log`.

## Performance

MediaPipe visage et mains + YOLO s'ajoutent au calcul existant. Pour alléger : `--no-smoking`, `--yolo-device 0` (GPU),
`yolo.run_every_n` plus grand dans `config/phone_drink.yaml`, `smoking_yolo.full_every_s` dans `config/smoking.yaml`.

## Scripts des modules seuls

```
python scripts/phone_drink_demo.py
python scripts/smoking_demo.py
python scripts/phone_drink_record_clip.py --name p1_phone_01 --subject p1
python scripts/phone_drink_evaluate.py --videos videos --annotations videos/annotations.csv
```

## Tests

```
python -m pytest -q
```

`tests/phone_drink` : tests du module téléphone / boisson. `tests/behaviors` : branchement dans l'ADAS (alertes, sons, calibration, pannes).
