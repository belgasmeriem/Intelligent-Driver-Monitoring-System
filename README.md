# 🚗 Advanced Driver Monitoring System (ADAS) — caméra avant + caméra arrière

Surveillance du conducteur en temps réel (MediaPipe + OpenCV) : somnolence, micro-sommeil, bâillements, regard, **et maintenant la posture de la tête** (head drop, head nodding), avec des alertes visuelles et sonores dans le même style que le projet d'origine.


## Deux caméras : avant (grande) et arrière (petite)

| Caméra | Rôle | Affichage |
|---|---|---|
| **Avant** (`--camera`) | visage, yeux, bâillements, regard, posture de la tête (head drop, nodding, téléphone / endormissement) | **toute la fenêtre** |
| **Arrière** (`--rear-camera`) | volant et mains : détection « mains hors du volant » (projet hands_off, inchangé) | **petite incrustation** à gauche, sous le panneau d'état (≈ 6 % de la fenêtre) |

Les deux caméras sont lues séparément : la caméra arrière tourne dans son propre thread, donc elle ne ralentit pas la caméra avant. Si elle est débranchée en route, l'incrustation affiche `REAR CAM LOST`, **aucune fausse alerte « mains hors du volant »** n'est émise et la surveillance avant continue.

La caméra arrière n'est **pas** inversée en miroir (la zone du volant est dessinée sur l'image telle que la caméra la voit).

### Lancer

```powershell
.\venv\Scripts\python.exe main.py --camera 0 --rear-camera 1     # avant = 0, arrière = 1 (ex. Iriun)
.\venv\Scripts\python.exe main.py --camera 1 --rear-camera 2     # autres numéros
.\venv\Scripts\python.exe main.py --camera 0                     # sans caméra arrière : mains hors du volant désactivé
.\venv\Scripts\python.exe main.py --demo                         # TOUT en démo, sans caméra (voir ci-dessous)
.\venv\Scripts\python.exe hands_off.py cameras                   # trouve les numéros de caméra disponibles
```

**Première fois avec la caméra arrière :** une fenêtre « Zone du volant » s'ouvre sur l'image de la caméra arrière. Clique les points du contour du volant dans l'ordre (clic gauche = ajouter, clic droit ou Retour = annuler, `o` = réordonner, Entrée = valider). La zone est mémorisée dans `profiles/wheel_zone.json`. Pour la redessiner : touche `C` en marche, ou `--calibrate-wheel`.

**Modèle de mains :** `weights/hand_landmarker.task` est téléchargé automatiquement au premier lancement avec caméra arrière. Si le réseau échoue : `python hands_off.py model`, ou voir `weights/LISEZ_MOI.txt` (téléchargement manuel). Sans le modèle, le programme continue **sans** la détection des mains (message dans l'incrustation).

### Réglage de la taille et de l'affichage (touches)

| Touche | Effet |
|---|---|
| `+` / `-` | agrandit / réduit la caméra arrière (12 % à 45 % de la largeur, plafonné par la place libre) |
| `V` | cache / montre la caméra arrière |
| `C` | redessine la zone du volant |
| `R` | recalibre la position neutre de la tête |
| `M` | son on / off |
| `ESC` / `Q` | quitter |

Taille de départ : `--rear-size 0.25` (part de la largeur de la fenêtre). La caméra avant garde toujours toute la fenêtre.

### Alertes « mains hors du volant » (même style que les autres)

| Niveau | Déclenchement (`config/hands_off.yaml`) | Bandeau | Cadre | Son |
|---|---|---|---|---|
| 1 | 2 s sans main sur le volant | `HANDS OFF WHEEL` (orange) | orange | deux petits bips |
| 2 | 4 s | `TAKE THE WHEEL!` (orange foncé qui clignote) | orange | deux bips plus longs |
| 3 | 7 s | `TAKE THE WHEEL NOW!` (rouge qui clignote) | **rouge qui pulse** | alternance rapide |
| Reprise | main de retour 0,5 s | ligne `HANDS ON WHEEL` dans EVENTS | — | — |

Tant qu'une main est sur le volant : `HANDS : ON WHEEL` en vert, aucune durée affichée. Les messages sont dans `HANDS_MESSAGES` (`wheel.py`) ; les textes français d'origine y sont rappelés en commentaire.

**Fusion avec les alertes de la caméra avant :**

- **NO CONTROL!** (alerte la plus grave, sirène très rapide) : conducteur endormi (`SLEEP POSTURE`, `HEAD DROP` ou `MICROSLEEP`) **et** mains hors du volant, personne ne conduit.
- Quand deux alertes sont actives en même temps (par exemple `HEAD NODDING` et `HANDS OFF WHEEL`), les **deux bandeaux sont empilés** (les deux plus graves), et le son joué est celui de l'alerte la plus grave.
- `PHONE DISTRACTION` + mains hors du volant : le sous-titre devient « phone in hand? ».
- Les mains hors du volant font baisser la barre `Attention` et monter légèrement `Fatigue`.

Priorité des sons : no_control > sleep_posture > head_drop > hands_3 > microsleep > nodding > drowsy > hands_2 > phone_critical > phone > distraction > hands_1 > head_down.

### Démo complète (sans aucune caméra arrière)

`main.py --demo` joue 44 s en boucle, avec une caméra arrière fabriquée (volant et mains dessinés) :

| Temps | Scène |
|---|---|
| 3 – 10 s | téléphone (yeux ouverts, regard bas) |
| 13 – 17 s | deux hochements |
| 21 – 29 s | endormissement, **mains hors du volant dès 22 s → NO CONTROL** |
| 33 – 42 s | mains hors du volant seules : niveaux 1, 2, 3 |

Avec `--demo --rear-camera N`, la vraie image arrière est affichée, mais les mains restent celles du scénario.

### Tests

```powershell
.\venv\Scripts\python.exe -m pytest -q          # 83 tests : tête + caméra arrière + mains hors du volant
.\venv\Scripts\python.exe hands_off.py simulate # simulation des mains sans caméra (graphique dans reports/)
```

### Contenu ajouté pour les mains hors du volant

`wheel.py` (caméra arrière + lien avec main.py) · `src/dms/` (détecteur, zone du volant, MediaPipe / YOLO, inchangés) · `config/hands_off.yaml` (seuils 2 / 4 / 7 s, tolérances) · `training/` (entraînement YOLO optionnel) · `scripts/hands_off_demo.py` (l'ancienne démo mains seules, toujours utilisable) · `hands_off.py` (outils : `check`, `cameras`, `model`, `test`, `simulate`) · `docs/hands_off_README_FR.md` (documentation d'origine).

## Ce qui a été ajouté

| Nouveauté | Comportement |
|---|---|
| **Calibration** (2 s au lancement, touche `R`) | mémorise la position neutre de la tête ; tous les angles sont ensuite relatifs à cette position |
| **HEAD DOWN** (pré-alerte) | tête baissée ≥ 1,5 s : bandeau orange, barre « Head Down » qui se remplit, petit bip |
| **HEAD DROP** | tête baissée ≥ 3 s (au moins 15° sous le neutre) : bandeau rouge, cadre rouge qui pulse, sirène montante |
| **HEAD NODDING** | 2 hochements en 60 s : bandeau orange, cadre orange, triple bip |
| **SLEEP POSTURE** (fusion) | tête baissée + yeux fermés ≥ 1 s : alerte la plus critique, sirène rapide |
| **Jauge PITCH** | inclinaison de la tête en direct (zone verte sûre, zone rouge = tête baissée) |
| **Compteur de hochements** | ronds dans le panneau principal (●● = alerte) |
| **Journal EVENTS** | derniers événements horodatés (aussi dans la console, et en CSV avec `--log`) |
| **Sons non bloquants** | un son différent par alerte, priorité : sleep posture > head drop > microsleep > nodding > drowsy > distraction > head down |

Les alertes d'origine (YAWNING DETECTED, PHONE DISTRACTION WARNING, EYES ON ROAD!, STATE, PERCLOS, barres Fatigue / Attention / Yawn) sont conservées.

## Tête baissée : téléphone ou endormissement ?

Un angle de tête seul ne dit pas **pourquoi** la tête est baissée. `head_down_cause.py` juge donc chaque épisode « tête baissée » sur des indices, et **une seule cause est affichée à la fois** :

| Indice | Téléphone | Endormissement |
|---|---|---|
| Paupières (corrigées du regard vers le bas) | ouvertes | fermées ou mi-closes |
| Regard des yeux (`eyeLookDown`) | vers le bas, sur un écran | non |
| Vitesse de chute de la tête | volontaire, modérée | rapide (chute passive) |
| Profondeur / tendance du pitch | stable | profonde, ou qui s'enfonce |
| Fatigue avant l'épisode (fatigue, hochements, PERCLOS) | reposé | déjà fatigué |
| Visage perdu pendant la baisse | non | plutôt oui |

Résultat :

| Cause | Bandeau | Son |
|---|---|---|
| **PHONE** (yeux ouverts, regard vers le bas) | `PHONE DISTRACTION` (≥ 1 s), puis `PHONE USE - EYES ON THE ROAD!` (≥ 3 s) | deux bips aigus, puis alternance rapide |
| **ASLEEP** (yeux qui se ferment) | `SLEEP POSTURE DETECTED` (≥ 1 s, yeux fermés), puis `HEAD DROP - WAKE UP!` (≥ 3 s) | sirène rapide, puis sirène montante |
| **ANALYSING** (indices contradictoires) | `HEAD DOWN` (pré-alerte) | petit bip |

Règles de sécurité : si on hésite encore à 3 s, on choisit le côté prudent (sommeil) dès que le score de sommeil dépasse 0,35. Le passage téléphone → sommeil est rapide (0,7 s yeux fermés) ; sommeil → téléphone demande 2 s yeux ouverts qui regardent l'écran, pour éviter les va-et-vient.

Deux corrections liées : quand on regarde vers le bas, les paupières suivent les yeux, ce qui était pris pour des yeux fermés (donc `DROWSY` / `MICROSLEEP` pendant qu'on lit son téléphone). Cette part est maintenant retirée de la mesure. Le regard affiche aussi `LOOKING DOWN`. Le panneau principal montre la ligne `CAUSE`, et une barre `Sleep Risk` apparaît en bas à gauche.

`python main.py --demo` rejoue les deux situations (32 s en boucle) : téléphone à 3-10 s, deux hochements à 13-17 s, endormissement à 21-29 s.

## Corrections de l'original (à connaître)

- **Regard** : l'iris est maintenant mesuré entre les coins de l'œil. Avant, la valeur dépendait de la position du visage dans l'image.
- **PERCLOS** : fenêtre glissante de 60 s (avant : cumulé depuis le lancement).
- **Alarme** : `winsound.Beep` ne gèle plus la vidéo (thread audio) et l'alarme se répète tant que la situation dure.
- **Fatigue / attention** : variations par seconde (avant : par image, donc dépendantes du FPS).
- **Visage perdu** : état `NO FACE` au lieu de garder l'ancien état.
- **Gauche / droite** : les libellés `HEAD LEFT/RIGHT` et `LOOKING LEFT/RIGHT` correspondent à ce que l'on voit à l'écran (image miroir).
- Le fichier `requirenments.txt` (faute de frappe) devient `requirements.txt`. L'ancien script est conservé dans `main_original.py`.

## Installation

Python **3.10 à 3.12** (pas 3.13+ pour MediaPipe 0.10.x).

```bash
python -m venv venv
venv\Scripts\activate          # Windows   |   source venv/bin/activate  (Linux / macOS)
pip install -r requirements.txt   # installe aussi pyyaml, matplotlib, pytest
```

PowerShell qui bloque l'activation : `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, ou appeler directement `venv\Scripts\python.exe main.py`.

## Lancer

```bash
python main.py                  # webcam 0
python main.py --camera 1       # autre caméra (ex. Iriun)
python main.py --demo           # scénario scripté : téléphone, 2 hochements, puis endormissement (voir/entendre toutes les alertes)
python main.py --video test.mp4 # analyser une vidéo (avant)
python main.py --camera 0 --rear-camera 1   # avant + arrière
python main.py --mute --log events.csv
```

Touches : **R** recalibrer (après avoir bougé le siège ou la caméra) · **M** son on/off · **ESC** ou **Q** quitter.

Au lancement : regarde droit devant, tête droite pendant ~2 s (barre de calibration).

## Réglages

| Option | Défaut | Rôle |
|---|---|---|
| `--head-down-seconds` | 3.0 | durée de tête baissée avant HEAD DROP |
| `--nod-deg` | 15 | descente minimale (°) pour compter comme « tête baissée » / hochement |
| `--nods-for-alert` | 2 | hochements en 60 s avant HEAD NODDING |

Les autres seuils (EAR, MAR, durées drowsy / microsleep, regard) sont en haut de `main.py`. Ce sont des **valeurs de départ** à régler sur ton visage et ta caméra.

## Structure

```text
main.py          application (dashboard, logique d'alertes, boucle principale)
head_pose.py     angle de la tête (solvePnP), calibration       <- projet Head Pose
head_drop.py     logique head drop / nodding                    <- projet Head Pose (inchangée)
metrics.py       EAR, MAR, regard, PERCLOS
audio_alerts.py  sons non bloquants à priorité
ui.py            panneaux, jauge, bandeaux (style du projet d'origine)
tests/           24 tests sans caméra :  python -m unittest discover -s tests -v
models/          face_landmarker.task
main_original.py ancien script, pour comparer
```

## Testé / non testé

- **Testé** (Linux, Python 3.12, MediaPipe 0.10.21) : 24 tests unitaires (logique head drop / nodding, signe des angles, calibration, regard, PERCLOS, priorités des sons) ; exécution complète sur une image de visage, y compris le mode `--demo` (calibration, bandeaux, jauge, journal).
- **Non testé** : webcam en direct, sons réels sous Windows (`winsound`), fenêtre `cv2.imshow`, vidéos de conduite réelles.
- Le pitch dépend de la hauteur de la caméra : recalibrer (`R`) si elle bouge.
- Si la tête tourne beaucoup, le solveur peut rejeter la pose (état `HEAD TURNED`) ; le head drop ne se déclenche alors pas, sauf si la tête était déjà baissée (le décompte continue jusqu'à 6 s).

Auteur d'origine : Sai Sourav Panigrahi. Logique head drop / nodding : projet « Drowsiness-Detection-Mediapipe-HeadPose ».
