# hands_off_project : détection « mains hors du volant » (projet autonome)

Un seul dossier, aucune dépendance vers un autre projet. Tout ce que le projet écrit reste ici :
`.venv/` (environnement), `weights/` (modèle de mains), `profiles/` (zone du volant, caméra choisie),
`reports/` (graphiques et `alerts.log`).

## Utilisation quotidienne : un seul fichier

Double-cliquez sur **`start.bat`**, ou, dans PowerShell, dans le dossier du projet :
```powershell
.\start.bat
```
Au **premier** lancement, il fait tout seul : création de `.venv` (Python 3.11), installation des dépendances,
téléchargement du modèle de mains, question sur le numéro de caméra, puis démarrage.
Aux lancements suivants, il vérifie en une ou deux secondes que tout est prêt et démarre directement
(la caméra choisie est mémorisée, la zone du volant aussi).

| Commande | Effet |
|---|---|
| `.\start.bat` | lance la démo |
| `.\start.bat --source 1` | change de caméra (1 = Iriun en général) et la mémorise |
| `.\start.bat --calibrate` | redessine la zone du volant |
| `.\start.bat --no-dshow` | si l'image reste noire |
| `.\start.bat --save sortie.mp4` | enregistre la vidéo annotée |
| `.\run.bat check` / `test` / `simulate` / `cameras` / `model` | outils (même préparation automatique) |

Si `start.bat` échoue pour une raison réseau (`Failed to resolve ...`), relancez-le simplement : il reprend où il s'est arrêté.
Si le modèle ne se télécharge pas : voir `weights\LISEZ_MOI.txt` (téléchargement manuel).

## Dessiner la zone du volant (première fois, ou `--calibrate`, ou touche `c` dans la démo)
- **Clic gauche** : ajoute un point, relié au point précédent. Un trait jaune suit la souris, et un trait orange en
  pointillés montre la fermeture vers le premier point. Autant de points que vous voulez (4 pour un carré, 8 pour un rond...).
- Cliquez **dans l'ordre du contour** (tour du volant), sans zigzag. Les points sont numérotés.
- **Retour arrière** ou **clic droit** : annule le dernier point. **o** : réordonne automatiquement les points si les traits se croisent.
  **Entrée** : valide (3 points ou plus, sans croisement). **Échap** : quitte.
- La fenêtre fige une image au lancement : cadrez le volant avec la caméra **avant** de lancer.

## Ce qui s'affiche
- **Écran** : tant qu'une main est sur le volant : `MAINS SUR LE VOLANT` en vert, sans aucune durée « hors volant ».
  Dès que les mains quittent le volant : `MAINS HORS DU VOLANT : x.x s` (jaune), puis les niveaux 1, 2, 3 (2 s, 4 s, 7 s) avec la durée.
- **Terminal** (et fichier `reports\alerts.log`) : une ligne à chaque alerte, par exemple
  `[14:03:21] ALERTE niveau 2 : Reprends le volant ! (hors volant depuis 4.0 s)`, puis
  `[14:03:27] MAINS SUR LE VOLANT - reprise après 9.8 s hors volant`. Les départs de moins de 2 s ne génèrent rien.
- Les temps du résumé final partent de 0 au lancement de la démo.
- Touches : `c` redessine la zone, espace = pause, `q` ou Échap = quitter. Réglages dans `config\hands_off.yaml`.

## Mettre à jour depuis la version précédente
Dézippez cette version à côté, puis copiez de l'ancien dossier vers le nouveau : `weights\hand_landmarker.task` et
`profiles\wheel_zone.json` (évite le re-téléchargement et le re-dessin de la zone). Le nouveau dossier crée son propre `.venv`
au premier `start.bat` (vous pouvez aussi copier l'ancien `.venv`, il reste valable tant que le dossier ne change pas de chemin).

## Erreurs possibles
| Erreur | Solution |
|---|---|
| `Python 3.11 introuvable` | installer Python 3.11 (python.org), cocher « Add python.exe to PATH » et le lanceur `py` |
| `Failed to resolve ...` | réseau ponctuel : relancer `start.bat` |
| `Impossible d'ouvrir la source` | mauvais numéro ou caméra occupée : `.\run.bat cameras`, puis `.\start.bat --source N` |
| Écran « Looking for the phone » (Iriun) | le téléphone n'est pas connecté à Iriun : l'ouvrir, même Wi-Fi, relancer |
| Image noire | `.\start.bat --no-dshow` |
| Activation PowerShell bloquée | inutile : les `.bat` n'activent rien |

## Vérifié, et non vérifié
Testé ici (Python 3.12, Linux, numpy 1.26.4, mediapipe 0.10.21, venv propre) : 37 tests (dont la calibration simulée à 5 points,
le blocage des traits croisés, l'affichage « sur le volant » et les alertes), la simulation, et la boucle de la démo avec une
vidéo synthétique et un détecteur de mains simulé (alertes niveaux 1 à 3 puis reprise écrites dans le terminal et le log).
**Non testé :** `start.bat`, `bootstrap.bat` et `run.bat` (je n'ai pas Windows), Python 3.11 sous Windows, la fenêtre de
calibration à la souris, la webcam et Iriun, le vrai modèle de mains, le détecteur YOLO.

## Modifications par rapport à la version précédente
- Ajoutés : `start.bat`, `bootstrap.bat`, commande `start` (caméra mémorisée), `status.py` (texte d'état, alertes terminal), `alerts.log`.
- `wheel_zone.py` : calibration point par point (traits reliés, trait élastique, fermeture en pointillés, numéros, annulation, détection des croisements, réordonnancement `o`).
- `hands_off_demo.py` : « MAINS SUR LE VOLANT » quand une main est sur le volant, alertes dans le terminal, temps relatifs au lancement.
- `registry.py` : message du niveau 1 devenu « Remets les mains sur le volant » (pour ne pas être confondu avec l'état « sur le volant »).
- Supprimé : `setup_windows.ps1` (remplacé par `start.bat`).
