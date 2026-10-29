"""Chargement de config/<nom>.yaml.

Projet autonome : le dossier config/ est celui de la racine du projet, quel que soit le dossier courant.
Cherche config/<nom>.yaml dans cet ordre :
  1. le dossier indiqué par la variable d'environnement DMS_CONFIG_DIR (facultatif) ;
  2. <racine du projet>/config ;
  3. ./config depuis le dossier courant.
Si ce module est un jour intégré au dépôt driver-monitoring, c'est le vrai dms.core.config du dépôt qui s'applique.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _candidates(name: str) -> Iterator[Path]:
    env = os.environ.get("DMS_CONFIG_DIR")
    if env:
        yield Path(env) / f"{name}.yaml"
    yield PROJECT_ROOT / "config" / f"{name}.yaml"
    yield Path.cwd() / "config" / f"{name}.yaml"


def load(name: str) -> dict:
    """Charge config/<nom>.yaml (par exemple load('hands_off'))."""
    tried = []
    for path in _candidates(name):
        if path.is_file():
            return yaml.safe_load(path.read_text(encoding="utf-8"))
        tried.append(str(path))
    raise FileNotFoundError(f"config/{name}.yaml introuvable. Chemins essayés :\n  " + "\n  ".join(tried))
