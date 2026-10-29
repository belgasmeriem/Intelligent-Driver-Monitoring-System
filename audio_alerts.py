"""Alertes sonores NON bloquantes, avec un motif sonore différent par type d'alerte.

Dans le projet d'origine, `winsound.Beep` gelait la vidéo pendant 0,3 à 1 s à chaque alarme.
Ici les sons jouent dans un thread séparé ; une alerte plus importante interrompt une alerte
moins importante, et une alerte qui dure se répète à intervalle régulier tant que la situation
persiste.

Si un fichier sounds/<nom>.wav existe pour une alerte, la voix est jouée à la place du bip ;
sinon le motif de bips d'origine sert de repli. Une seule alerte joue à la fois : la plus critique.

Windows : winsound. Linux / macOS : afplay / paplay / aplay s'ils existent, sinon "bip" de terminal.
"""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

try:  # Windows uniquement
    import winsound  # type: ignore
except ImportError:  # pragma: no cover - dépend de l'OS
    winsound = None

SOUNDS_DIR = Path(__file__).resolve().parent / "sounds"
VOICE_GAP_S = 3.0
VOICE_ALIASES = {"smoking": "smoke", "smoking_2": "smoke"}
VOICE_FALLBACKS = {
        "head_drop":     ("head_down", "nodding"),
        "sleep_posture": ("nodding", "head_down"),
        "no_control":    ("hands_3", "nodding"),
        "microsleep":    ("nodding",),
        "drowsy":        ("yawn", "head_down"),
        "hands_2":       ("hands_1", "hands_3"),
        "phone":         ("distraction","phone_critical"),
    }
# nom -> (priorité, répétition en secondes, [(fréquence Hz, durée ms), ...]) ; fréquence 0 = silence
PATTERNS: dict[str, tuple[int, float, list[tuple[int, int]]]] = {
    # --- alertes d'origine (mêmes fréquences que le projet 1) ---
    "distraction": (20, 2.0, [(1500, 300)]),
    "drowsy": (40, 1.5, [(2000, 500)]),
    "microsleep": (60, 1.4, [(2500, 1000)]),
    # --- nouvelles alertes de posture de tête ---
    # --- cause = TELEPHONE : sons volontairement différents de ceux de l'endormissement (pas de sirène « réveille-toi »)
    "phone": (25, 2.5, [(1500, 130), (0, 60), (1900, 130)]),                           # deux bips aigus, attention
    "phone_critical": (35, 1.6, [(1900, 110), (1300, 110)] * 3),                       # alternance rapide, yeux sur la route
    # --- mains hors du volant (caméra arrière) : trois niveaux + fusion « plus de contrôle du véhicule »
    "hands_1": (18, 3.0, [(1000, 120), (0, 60), (1000, 120)]),                         # remets les mains
    "hands_2": (38, 2.0, [(1250, 200), (0, 80), (1250, 200)]),                         # reprends le volant
    "hands_3": (62, 1.4, [(1500, 150), (1000, 150)] * 3),                              # reprends le volant MAINTENANT
    "no_control": (95, 1.2, [(3000, 90), (1500, 90)] * 6),                             # endormi ET mains hors du volant
    "head_down": (10, 3.0, [(1200, 140)]),                                             # tête qui commence à tomber
    "yawn": (5, 1.0, [(900, 120), (1100, 120)]),                                       # petit "bip-bip" doux
    "calibrated": (1, 1e9, [(1600, 100)]),                                             # calibration terminée
    "nodding": (50, 4.0, [(1800, 130), (0, 70), (1800, 130), (0, 70), (1800, 130)]),   # triple bip
    "head_drop": (70, 1.8, [(1000, 160), (1400, 160), (1800, 160), (2200, 260)]),      # sirène qui monte
    "sleep_posture": (90, 1.2, [(2600, 110), (1800, 110)] * 4),                        # sirène rapide, critique
}


class _Backend:
    """Joue un seul bip, en bloquant jusqu'à la fin (appelé depuis le thread audio)."""

    def __init__(self):
        self._tmpdir: str | None = None
        self._player: list[str] | None = None
        if winsound is None:
            for cmd in (["afplay"], ["paplay"], ["aplay", "-q"]):
                if shutil.which(cmd[0]):
                    self._player = cmd
                    break

    def beep(self, freq: int, ms: int) -> None:
        if freq <= 0:
            time.sleep(ms / 1000.0)
            return
        if winsound is not None:
            winsound.Beep(int(max(37, min(32767, freq))), int(ms))
            return
        if self._player is None:
            print("\a", end="", flush=True)
            time.sleep(ms / 1000.0)
            return
        path = self._wav(freq, ms)
        subprocess.run(self._player + [path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    def play_wav(self, path: Path, duration_s: float, interrupt: threading.Event) -> None:
        if winsound is not None:
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            interrupt.wait(duration_s + 0.05)
            if interrupt.is_set():
                winsound.PlaySound(None, winsound.SND_PURGE)
            return
        if self._player is None:
            self.beep(1500, 200)
            return
        proc = subprocess.Popen(self._player + [str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                if interrupt.wait(0.02):
                    proc.terminate()
                    break
        finally:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _wav(self, freq: int, ms: int) -> str:
        import numpy as np

        if self._tmpdir is None:
            self._tmpdir = tempfile.mkdtemp(prefix="adas_beep_")
        path = os.path.join(self._tmpdir, f"{freq}_{ms}.wav")
        if not os.path.exists(path):
            sr = 22050
            n = int(sr * ms / 1000)
            t = np.arange(n) / sr
            env = np.minimum(1.0, np.minimum(t, t[::-1] if n else t) / 0.005)  # fondu 5 ms : évite les "clics"
            data = (0.5 * env * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
            with wave.open(path, "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(sr)
                f.writeframes(struct.pack("<%dh" % len(data), *data))
        return path


class AlertSounds:
    """File d'alertes sonores à priorité. `request(nom)` peut être appelé à chaque image."""

    def __init__(self, enabled: bool = True, backend=None, voice_dir: Path | None = SOUNDS_DIR):
        self.enabled = enabled
        self._backend = backend or _Backend()
        self._voice_dir = voice_dir
        self._voice_cache: dict[str, tuple[Path, float] | None] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: str | None = None
        self._playing_name: str | None = None
        self._playing_prio = -1
        self._interrupt = threading.Event()
        self._last_start: dict[str, float] = {}
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="adas-audio", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ API publique
    def request(self, name: str | None, now: float | None = None) -> bool:
        """Demande de jouer `name`. Renvoie True si le son a été mis en file."""
        if not self.enabled or name is None or name not in PATTERNS:
            return False
        now = time.monotonic() if now is None else now
        prio, repeat_s, _ = PATTERNS[name]
        voice = self._voice(name)
        if voice is not None:
            repeat_s = max(repeat_s, voice[1] + VOICE_GAP_S)
        with self._lock:
            if self._playing_name is not None and prio < self._playing_prio:
                return False  # une alerte plus importante est en train de jouer
            if self._pending is not None and PATTERNS[self._pending][0] > prio:
                return False  # une alerte plus importante attend déjà son tour
            if self._playing_name == name:
                return False  # déjà en cours : on attend la fin avant de répéter
            if now - self._last_start.get(name, -1e9) < repeat_s:
                return False
            self._last_start[name] = now
            self._pending = name
            if self._playing_name is not None and prio > self._playing_prio:
                self._interrupt.set()
        self._wake.set()
        return True

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self.stop()

    def stop(self) -> None:
        with self._lock:
            self._pending = None
        self._interrupt.set()

    def close(self) -> None:
        self._closed = True
        self.stop()
        self._wake.set()
        self._thread.join(timeout=1.5)

    @property
    def playing(self) -> str | None:
        return self._playing_name


    def _voice(self, name: str):
        if name in self._voice_cache:
            return self._voice_cache[name]
        entry = None
        if self._voice_dir is not None and hasattr(self._backend, "play_wav"):
            stems = (VOICE_ALIASES.get(name, name), *VOICE_FALLBACKS.get(name, ()))
            for stem in stems:
                path = Path(self._voice_dir) / f"{stem}.wav"
                if not path.is_file():
                    continue
                try:
                    with wave.open(str(path), "rb") as f:
                        entry = (path, f.getnframes() / float(f.getframerate()))
                    break
                except (wave.Error, EOFError, OSError) as exc:
                    print(f"[audio] {path.name} illisible ({exc})")
        self._voice_cache[name] = entry
        return entry

    # ------------------------------------------------------------------ thread audio
    def _run(self) -> None:
        while not self._closed:
            self._wake.wait(0.25)
            self._wake.clear()
            with self._lock:
                name, self._pending = self._pending, None
            if name is None:
                continue
            prio, _, seq = PATTERNS[name]
            with self._lock:
                self._playing_name, self._playing_prio = name, prio
            self._interrupt.clear()
            voice = self._voice(name)
            try:
                if voice is not None:
                    self._backend.play_wav(voice[0], voice[1], self._interrupt)
                else:
                    for freq, ms in seq:
                        if self._interrupt.is_set() or self._closed or not self.enabled:
                            break
                        self._backend.beep(freq, ms)
            except Exception as exc:  # un problème audio ne doit jamais arrêter la vidéo
                print(f"[audio] {exc}")
            with self._lock:
                self._playing_name, self._playing_prio = None, -1