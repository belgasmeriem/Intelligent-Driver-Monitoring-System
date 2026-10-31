from __future__ import annotations

import csv
import html
from pathlib import Path

from PySide6.QtCore import QMarginsF
from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter, QTextDocument

from .config import ROOT
from .stats import fmt_mmss

REPORTS_DIR = ROOT / "reports"


def summary_rows(driver: str, st: dict) -> list[tuple[str, str]]:
    a = st["alerts"]
    return [
        ("Driver", driver),
        ("Started", st["started_at"]),
        ("Session time", fmt_mmss(st["duration_s"])),
        ("Evaluated time", fmt_mmss(st["evaluated_s"])),
        ("No face time", fmt_mmss(st["no_face_s"])),
        ("Session score", f"{st['score']:.0f} / 100"),
        ("Attentive", f"{st['attentive_pct']:.0f} %"),
        ("Average attention", f"{st['attention_avg']:.0f} %"),
        ("Average PERCLOS", f"{st['perclos_avg']:.1f} %"),
        ("Maximum fatigue", f"{st['fatigue_max']:.0f}"),
        ("Alerts level 1 / 2 / 3", f"{a[1]} / {a[2]} / {a[3]}"),
        ("Drowsy time", fmt_mmss(st["drowsy_s"])),
        ("Microsleeps", str(st["microsleeps"])),
        ("Yawns", str(st["yawns"])),
        ("Head nods", str(st["nods"])),
        ("Head down time", fmt_mmss(st["head_down_s"])),
        ("Head drops", str(st["head_drops"])),
        ("Sleep postures", str(st["sleep_postures"])),
        ("No control events", str(st["no_controls"])),
        ("Hands off wheel", f"{fmt_mmss(st['hands_off_s'])} in {st['hands_episodes']} episode(s)"),
        ("Phone", f"{st['phone_events']} time(s), {fmt_mmss(st['phone_s'])}"),
        ("Drinking", f"{st['drink_events']} time(s), {fmt_mmss(st['drink_s'])}"),
        ("Cigarette", f"{st['smoke_events']} time(s), {fmt_mmss(st['smoke_s'])}"),
        ("Eyes off road", f"{st['gaze_events']} time(s), {fmt_mmss(st['gaze_s'])}"),
    ]


def export_csv(path: str | Path, driver: str, st: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Summary"])
        w.writerow(["Item", "Value"])
        for k, v in summary_rows(driver, st):
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["Events"])
        w.writerow(["Elapsed", "Clock", "Event", "Level", "Duration (s)"])
        for e in st["events"]:
            w.writerow([fmt_mmss(e["t"]), e["clock"], e["message"], e["level"], f"{e['dur']:.1f}"])


def export_pdf(path: str | Path, driver: str, st: dict) -> None:
    rows = "".join(f"<tr><td style='padding:3px 14px 3px 0;color:#445'>{html.escape(k)}</td>"
                   f"<td style='padding:3px 0'><b>{html.escape(v)}</b></td></tr>" for k, v in summary_rows(driver, st))
    events = st["events"][-120:]
    ev_rows = "".join(
        f"<tr><td>{fmt_mmss(e['t'])}</td><td>{e['clock']}</td><td>{html.escape(e['message'])}</td>"
        f"<td align='center'>{e['level']}</td><td align='right'>{e['dur']:.1f}</td></tr>" for e in events)
    doc = QTextDocument()
    doc.setHtml(
        "<html><body style='font-family:Segoe UI,Arial;font-size:10pt;color:#111'>"
        "<h2 style='color:#0044aa;margin-bottom:0'>Driver Monitoring System</h2>"
        "<p style='margin-top:2px;color:#445'>Session report</p>"
        f"<table>{rows}</table>"
        "<h3 style='color:#0044aa'>Events</h3>"
        "<table width='100%' cellspacing='0' cellpadding='3' border='0'>"
        "<tr style='background:#e6edf8'><th align='left'>Elapsed</th><th align='left'>Clock</th>"
        "<th align='left'>Event</th><th>Level</th><th align='right'>Duration (s)</th></tr>"
        f"{ev_rows}</table></body></html>")
    writer = QPdfWriter(str(path))
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(15, 15, 15, 15), QPageLayout.Millimeter)
    doc.print_(writer)