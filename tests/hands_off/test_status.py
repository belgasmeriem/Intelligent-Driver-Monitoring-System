from dms.events.distraction.hands_off.status import AlertLog, ascii_text, hud_status

MSG = {1: "Remets les mains sur le volant", 2: "Reprends le volant !", 3: "Reprends le volant maintenant !"}


def test_on_wheel_never_shows_off_duration():
    key, text = hud_status(True, 0, 0.0, MSG)
    assert key == "ok" and text == "MAINS SUR LE VOLANT" and "HORS" not in text
    key, text = hud_status(True, 2, 4.3, MSG)          # reprise en cours : le détecteur garde son niveau 0,5 s
    assert key == "ok" and "4.3" not in text


def test_off_wheel_shows_duration_and_levels():
    assert hud_status(False, 0, 1.2, MSG) == ("off", "MAINS HORS DU VOLANT : 1.2 s")
    key, text = hud_status(False, 2, 4.0, MSG)
    assert key == "niveau_2" and "4.0 s" in text


def test_hud_text_is_ascii():
    assert ascii_text("Événement à é") == "Evenement a e"
    assert hud_status(False, 1, 2.0, {1: "Rémets les mains"})[1].isascii()


def test_alert_log_prints_each_level_once_then_resume():
    out = []
    log = AlertLog(MSG, emit=out.append)
    for _ in range(50):                                 # 50 images sur le volant : rien
        log.update(True, 0, 0.0, "10:00:00")
    assert out == []
    log.update(False, 0, 1.0, "10:00:01")               # hors volant < 2 s : rien
    for _ in range(30):
        log.update(False, 1, 2.5, "10:00:02")           # niveau 1, répété : une seule ligne
    log.update(False, 2, 4.1, "10:00:04")
    log.update(False, 3, 7.0, "10:00:07")
    log.update(True, 3, 7.4, "10:00:08")                # reprise
    log.update(True, 0, 0.0, "10:00:09")
    assert len(out) == 4
    assert "niveau 1" in out[0] and "niveau 2" in out[1] and "niveau 3" in out[2]
    assert "MAINS SUR LE VOLANT" in out[3] and "7.4 s" in out[3]


def test_short_departure_is_silent():
    out = []
    log = AlertLog(MSG, emit=out.append)
    log.update(False, 0, 1.0, "t")
    log.update(True, 0, 1.2, "t")
    assert out == []
