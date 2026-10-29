from dms_pd.temporal import Episode, AsymEMA


def feed(ep, conds, dt=0.1, t0=0.0):
    out = []
    for i, c in enumerate(conds):
        out.append(ep.update(t0 + i * dt, c))
    return out


def test_delayed_start_and_end():
    ep = Episode(min_on_s=0.5, max_gap_s=0.3)
    ups = feed(ep, [True] * 10 + [False] * 6)
    assert not ups[3].active and ups[5].started and ups[9].active
    assert any(u.ended for u in ups)
    ended = [u for u in ups if u.ended][0]
    assert abs(ended.duration - 0.9) < 1e-6


def test_short_gap_tolerated():
    ep = Episode(0.3, 0.3)
    ups = feed(ep, [True] * 6 + [False] * 2 + [True] * 6)     # trou 0,2 s < 0,3 s
    assert sum(u.started for u in ups) == 1 and not any(u.ended for u in ups)


def test_short_blip_ignored():
    ep = Episode(0.5, 0.3)
    ups = feed(ep, [True] * 3 + [False] * 10)
    assert not any(u.started for u in ups)


def test_force_end():
    ep = Episode(0.2, 0.3)
    feed(ep, [True] * 10)
    u = ep.force_end()
    assert u and u.ended and u.duration > 0.5
    assert ep.force_end() is None


def test_ema_asymmetric():
    e = AsymEMA(0.1, 1.0)
    e.update(0.0, 0.0)
    up = e.update(0.2, 1.0)
    dn_start = e.value
    down = e.update(0.4, 0.0)
    assert up > 0.6 and (dn_start - down) < up      # monte vite, redescend lentement
