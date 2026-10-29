import math
from dms_pd.evaluation import (temporal_iou, match, per_video_counts, aggregate, bootstrap_ci,
                               load_annotations)


def test_iou():
    assert temporal_iou((0, 4), (2, 6)) == 1 / 3
    assert temporal_iou((0, 1), (2, 3)) == 0.0


def test_match_one_to_one_and_threshold():
    pairs, fp, fn = match([(0.5, 3.5), (10, 12)], [(0, 4), (20, 25)], thr=0.5)
    assert len(pairs) == 1 and fp == [1] and fn == [1]
    pairs, fp, fn = match([(3, 6)], [(0, 4)], thr=0.5)       # recouvrement trop faible
    assert pairs == [] and fp == [0] and fn == [0]


def test_aggregate_metrics_and_false_alerts():
    videos = [
        dict(video="a", duration_s=1800, preds={"phone": [(1.0, 5.0)]}, gts={"phone": [(0.5, 5.0)]}),
        dict(video="b", duration_s=1800, preds={"phone": [(3, 4)], "drink": [(1, 2)]}, gts={}),   # négatif
        dict(video="c", duration_s=0, preds={}, gts={"drink": [(1, 3)]}),
    ]
    rows = per_video_counts(videos, 0.5)
    agg = aggregate(rows)
    assert agg["phone"]["tp"] == 1 and agg["phone"]["fp"] == 1 and agg["phone"]["fn"] == 0
    assert math.isclose(agg["phone"]["precision"], 0.5) and agg["phone"]["recall"] == 1.0
    assert math.isclose(agg["phone"]["delay_median_s"], 0.5)
    assert math.isclose(agg["phone"]["false_alerts_per_hour"], 1.0)      # 1 FP sur 1 h
    assert agg["drink"]["fn"] == 1 and agg["drink"]["recall"] == 0.0
    lo, hi = bootstrap_ci(rows, "recall", "phone", n=50)
    assert lo <= hi


def test_load_annotations(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("video,type,start_s,end_s\nx.mp4,phone_call,1,4\nx.mp4,drink,6,8\n", encoding="utf-8")
    a = load_annotations(f)
    assert a["x.mp4"] == [("phone", 1.0, 4.0), ("drink", 6.0, 8.0)]
