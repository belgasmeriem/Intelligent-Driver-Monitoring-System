from pathlib import Path

from training.datasets.hands_on_wheel import build, group_id, split_by_group, to_yolo_lines

XML = """<annotation><size><width>100</width><height>50</height><depth>3</depth></size>
<object><name>hand</name><bndbox><xmin>10</xmin><ymin>5</ymin><xmax>60</xmax><ymax>45</ymax></bndbox></object>
</annotation>"""


def make_dataset(root: Path, groups=8, per_group=10):
    (root / "pos").mkdir(parents=True)
    (root / "posVOC").mkdir()
    for g in range(groups):
        for i in range(per_group):
            stem = f"{g}_{i:07d}_0_0_0_0"
            (root / "pos" / f"{stem}.png").write_bytes(b"fake")
            (root / "posVOC" / f"{stem}.xml").write_text(XML, encoding="utf-8")


def test_yolo_label_values():
    assert to_yolo_lines(100, 50, [("hand", 10, 5, 60, 45)]) == ["0 0.350000 0.500000 0.500000 0.800000"]


def test_degenerate_and_foreign_boxes_dropped():
    assert to_yolo_lines(100, 50, [("hand", 10, 10, 11, 40), ("cup", 0, 0, 50, 50)]) == []


def test_group_id():
    assert group_id("11_0000513_0_0_0_0") == "11" and group_id("5L_0053479_I_3_0_3") == "5L"


def test_split_never_cuts_a_group():
    stems = [f"{g}_{i}" for g in range(10) for i in range(6)]
    sp = split_by_group(stems, seed=1)
    seen = {}
    for name, items in sp.items():
        for s in items:
            assert seen.setdefault(group_id(s), name) == name
    assert sum(len(v) for v in sp.values()) == len(stems) and all(sp.values())


def test_build_creates_yolo_tree(tmp_path):
    src, out = tmp_path / "raw" / "nested" / "HandsOnSteeringWheel", tmp_path / "out"
    make_dataset(src)
    stats = build(tmp_path / "raw", out)
    assert stats["images"] == 80 and stats["train"] + stats["val"] + stats["test"] == 80
    assert (out / "data.yaml").is_file()
    for split in ("train", "val", "test"):
        assert len(list((out / "images" / split).glob("*.png"))) == len(list((out / "labels" / split).glob("*.txt")))
