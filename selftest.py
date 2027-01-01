#!/usr/bin/env python3
"""Synthetic-data self test: no real images or annotations needed."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLI = [sys.executable, os.path.join(HERE, "sam2_label_helper.py")]


def labelme(stem, shapes, w=200, h=100):
    return {"version": "5.0", "flags": {}, "imagePath": stem + ".jpg",
            "imageData": None, "imageWidth": w, "imageHeight": h,
            "shapes": [{"label": l, "points": p, "shape_type": "polygon",
                        "group_id": None, "flags": {}} for l, p in shapes]}


def write(d, stem, data):
    with open(os.path.join(d, stem + ".json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def run(*argv):
    r = subprocess.run(CLI + list(argv), capture_output=True, text=True)
    assert r.returncode == 0, (argv, r.stderr)
    return r.stdout


def main():
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "round1"), os.path.join(tmp, "round2")
        os.makedirs(a); os.makedirs(b)
        # object 100x50 = 5000 px; defect 20x10 = 200 px -> ratio 4%
        shapes = [("object", [[10, 10], [110, 10], [110, 60], [10, 60]]),
                  ("defect", [[20, 20], [40, 20], [40, 30], [20, 30]])]
        write(a, "img1", labelme("img1", shapes))
        # round2: defect shifted right by 5 px (IoU = 150/250 = 0.6)
        shapes2 = [shapes[0],
                   ("defect", [[25, 20], [45, 20], [45, 30], [25, 30]])]
        write(b, "img1", labelme("img1", shapes2))
        # broken file for audit: duplicate + out-of-bounds + degenerate
        write(a, "img2", labelme("img2", [
            ("object", [[0, 0], [50, 0], [50, 50], [0, 50]]),
            ("object", [[0, 0], [50, 0], [50, 50], [0, 50]]),
            ("defect", [[190, 90], [210, 90], [210, 110]]),
            ("defect", [[1, 1], [2, 2]]),
        ]))

        stats = json.loads(run("stats", a, "--ratio", "defect:object", "--json"))
        ratio = [r for r in stats if r["label"] == "defect/object"][0]
        assert ratio["area_ratio_image_pct"] == 4.0, ratio
        obj = [r for r in stats if r["image"] == "img1" and r["label"] == "object"][0]
        assert obj["area_px"] == 5000.0 and obj["area_ratio_image_pct"] == 25.0, obj
        print("stats ok:", ratio)

        csv_path = os.path.join(tmp, "stats.csv")
        run("stats", a, "--csv", csv_path)
        assert open(csv_path, encoding="utf-8").readline().startswith("image,label")
        print("csv ok")

        check = json.loads(run("check", a, b, "--json"))
        defect = [r for r in check if r["label"] == "defect"][0]
        assert abs(defect["iou"] - 0.6) < 0.02, defect
        assert defect["flag"] == "low_iou", defect
        obj_c = [r for r in check if r["label"] == "object"][0]
        assert obj_c["iou"] == 1.0 and obj_c["area_diff_pct"] == 0.0, obj_c
        missing = [r for r in check if r["image"] == "img2"][0]
        assert missing["flag"] == "missing_in_one_round", missing
        print("check ok:", defect)

        audit = json.loads(run("audit", a, "--json"))
        kinds = {r["issue"] for r in audit}
        assert {"duplicate_shape", "point_out_of_bounds",
                "degenerate_polygon"} <= kinds, kinds
        print("audit ok:", sorted(kinds))

        out = os.path.join(tmp, "yolo")
        run("export-yolo", a, "--classes", "object,defect", "--out", out)
        lines = open(os.path.join(out, "img1.txt"), encoding="utf-8").read().strip().splitlines()
        assert len(lines) == 2 and lines[0].startswith("0 0.050000 0.100000"), lines
        assert lines[1].startswith("1 "), lines
        print("export-yolo ok:", lines[0][:40], "...")

        # v0.2: area drift flagged even when IoU passes a loose threshold;
        # round2 defect grown 20x10 -> 20x13 (+30% area, IoU 200/260 = 0.769)
        c = os.path.join(tmp, "round3")
        os.makedirs(c)
        write(c, "img1", labelme("img1", [shapes[0],
              ("defect", [[20, 20], [40, 20], [40, 33], [20, 33]])]))
        grown = json.loads(run("check", a, c, "--iou-threshold", "0.5", "--json"))
        grown = [r for r in grown if r["image"] == "img1" and r["label"] == "defect"][0]
        assert grown["flag"] == "large_area_diff", grown
        assert abs(grown["area_diff_pct"] - 30.0) < 0.01, grown
        print("large_area_diff ok:", grown)

        # v0.2: audit measures rectangle area from its two corners
        d = os.path.join(tmp, "rects")
        os.makedirs(d)
        rect = labelme("img3", [])
        rect["shapes"] = [{"label": "object", "points": [[0, 0], [200, 100]],
                           "shape_type": "rectangle", "group_id": None, "flags": {}}]
        write(d, "img3", rect)
        rect_audit = json.loads(run("audit", d, "--json"))
        assert any(r["issue"] == "huge_mask" for r in rect_audit), rect_audit
        print("rectangle audit ok:", rect_audit)

    print("ALL SELFTESTS PASSED")


if __name__ == "__main__":
    main()
