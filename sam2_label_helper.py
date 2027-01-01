#!/usr/bin/env python3
"""sam2-label-helper: post-annotation QC & statistics for SAM2/Labelme masks.

GUI annotators (Labelme, SAM-assisted tools) help you *draw* masks.
This CLI handles what comes after: batch area statistics, area-ratio
calculation between two labels, two-round / two-annotator consistency
checks (IoU / Dice), dataset audit, and YOLO-seg export.

Pure standard library. No model weights, no GPU, no network.
Input format: Labelme JSON files (the de-facto output of SAM2-assisted
annotation workflows), one JSON per image.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

__version__ = "0.2.0"


# ---------------------------------------------------------------- loading

def load_labelme_dir(path):
    """Return {stem: annotation_dict} for every Labelme JSON under path."""
    out = {}
    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(
            os.path.join(path, f) for f in os.listdir(path)
            if f.lower().endswith(".json")
        )
    for fp in files:
        try:
            with open(fp, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            print(f"warning: skip {fp}: {e}", file=sys.stderr)
            continue
        if "shapes" not in data:
            continue
        stem = os.path.splitext(os.path.basename(fp))[0]
        out[stem] = data
    return out


def polygon_shapes(data):
    """Yield (label, points) for polygon-like shapes with >= 3 points."""
    for s in data.get("shapes", []):
        pts = [(float(x), float(y)) for x, y in s.get("points", [])]
        if s.get("shape_type", "polygon") in ("polygon", "linestrip") and len(pts) >= 3:
            yield s.get("label", ""), pts
        elif s.get("shape_type") == "rectangle" and len(pts) == 2:
            (x1, y1), (x2, y2) = pts
            yield s.get("label", ""), [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


# ---------------------------------------------------------------- geometry

def polygon_area(pts):
    """Shoelace area (absolute)."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def rasterize(polys, width, height, max_dim=1024):
    """Rasterize polygons to a set of (x, y) pixels, downscaled if needed.

    Returns (pixel_set, scale). Coordinates are scaled by `scale` so the
    longer image side is at most max_dim; IoU/Dice are scale-invariant
    enough for consistency checks.
    """
    scale = 1.0
    if max(width, height) > max_dim:
        scale = max_dim / max(width, height)
    pixels = set()
    for pts in polys:
        sp = [(x * scale, y * scale) for x, y in pts]
        ys = [p[1] for p in sp]
        y_lo, y_hi = int(math.floor(min(ys))), int(math.ceil(max(ys)))
        n = len(sp)
        for y in range(y_lo, y_hi):
            yc = y + 0.5
            xs = []
            for i in range(n):
                x1, y1 = sp[i]
                x2, y2 = sp[(i + 1) % n]
                if (y1 <= yc < y2) or (y2 <= yc < y1):
                    xs.append(x1 + (yc - y1) * (x2 - x1) / (y2 - y1))
            xs.sort()
            for i in range(0, len(xs) - 1, 2):
                for x in range(int(math.ceil(xs[i])), int(math.ceil(xs[i + 1]))):
                    pixels.add((x, y))
    return pixels, scale


def iou_dice(a, b):
    if not a and not b:
        return 1.0, 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union, 2 * inter / (len(a) + len(b))


# ---------------------------------------------------------------- commands

def cmd_stats(args):
    anns = load_labelme_dir(args.dir)
    rows = []
    ratios = []
    for stem, data in sorted(anns.items()):
        w, h = data.get("imageWidth"), data.get("imageHeight")
        img_area = (w * h) if w and h else None
        per_label = defaultdict(list)
        for label, pts in polygon_shapes(data):
            per_label[label].append(pts)
        label_areas = {}
        for label, polys in sorted(per_label.items()):
            area = sum(polygon_area(p) for p in polys)
            label_areas[label] = area
            rows.append({
                "image": stem, "label": label, "instances": len(polys),
                "area_px": round(area, 1),
                "area_ratio_image_pct": round(100 * area / img_area, 4) if img_area else "",
            })
        if args.ratio:
            num, _, den = args.ratio.partition(":")
            if num in label_areas and den in label_areas and label_areas[den] > 0:
                ratio_pct = 100 * label_areas[num] / label_areas[den]
                ratios.append(ratio_pct)
                rows.append({
                    "image": stem, "label": f"{num}/{den}", "instances": "",
                    "area_px": "",
                    "area_ratio_image_pct": round(ratio_pct, 4),
                })
    emit(rows, args, ["image", "label", "instances", "area_px", "area_ratio_image_pct"])
    if ratios:
        ordered = sorted(ratios)
        mid = len(ordered) // 2
        median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
        print(f"# {len(anns)} images, {args.ratio} ratio %: "
              f"median {median:.4f}, min {ordered[0]:.4f}, max {ordered[-1]:.4f} "
              f"(n={len(ordered)})", file=sys.stderr)
    return 0


def cmd_check(args):
    a_anns = load_labelme_dir(args.dir_a)
    b_anns = load_labelme_dir(args.dir_b)
    rows = []
    for stem in sorted(set(a_anns) | set(b_anns)):
        if stem not in a_anns or stem not in b_anns:
            rows.append({"image": stem, "label": "*", "iou": "", "dice": "",
                         "area_a_px": "", "area_b_px": "", "area_diff_pct": "",
                         "flag": "missing_in_one_round"})
            continue
        da, db = a_anns[stem], b_anns[stem]
        w = da.get("imageWidth") or db.get("imageWidth") or 0
        h = da.get("imageHeight") or db.get("imageHeight") or 0
        labels = sorted({l for l, _ in polygon_shapes(da)} |
                        {l for l, _ in polygon_shapes(db)})
        for label in labels:
            pa = [p for l, p in polygon_shapes(da) if l == label]
            pb = [p for l, p in polygon_shapes(db) if l == label]
            area_a = sum(polygon_area(p) for p in pa)
            area_b = sum(polygon_area(p) for p in pb)
            if w and h:
                ra, _ = rasterize(pa, w, h, args.max_dim)
                rb, _ = rasterize(pb, w, h, args.max_dim)
                iou, dice = iou_dice(ra, rb)
            else:
                iou = dice = float("nan")
            diff = (100 * (area_b - area_a) / area_a) if area_a else float("inf")
            flags = []
            if iou == iou and iou < args.iou_threshold:
                flags.append("low_iou")
            # Area can drift a lot while IoU still looks acceptable (e.g. a
            # mask grown uniformly around the original); flag that separately.
            if abs(diff) > args.area_diff_threshold:
                flags.append("large_area_diff")
            flag = ";".join(flags)
            rows.append({
                "image": stem, "label": label,
                "iou": round(iou, 4) if iou == iou else "",
                "dice": round(dice, 4) if dice == dice else "",
                "area_a_px": round(area_a, 1), "area_b_px": round(area_b, 1),
                "area_diff_pct": round(diff, 2) if diff != float("inf") else "inf",
                "flag": flag,
            })
    emit(rows, args, ["image", "label", "iou", "dice", "area_a_px",
                      "area_b_px", "area_diff_pct", "flag"])
    flagged = sum(1 for r in rows if r["flag"])
    print(f"# {len(rows)} image-label pairs, {flagged} flagged", file=sys.stderr)
    return 0


def cmd_audit(args):
    anns = load_labelme_dir(args.dir)
    issues = []
    for stem, data in sorted(anns.items()):
        w, h = data.get("imageWidth"), data.get("imageHeight")
        if not w or not h:
            issues.append((stem, "missing_image_size", "imageWidth/Height absent"))
        seen = set()
        for s in data.get("shapes", []):
            label = s.get("label", "")
            pts = s.get("points", [])
            if not label:
                issues.append((stem, "empty_label", "shape with empty label"))
            if s.get("shape_type", "polygon") == "polygon" and len(pts) < 3:
                issues.append((stem, "degenerate_polygon", f"{label}: {len(pts)} points"))
                continue
            if s.get("shape_type") == "rectangle" and len(pts) != 2:
                issues.append((stem, "degenerate_rectangle",
                               f"{label}: {len(pts)} points, expected 2"))
                continue
            key = (label, tuple(tuple(p) for p in pts))
            if key in seen:
                issues.append((stem, "duplicate_shape", label))
            seen.add(key)
            if w and h:
                for x, y in pts:
                    if not (0 <= x <= w and 0 <= y <= h):
                        issues.append((stem, "point_out_of_bounds",
                                       f"{label}: ({x}, {y}) outside {w}x{h}"))
                        break
                if s.get("shape_type") == "rectangle":
                    (x1, y1), (x2, y2) = [(float(x), float(y)) for x, y in pts]
                    area = abs(x2 - x1) * abs(y2 - y1)
                else:
                    area = polygon_area([(float(x), float(y)) for x, y in pts])
                ratio = area / (w * h)
                if 0 < ratio < args.tiny_ratio:
                    issues.append((stem, "tiny_mask",
                                   f"{label}: {ratio:.2%} of image"))
                if ratio > args.huge_ratio:
                    issues.append((stem, "huge_mask",
                                   f"{label}: {ratio:.2%} of image"))
    rows = [{"image": i, "issue": t, "detail": d} for i, t, d in issues]
    emit(rows, args, ["image", "issue", "detail"])
    print(f"# {len(anns)} files, {len(rows)} issues", file=sys.stderr)
    return 0


def cmd_export_yolo(args):
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    anns = load_labelme_dir(args.dir)
    os.makedirs(args.out, exist_ok=True)
    written = skipped = 0
    for stem, data in sorted(anns.items()):
        w, h = data.get("imageWidth"), data.get("imageHeight")
        if not w or not h:
            skipped += 1
            continue
        lines = []
        for label, pts in polygon_shapes(data):
            if label not in classes:
                continue
            coords = " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}"
                              for x, y in pts)
            lines.append(f"{classes.index(label)} {coords}")
        with open(os.path.join(args.out, stem + ".txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        written += 1
    print(f"# wrote {written} label files to {args.out}, skipped {skipped} (no image size)",
          file=sys.stderr)
    return 0


def emit(rows, args, fields):
    if getattr(args, "json", False):
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    out = open(args.csv, "w", newline="", encoding="utf-8") if getattr(args, "csv", None) else sys.stdout
    try:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if out is not sys.stdout:
            out.close()
            print(f"# wrote {len(rows)} rows to {args.csv}", file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="sam2-label-helper",
        description="Post-annotation QC & statistics for SAM2/Labelme masks.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def io_args(sp):
        sp.add_argument("--csv", help="write CSV to this file instead of stdout")
        sp.add_argument("--json", action="store_true", help="machine-readable JSON output")

    sp = sub.add_parser("stats", help="per-image / per-label mask area statistics")
    sp.add_argument("dir", help="folder of Labelme JSON files")
    sp.add_argument("--ratio", metavar="NUM:DEN",
                    help="also report area ratio NUM/DEN per image, e.g. defect:object")
    io_args(sp)
    sp.set_defaults(fn=cmd_stats)

    sp = sub.add_parser("check", help="consistency between two annotation rounds/annotators")
    sp.add_argument("dir_a")
    sp.add_argument("dir_b")
    sp.add_argument("--iou-threshold", type=float, default=0.85,
                    help="flag pairs below this IoU (default 0.85)")
    sp.add_argument("--area-diff-threshold", type=float, default=20.0,
                    help="flag pairs whose area differs by more than this %% "
                         "(default 20)")
    sp.add_argument("--max-dim", type=int, default=1024,
                    help="rasterize at most this many px on the long side")
    io_args(sp)
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("audit", help="dataset sanity audit")
    sp.add_argument("dir")
    sp.add_argument("--tiny-ratio", type=float, default=0.0001)
    sp.add_argument("--huge-ratio", type=float, default=0.95)
    io_args(sp)
    sp.set_defaults(fn=cmd_audit)

    sp = sub.add_parser("export-yolo", help="export YOLO-seg labels")
    sp.add_argument("dir")
    sp.add_argument("--classes", required=True, help="comma-separated class names, in order")
    sp.add_argument("--out", required=True, help="output folder for .txt labels")
    sp.set_defaults(fn=cmd_export_yolo)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
