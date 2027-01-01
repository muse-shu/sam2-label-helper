# Changelog

## 0.2.0 — 2027-01-02

- `check`: new `--area-diff-threshold` (default 20%). Pairs whose mask area
  drifted more than the threshold are flagged `large_area_diff`, separately
  from `low_iou` — a mask grown uniformly around the original can keep a
  decent IoU while its area is already off.
- `audit`: fix rectangle area. Rectangles were measured with the polygon
  shoelace formula on their two corner points (area 0), so tiny/huge checks
  never fired for them; area is now width × height. Malformed rectangles
  (not exactly 2 points) are reported as `degenerate_rectangle`.
- `stats --ratio`: print a one-line summary (median / min / max ratio %)
  to stderr after the table.

## 0.1.0 — 2026-12-30

- Initial release: `stats`, `check`, `audit`, `export-yolo` for Labelme
  JSON folders, CSV/JSON output, synthetic-data self-test.
