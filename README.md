# sam2-label-helper

**Post-annotation QC & statistics for SAM2 / Labelme masks — the part GUI annotators don't do.**
**SAM2 / Labelme 掩膜标注之后的质量检查与统计工具——GUI 标注工具不管的那一段。**

Labelme and SAM-assisted annotators help you *draw* masks. Then the questions start:
How big is each mask? What fraction of the object does the defect cover?
Do two annotators (or two rounds by the same annotator) actually agree?
Which files have duplicate shapes, out-of-bounds points, or degenerate polygons?
This single-file CLI answers all of that in batch. Pure standard library —
no model weights, no GPU, no network, nothing to install.

用 Labelme 或 SAM2 辅助工具画完掩膜之后，问题才开始：每个掩膜多大？
缺陷占目标的面积率是多少？两个人（或同一人两轮复标）标得一致吗？
哪些文件有重复形状、越界点、退化多边形？这个单文件 CLI 批量回答这些问题。
纯标准库，无模型权重、无 GPU、无网络、零安装。

## Features / 功能

| Command | What it does / 作用 |
|---|---|
| `stats` | Per-image, per-label mask area (px + % of image); `--ratio defect:object` adds the area ratio between two labels. 逐图逐标签面积统计；`--ratio` 计算两标签面积率。 |
| `check` | Consistency between two annotation rounds/annotators: mask IoU, Dice, area difference %; flags `low_iou` (below `--iou-threshold`, default 0.85) and `large_area_diff` (area drift over `--area-diff-threshold`, default 20% — catches masks that grew/shrank while IoU still looks fine). 两轮/两人标注一致性：IoU、Dice、面积差%；标记低 IoU 与面积漂移过大（IoU 看着还行、面积已经飘了的那种）。 |
| `audit` | Dataset sanity audit: duplicate shapes, degenerate polygons, out-of-bounds points, empty labels, missing image size, suspiciously tiny/huge masks. 数据集审计：重复形状、退化多边形、越界点、空标签、缺图像尺寸、异常大小掩膜。 |
| `export-yolo` | Export YOLO-seg `.txt` labels (normalized polygon coordinates). 导出 YOLO 分割标签。 |

Every reporting command supports `--csv file` and `--json`, so results drop
straight into spreadsheets, scripts, or an AI agent's workflow.
所有报表命令支持 `--csv` 与 `--json`，可直接进表格、脚本或 AI agent 流程。

## Quick start / 快速开始

```bash
git clone https://github.com/muse-shu/sam2-label-helper.git
cd sam2-label-helper

# area statistics + defect/object area ratio, to CSV
python3 sam2_label_helper.py stats ./labelme_json --ratio defect:object --csv stats.csv

# two-round consistency check (round1 vs round2), flag IoU < 0.85
python3 sam2_label_helper.py check ./round1 ./round2 --csv check.csv

# dataset audit
python3 sam2_label_helper.py audit ./labelme_json

# YOLO-seg export
python3 sam2_label_helper.py export-yolo ./labelme_json --classes object,defect --out ./yolo_labels
```

Input: a folder of Labelme JSON files (one per image) — the de-facto output
of SAM2-assisted annotation workflows. Polygon and rectangle shapes are
supported; areas use the shoelace formula on polygon vertices.
输入：Labelme JSON 文件夹（一图一 JSON），即 SAM2 辅助标注的事实输出格式。
支持 polygon 与 rectangle；面积用鞋带公式按多边形顶点计算。

## Self-test / 自测

```bash
python3 selftest.py   # synthetic data only, no real images needed
```

## Notes & limitations / 说明与局限

- Read-only: this tool never modifies your annotation files. 只读，绝不改动标注文件。
- `check` rasterizes polygons in pure Python, downscaled to 1024 px on the
  long side by default (`--max-dim`). IoU/Dice are consistency indicators,
  not a substitute for adjudicating disagreements by eye.
  `check` 用纯 Python 光栅化（默认长边缩到 1024 px）。IoU/Dice 是一致性指标，
  不能替代人工裁决分歧。
- Area ratios are pixel-area ratios within the same image view. What they
  mean for your domain is your call — the tool just measures.
  面积率是同一视角内的像素面积比；其领域含义由使用者判断，工具只负责测量。
- Circle/point/line shapes are ignored by area statistics.
  圆形/点/线形状不参与面积统计。

## License

MIT. See [LICENSE](LICENSE).
