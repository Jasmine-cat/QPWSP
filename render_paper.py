"""Render selected tables and figures from the manuscript values bundled here."""
from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _rows(name):
    with (ROOT / "paper" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _table(name, label, out):
    rows = _rows(name)
    columns = list(rows[0])
    header = "".join(f"<th>{escape(key.replace('_', ' '))}</th>" for key in columns)
    body = "\n".join("<tr>" + "".join(f"<td>{escape(row[key])}</td>" for key in columns) + "</tr>"
                     for row in rows)
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{label}</title>
<style>
body {{ font: 16px system-ui; padding: 2rem; }}
table {{ border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ padding: .4rem .7rem; text-align: right; border-bottom: 1px solid #ccd5da; }}
th {{ background: #dbe7ef; }}
td:first-child, th:first-child {{ text-align: left; }}
</style>
<h1>{label}</h1><p>Values transcribed from the manuscript.</p>
<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>
"""
    (out / f"{name}.html").write_text(page, encoding="utf-8")


def _figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = _rows("figure_3")
    fig, panels = plt.subplots(2, 2, figsize=(10.5, 5.6), layout="constrained")
    colors = ("#627786", "#927249", "#2f7298", "#8b5d6c", "#285a47")
    for ax, metric in zip(panels.flat, ("SR", "MRR", "TE", "ETE")):
        selected = [r for r in rows if r["metric"] == metric]
        for i, (row, color) in enumerate(zip(selected, colors)):
            spread = float(row["weighted_sd"]) if row["weighted_sd"] else None
            ax.errorbar(float(row["weighted_mean"]), i, xerr=spread, fmt="o",
                        capsize=3, color=color)
        ax.set_yticks(range(len(selected)), [r["method"] for r in selected])
        ax.invert_yaxis()
        ax.set_xlabel(metric + (" (hops)" if metric in ("TE", "ETE") else ""))
        ax.grid(axis="x", alpha=0.25)
    fig.savefig(out / "figure_3.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "paper")
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, label in (("table_3", "Table 3"), ("table_s4", "Table S4"), ("table_s5", "Table S5")):
        _table(name, label, args.output_dir)
    if not args.tables_only:
        _figure(args.output_dir)


if __name__ == "__main__":
    main()
