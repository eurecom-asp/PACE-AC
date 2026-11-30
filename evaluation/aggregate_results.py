"""Export paper-style tables from completed evaluation directories."""

import argparse
import csv
import re
from pathlib import Path
from reporting import write, METRICS


def table(path, rows):
    fields = [
        "evaluation",
        "variant",
        "profile",
        "uot_solver",
        "scored/total",
        *METRICS,
    ]

    def escape(value):
        special = {
            "&": r"\&",
            "%": r"\%",
            "_": r"\_",
            "#": r"\#",
            "$": r"\$",
            "{": r"\{",
            "}": r"\}",
            "\\": r"\textbackslash{}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        return "".join(special.get(char, char) for char in str(value))

    def line(values):
        return " & ".join(escape(v) for v in values) + r" \\"

    content = [r"\begin{tabular}{lllllrrrrrrr}", line(fields), r"\hline"]
    for row in rows:
        identity = [row.get(k) or "--" for k in fields[:4]]
        metrics = [f"{float(row[k]):.4f}" if row.get(k) else "--" for k in METRICS]
        content.append(
            line([*identity, f"{row['n_scored']}/{row['n_total']}", *metrics])
        )
    path.write_text("\n".join(content + [r"\end{tabular}"]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    all_rows = []
    accents = []
    for path in sorted(args.results_dir.rglob("overall_summary.csv")):
        for name, dest in [
            ("overall_summary.csv", all_rows),
            ("per_accent_summary.csv", accents),
        ]:
            with (path.parent / name).open() as stream:
                dest.extend(
                    dict(evaluation=str(path.parent.relative_to(args.results_dir)), **r)
                    for r in csv.DictReader(stream)
                )
    if not all_rows:
        raise ValueError("No completed evaluation summaries found")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    main_rows = []
    sweep = []
    for row in all_rows:
        target = (
            sweep if re.search(r"_g\d+(?:[.p]\d+)?$", row["variant"]) else main_rows
        )
        target.append(row)
    for name, rows in [("main_results", main_rows), ("gamma_sweep", sweep)]:
        if rows:
            write(out / (name + ".csv"), rows)
        else:
            with (out / (name + ".csv")).open("w") as stream:
                csv.DictWriter(stream, fieldnames=all_rows[0]).writeheader()
        table(out / (name + ".tex"), rows)
    write(out / "per_accent_results.csv", accents)


if __name__ == "__main__":
    main()
