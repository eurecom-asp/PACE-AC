"""Export paper-style tables from completed evaluation directories."""

import argparse, csv
from pathlib import Path
from reporting import write, METRICS


def table(path, rows):
    fields = ["variant", *METRICS]

    def escape(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    def line(values):
        return " & ".join(escape(v) for v in values) + r" \\"

    content = [r"\begin{tabular}{lrrrrrrr}", line(fields), r"\hline"]
    for row in rows:
        content.append(
            line([row["variant"]] + [f"{float(row[k]):.4f}" for k in METRICS])
        )
    path.write_text("\n".join(content + [r"\end{tabular}"]) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    main = []
    acc = []
    for path in sorted(a.results_dir.rglob("overall_summary.csv")):
        for name, dest in [
            ("overall_summary.csv", main),
            ("per_accent_summary.csv", acc),
        ]:
            with (path.parent / name).open() as f:
                dest.extend(
                    dict(evaluation=str(path.parent.relative_to(a.results_dir)), **r)
                    for r in csv.DictReader(f)
                )
    if not main:
        raise ValueError("No completed evaluation summaries found")
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sweep = [r for r in main if "_g" in r["variant"]]
    write(out / "main_results.csv", main)
    write(out / "per_accent_results.csv", acc)
    if sweep:
        write(out / "gamma_sweep.csv", sweep)
    else:
        with (out / "gamma_sweep.csv").open("w") as f:
            csv.DictWriter(f, fieldnames=main[0]).writeheader()
    table(out / "main_results.tex", main)
    table(out / "gamma_sweep.tex", sweep)


if __name__ == "__main__":
    main()
