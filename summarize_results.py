"""Aggregate seqeval classification reports into one markdown comparison table."""

from __future__ import annotations

from pathlib import Path


RESULTS_DIR = Path("outputs/results")
SUMMARY_OUT = RESULTS_DIR / "ablation_summary.md"


def _experiment_name_from_file(path: Path) -> str:
    if path.name == "classification_report.txt":
        return "legacy"
    stem = path.stem
    suffix = "_classification_report"
    if stem.endswith(suffix):
        base = stem[: -len(suffix)].rstrip("_")
        return base if base else stem
    return stem


def _parse_classification_report(text: str) -> dict[str, float]:
    """Extract LOC/ORG/PER/macro avg F1 from seqeval classification_report body."""
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line_stripped = line.strip()
        if not line_stripped:
            continue
        parts = line_stripped.split()
        if len(parts) < 4:
            continue
        if parts[0] in ("LOC", "ORG", "PER") and parts[1][0].isdigit():
            metrics[parts[0]] = float(parts[3])
        elif parts[0] == "macro" and parts[1] == "avg":
            metrics["macro_avg"] = float(parts[4])
    return metrics


def _find_report_files(results_dir: Path) -> list[Path]:
    if not results_dir.is_dir():
        return []
    paths = sorted(results_dir.glob("*classification_report.txt"))
    return [p for p in paths if p.is_file()]


def _markdown_table(rows: list[tuple[str, dict[str, float]]]) -> str:
    header = (
        "| Experiment | LOC F1 | ORG F1 | PER F1 | Macro F1 |\n"
        "|------------|--------|--------|--------|----------|\n"
    )
    lines = [header]
    for name, m in rows:
        loc = m.get("LOC")
        org = m.get("ORG")
        per = m.get("PER")
        macro = m.get("macro_avg")

        def fmt(v: float | None) -> str:
            return f"{v:.4f}" if v is not None else ""

        lines.append(
            f"| {name} | {fmt(loc)} | {fmt(org)} | {fmt(per)} | {fmt(macro)} |\n"
        )
    return "".join(lines)


def main() -> None:
    files = _find_report_files(RESULTS_DIR)
    rows: list[tuple[str, dict[str, float]]] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        metrics = _parse_classification_report(text)
        exp = _experiment_name_from_file(path)
        rows.append((exp, metrics))

    preferred_order = [
        "baseline",
        "no_warmup",
        "no_weight_decay",
        "no_grad_clip",
        "no_early_stopping",
        "roberta",
        "high_dropout",
        "low_lr",
    ]
    order_index = {name: i for i, name in enumerate(preferred_order)}

    def sort_key(item: tuple[str, dict[str, float]]) -> tuple[int, str]:
        name = item[0]
        idx = order_index.get(name, len(preferred_order))
        return (idx, name)

    rows.sort(key=sort_key)

    table = _markdown_table(rows)
    print(table)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.write_text(table, encoding="utf-8")
    print(f"Wrote {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
