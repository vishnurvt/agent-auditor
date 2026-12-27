"""Write the labels made on the Label page to data/human_labels.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database import connect
from app.labeling import REFERENCE_PATH, build_items, expand_labels, load_labels
from app.recorded import load_recorded_runs
from app.runner import DATA_DIR

ABOUT = (
    "Labels for artifacts/llm_traces.json, made by hand on the Label page. The page hides the prompt version, "
    "the evaluator verdicts and the reference labels until every reply is labeled."
)


def main() -> None:
    items = build_items(load_recorded_runs(), load_labels(REFERENCE_PATH))
    with connect() as conn:
        labels = {row["example_id"]: dict(row) for row in conn.execute("SELECT * FROM labels")}
    missing = sum(item["id"] not in labels for item in items)
    if missing:
        raise SystemExit(f"{missing} of {len(items)} replies are not labeled yet.")
    rows = expand_labels(items, labels)
    path = DATA_DIR / "human_labels.json"
    lines = ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(f'{{\n "about": {json.dumps(ABOUT)},\n "labels": [\n{lines}\n ]\n}}\n', encoding="utf-8", newline="\n")
    print(f"Saved {len(items)} labels covering {len(rows)} replies to {path}")


if __name__ == "__main__":
    main()
