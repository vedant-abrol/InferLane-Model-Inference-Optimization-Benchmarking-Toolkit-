from __future__ import annotations

import html
from pathlib import Path

from .utils import read_jsonl


def render_dashboard(results_path: str | Path, output_path: str | Path) -> Path:
    records = read_jsonl(results_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_html(records), encoding="utf-8")
    return out


def _html(records: list[dict]) -> str:
    rows = "\n".join(_row(record) for record in records)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>InferLane Dashboard</title>
  <style>
    :root {{
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f7f8fa;
      color: #18202b;
    }}
    body {{ margin: 0; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 32px 20px; }}
    h1 {{ font-size: 28px; margin: 0 0 4px; letter-spacing: 0; }}
    p {{ margin: 0 0 24px; color: #5a6573; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #dfe3e8; }}
    th, td {{ padding: 12px 14px; border-bottom: 1px solid #e8ebef; text-align: left; font-size: 14px; }}
    th {{ color: #4b5563; background: #f0f3f6; font-weight: 650; }}
    tr:last-child td {{ border-bottom: 0; }}
    .pass {{ color: #127348; font-weight: 700; }}
    .fail {{ color: #ad2f2f; font-weight: 700; }}
    .num {{ font-variant-numeric: tabular-nums; }}
  </style>
</head>
<body>
  <main>
    <h1>InferLane Experiments</h1>
    <p>{len(records)} optimization and benchmark runs</p>
    <table>
      <thead>
        <tr>
          <th>Experiment</th>
          <th>Variant</th>
          <th>Backend</th>
          <th>Device</th>
          <th>Mean Latency</th>
          <th>Throughput</th>
          <th>Peak Memory</th>
          <th>Parity</th>
        </tr>
      </thead>
      <tbody>
        {rows}
      </tbody>
    </table>
  </main>
</body>
</html>
"""


def _row(record: dict) -> str:
    bench = record.get("benchmark", {})
    latency = bench.get("latency", {})
    parity = record.get("parity", {})
    passed = parity.get("passed")
    parity_class = "pass" if passed else "fail"
    parity_text = "pass" if passed else "fail"
    return f"""<tr>
  <td>{_esc(record.get("experiment", "unknown"))}</td>
  <td>{_esc(record.get("variant", "baseline"))}</td>
  <td>{_esc(bench.get("backend", "-"))}</td>
  <td>{_esc(bench.get("device", "-"))}</td>
  <td class="num">{_fmt(latency.get("mean_ms"))} ms</td>
  <td class="num">{_fmt(bench.get("throughput"))} img/s</td>
  <td class="num">{_fmt(bench.get("peak_memory_mb"))} MB</td>
  <td class="{parity_class}">{parity_text}</td>
</tr>"""


def _esc(value) -> str:
    return html.escape(str(value))


def _fmt(value) -> str:
    if value is None:
        return "-"
    return f"{float(value):.3f}"
