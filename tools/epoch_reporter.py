"""Stream epoch-level summaries from training log into a compact report file."""

from __future__ import annotations

import argparse
import ast
import re
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitor training log and emit epoch summaries.")
    parser.add_argument("--train-log", type=Path, required=True, help="Path to verbose training log.")
    parser.add_argument("--report-log", type=Path, required=True, help="Path to write epoch summaries.")
    parser.add_argument("--total-epochs", type=int, required=True, help="Configured total epochs.")
    parser.add_argument("--poll-seconds", type=float, default=10.0, help="Polling interval seconds.")
    return parser.parse_args()


def extract_epoch_metrics(text: str) -> dict[int, dict[str, dict[str, float]]]:
    """Extract train/eval metrics by epoch from log text."""

    normalized = text.replace("\r", "\n")
    train_pat = re.compile(r"Epoch\s+(\d+)\s+train metrics:\s*(\{.*?\})")
    eval_pat = re.compile(r"Epoch\s+(\d+)\s+eval metrics:\s*(\{.*?\})")

    result: dict[int, dict[str, dict[str, float]]] = {}

    for epoch_text, metrics_text in train_pat.findall(normalized):
        epoch = int(epoch_text)
        metrics = ast.literal_eval(metrics_text)
        result.setdefault(epoch, {})["train"] = metrics

    for epoch_text, metrics_text in eval_pat.findall(normalized):
        epoch = int(epoch_text)
        metrics = ast.literal_eval(metrics_text)
        result.setdefault(epoch, {})["eval"] = metrics

    return result


def main() -> None:
    args = parse_args()
    args.report_log.parent.mkdir(parents=True, exist_ok=True)

    reported: set[int] = set()
    with args.report_log.open("a", encoding="utf-8") as report_fp:
        report_fp.write(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] monitor_start total_epochs={args.total_epochs} "
            f"train_log={args.train_log}\n"
        )
        report_fp.flush()

        while True:
            if not args.train_log.exists():
                time.sleep(args.poll_seconds)
                continue

            text = args.train_log.read_text(encoding="utf-8", errors="ignore")
            by_epoch = extract_epoch_metrics(text)

            for epoch in sorted(by_epoch):
                if epoch in reported:
                    continue
                if "train" not in by_epoch[epoch] or "eval" not in by_epoch[epoch]:
                    continue

                train_metrics = by_epoch[epoch]["train"]
                eval_metrics = by_epoch[epoch]["eval"]
                frame_auc = float(eval_metrics.get("frame_auc", float("nan")))
                loss_total = float(train_metrics.get("loss_total", float("nan")))
                line = (
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"epoch={epoch}/{args.total_epochs} "
                    f"loss_total={loss_total:.6f} frame_auc={frame_auc:.6f} "
                    f"mean_clip_anomaly={float(eval_metrics.get('mean_clip_anomaly_score', float('nan'))):.6f}\n"
                )
                report_fp.write(line)
                report_fp.flush()
                reported.add(epoch)

            if reported and max(reported) >= args.total_epochs:
                report_fp.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] monitor_done\n")
                report_fp.flush()
                break

            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
