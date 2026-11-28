import argparse
import csv
import json
from pathlib import Path

import cv2

from make_submission import write_submission
from src.data import load_image, load_training_split, read_metadata
from src.evaluation import evaluate_predictions, parse_time
from src.localization import locate_clock_details
from src.time_reading import read_time


output_dir = Path(__file__).resolve().parent / "outputs"


def predict_images(rows, split):
    results = []
    for index, row in enumerate(rows, 1):
        result = {"ID": row["ID"], "time": None, "status": "clock_not_found",
                  "cx": "", "cy": "", "radius": "", "method": "", "error": ""}
        try:
            image = load_image(row["ID"], split)
            clock = locate_clock_details(image)
            if clock is not None:
                for key in ("cx", "cy", "radius", "method"):
                    result[key] = clock[key]
                circle = (clock["cx"], clock["cy"], clock["radius"])
                result["time"] = read_time(image, circle)
                result["status"] = "read" if result["time"] is not None else "hands_not_found"
        except (OSError, ValueError, cv2.error) as error:
            result["status"] = "error"
            result["error"] = str(error)
        results.append(result)
        print(f"{split} {index}/{len(rows)}: {row['ID']} - {result['time'] or result['status']}",
              flush=True)
    return results


def save_results(name, results):
    with (output_dir / f"{name}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def main(fallback_time=None):
    if fallback_time is not None:
        parse_time(fallback_time)
    output_dir.mkdir(parents=True, exist_ok=True)
    development, validation = load_training_split()
    summary = {}
    for name, rows in (("development", development), ("validation", validation)):
        results = predict_images(rows, "train")
        for row, result in zip(rows, results):
            result["actual"] = row["time"]
        save_results(name, results)
        predictions = [result["time"] for result in results]
        targets = [row["time"] for row in rows]
        metrics = evaluate_predictions(predictions, targets)
        summary[name] = {"readings": metrics}
        print(f"{name}: score {metrics['accuracy_with_tolerance']:.4f}, "
              f"{metrics['failed']}/{metrics['total']} unread")
        if fallback_time is not None:
            filled = [time if time is not None else fallback_time for time in predictions]
            summary[name]["with_fallback"] = evaluate_predictions(filled, targets)

    results = predict_images(read_metadata("test"), "test")
    predictions = []
    for result in results:
        result["submission_time"] = result["time"] if result["time"] is not None else fallback_time
        predictions.append({"ID": result["ID"], "time": result["submission_time"]})
    save_results("test", results)
    unread = sum(result["time"] is None for result in results)
    summary["test"] = {"total": len(results), "unread": unread, "fallback_time": fallback_time}
    with (output_dir / "pipeline_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")

    if unread and fallback_time is None:
        print(f"No submission written: {unread} test images have no reading. "
              "Use --fallback-time HH:MM to fill missing readings with a fixed time. "
              "Any existing submission.csv is from an earlier run.")
    else:
        path = write_submission(predictions)
        print(f"Saved {path} ({unread} missing readings filled with {fallback_time})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read clocks, evaluate times and write a submission.")
    parser.add_argument("--fallback-time", help="Fixed HH:MM time for unread clocks; omitted by default")
    args = parser.parse_args()
    main(args.fallback_time)
