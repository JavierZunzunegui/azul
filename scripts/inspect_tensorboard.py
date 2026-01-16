#!/usr/bin/env python3
"""
Inspect TensorBoard metrics from training runs.

Usage:
    python scripts/inspect_tensorboard.py [event_file_path]

If no path is provided, searches for the latest event file in runs/
"""

import os
import sys
from tensorboard.backend.event_processing import event_accumulator  # type: ignore[import-untyped]


def analyze_metrics(event_file_path):
    """Load and analyze TensorBoard metrics."""
    ea = event_accumulator.EventAccumulator(event_file_path)
    ea.Reload()

    # Get all available metrics
    print("Available metrics:", ea.Tags()['scalars'])
    print("\n" + "="*60 + "\n")

    # Extract and display each metric
    for tag in ea.Tags()['scalars']:
        events = ea.Scalars(tag)
        print(f"\n{tag}:")
        print(f"  First value: {events[0].value:.6f} (step {events[0].step})")
        print(f"  Last value: {events[-1].value:.6f} (step {events[-1].step})")
        print(f"  Total points: {len(events)}")

        # Show trend (simple comparison)
        if len(events) > 10:
            early_avg = sum(e.value for e in events[:10]) / 10
            late_avg = sum(e.value for e in events[-10:]) / 10
            change = ((late_avg - early_avg) / abs(early_avg)) * 100 if early_avg != 0 else 0
            print(f"  Early avg (first 10): {early_avg:.6f}")
            print(f"  Late avg (last 10): {late_avg:.6f}")
            print(f"  Change: {change:+.2f}%")


def find_latest_event_file(runs_dir='runs'):
    """Find the most recent TensorBoard event file."""
    event_files = []
    for root, dirs, files in os.walk(runs_dir):
        for file in files:
            if file.startswith('events.out.tfevents'):
                event_files.append(os.path.join(root, file))

    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found in {runs_dir}")

    # Return the most recently modified file
    return max(event_files, key=os.path.getmtime)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        event_path = sys.argv[1]
    else:
        # Auto-detect latest event file
        event_path = find_latest_event_file()
        print(f"Auto-detected event file: {event_path}\n")

    if not os.path.exists(event_path):
        print(f"Error: File not found: {event_path}")
        sys.exit(1)

    analyze_metrics(event_path)
