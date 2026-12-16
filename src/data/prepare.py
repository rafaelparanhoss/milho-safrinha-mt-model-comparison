"""Run one reference step or build the labelled patches and check them."""
import argparse

from src.data import labels, patches, quality, reference, split


def main():
    stages = {
        "split": lambda: split.main([]),
        "points": reference.subset_points,
        "proximity": reference.measure_proximity,
        "filter": reference.filter_polygons,
        "labels": lambda: labels.main([]),
        "patches": lambda: patches.main([]),
        "quality": lambda: quality.main([]),
    }
    groups = {"references": ("split", "points", "proximity", "filter"),
              "samples": ("labels", "patches", "quality")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*groups, *stages])
    args = parser.parse_args()
    for step in groups.get(args.stage, (args.stage,)):
        status = stages[step]()
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
