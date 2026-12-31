"""Export the Rank-1 errors produced by the CSCZED single-view gallery protocol."""

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import mkdtemp

import numpy as np


COUNT_FIELDS = ("comparisons", "rank1_errors", "wrong_id", "missing_true_gallery")
ERROR_FIELDS = (
    "condition", "scenario", "reason", "true_id", "probe_sequence", "probe_view",
    "probe_dir", "probe_index", "gallery_view", "predicted_id", "predicted_sequence",
    "predicted_dir", "predicted_index", "predicted_distance", "closest_true_dir",
    "closest_true_index", "closest_true_distance", "true_minus_predicted_distance",
    "true_rank_min", "true_distance_tie_count", "gallery_size", "finite_distances",
)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


class CSCZEDErrorExport:
    def __init__(self, directory, labels, sequences, views, metric):
        self.directory = Path(directory).expanduser()
        self.labels = np.asarray(labels)
        self.sequences = np.asarray(sequences)
        self.views = np.asarray(views)
        self.metric = metric
        self.counts = np.zeros((len(self.labels), len(COUNT_FIELDS)), dtype=np.int64)
        self.errors = []

    def sample_dir(self, index):
        return str(PurePosixPath(
            str(self.labels[index]), str(self.sequences[index]), str(self.views[index])
        ))

    def collect(self, condition, scenario, probe_rows, gallery_rows, rank1, correct, dist):
        """Use the evaluator's prediction and correctness, including its tie selection."""
        self.counts[probe_rows, 0] += 1
        misses = np.flatnonzero(~correct)
        if not misses.size:
            return

        gallery_positions = defaultdict(list)
        for column, index in enumerate(gallery_rows):
            gallery_positions[self.labels[index]].append(column)

        self.counts[probe_rows[misses], 1] += 1
        # Copy only failed probes from the distance tensor, in bounded batches.
        for offset in range(0, misses.size, 256):
            batch = misses[offset:offset + 256]
            distance_rows = dist[batch.tolist()].detach().cpu().numpy()
            for probe_position, distances in zip(batch, distance_rows):
                probe_index = int(probe_rows[probe_position])
                true_id = self.labels[probe_index]
                predicted_column = int(rank1[probe_position])
                predicted_index = int(gallery_rows[predicted_column])
                predicted_distance = float(distances[predicted_column])
                true_columns = gallery_positions.get(true_id)
                finite = bool(np.isfinite(distances).all())

                if true_columns:
                    reason = "wrong_id"
                    self.counts[probe_index, 2] += 1
                else:
                    reason = "missing_true_gallery"
                    self.counts[probe_index, 3] += 1

                true_dir = true_index = true_distance = gap = rank = ties = None
                if true_columns and finite:
                    closest_true_column = true_columns[int(np.argmin(distances[true_columns]))]
                    true_index = int(gallery_rows[closest_true_column])
                    true_dir = self.sample_dir(true_index)
                    true_distance = float(distances[closest_true_column])
                    gap = true_distance - predicted_distance
                    rank = int(np.count_nonzero(distances < true_distance)) + 1
                    ties = int(np.count_nonzero(distances == true_distance))

                self.errors.append((
                    condition, scenario, reason, str(true_id), str(self.sequences[probe_index]),
                    str(self.views[probe_index]), self.sample_dir(probe_index), probe_index,
                    str(self.views[predicted_index]), str(self.labels[predicted_index]),
                    str(self.sequences[predicted_index]), self.sample_dir(predicted_index),
                    predicted_index, predicted_distance, true_dir, true_index, true_distance,
                    gap, rank, ties, len(gallery_rows), finite,
                ))

    def summary_rows(self, by_sequence):
        groups = defaultdict(lambda: np.zeros(len(COUNT_FIELDS), dtype=np.int64))
        for index in np.flatnonzero(self.counts[:, 0]):
            identity = str(self.labels[index])
            key = (identity, str(self.sequences[index]), str(self.views[index])) if by_sequence else (identity,)
            groups[key] += self.counts[index]
        ordered = sorted(groups.items(), key=lambda item: (-int(item[1][1]), item[0]))
        for key, counts in ordered:
            comparisons, errors = counts[:2]
            yield (*key, *map(int, counts), round(100 * errors / comparisons, 6))

    def write(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = Path(mkdtemp(prefix=f"CSCZED_{stamp}_", dir=self.directory))
        write_csv(output / "rank1_errors.csv", ERROR_FIELDS, self.errors)
        write_csv(output / "by_id.csv", ("true_id", *COUNT_FIELDS, "error_rate_pct"),
                  self.summary_rows(by_sequence=False))
        write_csv(output / "by_sequence.csv",
                  ("true_id", "probe_sequence", "probe_view", *COUNT_FIELDS, "error_rate_pct"),
                  self.summary_rows(by_sequence=True))
        manifest = {
            "dataset": "CSCZED",
            "metric": self.metric,
            "gallery_sequence": "NM-traj_2_1",
            "exclude_identical_views": True,
            "comparison_unit": "one probe sample against one gallery view",
            "totals": dict(zip(COUNT_FIELDS, map(int, self.counts.sum(axis=0)))),
            "probe_samples": int(np.count_nonzero(self.counts[:, 0])),
            "probe_samples_with_errors": int(np.count_nonzero(self.counts[:, 1])),
            "rank_definition": "true_rank_min = 1 + count of gallery distances strictly below the best true distance",
            "paths": "sample directories relative to the dataset root",
        }
        with (output / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        return output
