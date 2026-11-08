"""Explicit coursework event metrics. No predictions are treated as observations."""
from collections import Counter

import numpy as np

from tracker import assign, iou


def associate(truth, tracks, threshold=0.2):
    """One-to-one IoU association, independent of the evaluated tracker's gate."""
    cost = np.array([[1-iou(g["box"], t.box) for t in tracks] for g in truth], dtype=float).reshape(len(truth), len(tracks))
    return {truth[i]["object_id"]: tracks[j].id
            for i,j in assign(cost, cost <= 1-threshold, "hungarian")}


def count_runs(values, minimum):
    """Count maximal True runs reaching a threshold, once per run."""
    count, run = 0, 0
    for value in values:
        run = run+1 if value else 0
        if run == minimum:
            count += 1
    return count


def score_event(rows):
    """Rows: frame, object_id, track_id, excluded (>=50% occluded).

    First stable five-frame ID establishes the baseline per object/event.
    Changes must persist five consecutive eligible frames. Missing/occluded
    frames break persistence; excluded frames also break failure runs.
    """
    objects = sorted({r["object_id"] for r in rows})
    switches = failures = retained = eligible = excluded = 0
    for obj in objects:
        sequence = sorted((r for r in rows if r["object_id"] == obj), key=lambda r:r["frame"])
        stable, candidate, streak, gap = None, None, 0, 0
        last_frame = None
        for row in sequence:
            if last_frame is not None and row["frame"] != last_frame+1:
                candidate, streak, gap = None, 0, 0
            last_frame = row["frame"]
            if row["excluded"]:
                excluded += 1
                candidate, streak, gap = None, 0, 0
                continue
            eligible += 1
            identity = row["track_id"]
            if identity is None:
                gap += 1
                if gap == 10:
                    failures += 1
                candidate, streak = None, 0
                continue
            retained += 1
            gap = 0
            if identity == stable:
                candidate, streak = None, 0
                continue
            streak = streak+1 if identity == candidate else 1
            candidate = identity
            if streak == 5:
                if stable is not None:
                    switches += 1
                stable, candidate, streak = identity, None, 0
    return {"id_switches":switches,"tracking_failures":failures,"eligible_object_frames":eligible,
            "retained_object_frames":retained,"excluded_object_frames":excluded,
            "retention_rate":retained/eligible if eligible else 0}
