from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import logging
import os
import warnings

import numpy as np
import pandas as pd
import pretty_midi
from tqdm import tqdm

from src.utils.cache_hash import group_hash
from src.utils.paths import CACHE_DIR, MUSICNET_NPZ_PATH, RAW_MIDI_DIR
from src.config import SR, SEGMENT_DURATION, MIN_LAST_DURATION

logger = logging.getLogger(__name__)

LABEL_SPLIT_DIRS = ("train_labels", "test_labels")

# fixed GM instrument program ids present in MusicNet
INSTRUMENTS = [1, 7, 41, 42, 43, 44, 61, 69, 71, 72, 74]

# piano-roll pitch bounds (standard 88-key piano: A0=21 .. C8=108)
PIANO_ROLL_MIN_NOTE = 21
PIANO_ROLL_N_PITCHES = 88

_BASE_NOTE_BEATS = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "sixteenth": 0.25,
    "thirty second": 0.125,
    "sixty fourth": 0.0625,
    "hundred twenty eighth": 0.03125,
}

_WORKER_MIDI_NPZ = None


def _parse_note_value_beats(note_value):
    """Parse MusicNet IntervalTree note_value strings (e.g. 'Dotted Eighth', 'Tied Quarter-Sixteenth',
    'Triplet Sixteenth') into duration in quarter-note beats."""
    if not isinstance(note_value, str):
        return 0.0
    text = note_value.strip().lower()
    if not text or text == "unknown":
        return 0.0
    if text.startswith("tied "):
        return sum(_parse_note_value_beats(part) for part in text[5:].split("-"))
    if text.startswith("double dotted "):
        return 1.75 * _parse_note_value_beats(text[len("double dotted "):])
    if text.startswith("dotted "):
        return 1.5 * _parse_note_value_beats(text[len("dotted "):])
    if text == "triplet":
        return 1.0 / 3.0
    if text.startswith("triplet "):
        return (2.0 / 3.0) * _parse_note_value_beats(text[len("triplet "):])
    return _BASE_NOTE_BEATS.get(text, 0.0)


def _find_labels_path(labels_dir, composition_id):
    for split_dir in LABEL_SPLIT_DIRS:
        path = os.path.join(labels_dir, split_dir, f"{composition_id}.csv")
        if os.path.exists(path):
            return path

    raise FileNotFoundError(f"No label file for composition_id={composition_id} under {labels_dir}")


def _find_labels_path_optional(labels_dir, composition_id):
    if labels_dir is None:
        return None
    for split_dir in LABEL_SPLIT_DIRS:
        path = os.path.join(labels_dir, split_dir, f"{composition_id}.csv")
        if os.path.exists(path):
            return path
    return None


def _load_notes(labels_dir, composition_id, npz_archive=None):
    """Load note annotations from MusicNet label CSV or fallback to musicnet.npz IntervalTree."""
    csv_path = _find_labels_path_optional(labels_dir, composition_id)
    if csv_path is not None:
        return pd.read_csv(csv_path)

    if npz_archive is not None:
        _, tree = npz_archive[str(composition_id)]
        rows = [
            (
                it.begin,
                it.end,
                int(it.data[0]),
                int(it.data[1]),
                float(it.data[3]),
                _parse_note_value_beats(it.data[4]),
            )
            for it in tree
        ]
        return pd.DataFrame(
            rows,
            columns=["start_time", "end_time", "instrument", "note", "start_beat", "end_beat"],
        )

    raise FileNotFoundError(
        f"No label file for composition_id={composition_id} under {labels_dir} "
        f"and no fallback archive {MUSICNET_NPZ_PATH}"
    )


def _find_raw_midi_path(composer, composition_id):
    matches = glob.glob(os.path.join(RAW_MIDI_DIR, composer, f"{composition_id}_*.mid"))
    return matches[0] if matches else None


def _load_raw_notes(composer, composition_id):
    """All notes (across instruments) from the original .mid file, as (start_sec, velocity) pairs -
    used for velocity/dynamics features that aren't in the MusicNet label CSVs."""
    path = _find_raw_midi_path(composer, composition_id)

    if path is None:
        return np.empty((0, 2))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pm = pretty_midi.PrettyMIDI(path)
    except Exception as exc:
        logger.warning("Failed to parse MIDI %s: %s", path, exc)
        return np.empty((0, 2))

    notes = [
        (note.start, note.velocity)
        for instrument in pm.instruments
        for note in instrument.notes
    ]

    return np.array(notes, dtype=np.float32) if notes else np.empty((0, 2))


def extract_velocity_features(raw_notes, start_sec, end_sec):
    if len(raw_notes) == 0:
        return [0.0, 0.0, 0.0]

    mask = (raw_notes[:, 0] >= start_sec) & (raw_notes[:, 0] < end_sec)
    velocities = raw_notes[mask, 1]

    if len(velocities) == 0:
        return [0.0, 0.0, 0.0]

    return [float(np.mean(velocities)), float(np.std(velocities)), float(velocities.max() - velocities.min())]


def midi_feature_names():
    names = [
        "note_density", "pitch_mean", "pitch_std", "pitch_range",
        "interval_mean", "interval_std", "interval_abs_mean",
        "prop_ascending", "prop_descending", "prop_repeated",
        "prop_interval_unison", "prop_interval_step", "prop_interval_third", "prop_interval_leap",
        "ioi_mean", "ioi_std",
        "duration_beats_mean", "duration_beats_std",
        "duration_samples_mean", "duration_samples_std",
        "n_instruments", "mean_chord_size", "max_chord_size", "prop_monophonic",
        "chord_spread_mean", "chord_spread_std",
        "on_beat_ratio",
        "prop_register_low", "prop_register_mid", "prop_register_high",
    ]
    names += [f"pitch_class_{i}" for i in range(12)]
    names += [f"instrument_{i}" for i in INSTRUMENTS]
    names += ["velocity_mean", "velocity_std", "velocity_range"]
    return names


def extract_midi_features(notes, window_seconds=SEGMENT_DURATION, velocity_features=None):
    notes = notes.sort_values("start_time")
    pitches = notes["note"].to_numpy()

    # melodic intervals need time order, not pitch order
    intervals = np.diff(pitches)
    abs_intervals = np.abs(intervals)

    ioi = np.diff(notes["start_time"].to_numpy()) / SR

    duration_beats = notes["end_beat"].to_numpy()  # end_beat is actually note duration in beats, not a position
    duration_samples = (notes["end_time"] - notes["start_time"]).to_numpy()

    pitch_class_hist = np.bincount(pitches % 12, minlength=12) / len(pitches)

    instrument_counts = notes["instrument"].value_counts()
    instrument_hist = np.array([instrument_counts.get(i, 0) for i in INSTRUMENTS]) / len(notes)

    chords = notes.groupby("start_time")["note"]
    chord_sizes = chords.size().to_numpy()
    chord_spread = (chords.max() - chords.min()).to_numpy()

    on_beat_ratio = np.mean(np.abs(notes["start_beat"] % 1.0) < 0.05)
    register = np.digitize(pitches, bins=[55, 72])  # 0=low, 1=mid, 2=high

    features = [
        len(notes) / window_seconds,
        np.mean(pitches), np.std(pitches),
        pitches.max() - pitches.min(),
        np.mean(intervals) if len(intervals) else 0.0,
        np.std(intervals) if len(intervals) else 0.0,
        np.mean(abs_intervals) if len(intervals) else 0.0,
        np.mean(intervals > 0) if len(intervals) else 0.0,
        np.mean(intervals < 0) if len(intervals) else 0.0,
        np.mean(intervals == 0) if len(intervals) else 0.0,
        np.mean(abs_intervals == 0) if len(intervals) else 0.0,
        np.mean((abs_intervals >= 1) & (abs_intervals <= 2)) if len(intervals) else 0.0,
        np.mean((abs_intervals >= 3) & (abs_intervals <= 4)) if len(intervals) else 0.0,
        np.mean(abs_intervals >= 5) if len(intervals) else 0.0,
        np.mean(ioi) if len(ioi) else 0.0,
        np.std(ioi) if len(ioi) else 0.0,
        np.mean(duration_beats), np.std(duration_beats),
        np.mean(duration_samples), np.std(duration_samples),
        notes["instrument"].nunique(),
        np.mean(chord_sizes), np.max(chord_sizes), np.mean(chord_sizes == 1),
        np.mean(chord_spread), np.std(chord_spread),
        on_beat_ratio,
        np.mean(register == 0), np.mean(register == 1), np.mean(register == 2),
    ]
    features.extend(pitch_class_hist)
    features.extend(instrument_hist)
    features.extend(velocity_features if velocity_features is not None else [0.0, 0.0, 0.0])

    return np.array(features, dtype=np.float32)


def _init_midi_npz_worker(npz_path):
    global _WORKER_MIDI_NPZ
    if npz_path is not None and os.path.exists(npz_path):
        _WORKER_MIDI_NPZ = np.load(npz_path, encoding="latin1", allow_pickle=True)


def _extract_recording_midi_features(task):
    composition_id, composer, work_id, seconds, labels_dir, sr, segment_length, min_last_length, npz_path = task
    npz_archive = _WORKER_MIDI_NPZ
    close_local = False
    if _find_labels_path_optional(labels_dir, composition_id) is None and npz_archive is None and npz_path:
        npz_archive = np.load(npz_path, encoding="latin1", allow_pickle=True)
        close_local = True

    try:
        notes = _load_notes(labels_dir, composition_id, npz_archive=npz_archive)
    finally:
        if close_local and npz_archive is not None:
            npz_archive.close()

    raw_notes = _load_raw_notes(composer, composition_id)
    total_length = int(seconds * sr)

    X_rec, y_rec, g_rec = [], [], []
    for start in range(0, total_length, segment_length):
        end = min(start + segment_length, total_length)
        if end - start < min_last_length:
            continue

        segment_notes = notes[(notes["start_time"] >= start) & (notes["start_time"] < end)]
        if len(segment_notes) < 2:
            continue

        velocity_features = extract_velocity_features(raw_notes, start / sr, end / sr)
        X_rec.append(
            extract_midi_features(
                segment_notes,
                window_seconds=(end - start) / sr,
                velocity_features=velocity_features,
            )
        )
        y_rec.append(composer)
        g_rec.append(work_id)

    return X_rec, y_rec, g_rec


def make_midi_dataset(
    metadata_split,
    labels_dir,
    sr=SR,
    segment_duration=SEGMENT_DURATION,
    min_last_duration=MIN_LAST_DURATION,
    use_cache=True,
    n_jobs=1,
    npz_path=MUSICNET_NPZ_PATH,
):
    """Extract and cache the 56 handcrafted MIDI features per segment.
    Reads MusicNet label CSVs when available, falling back to musicnet.npz IntervalTrees."""
    ids = sorted(metadata_split["id"].astype(str).tolist())
    has_raw_midis = os.path.isdir(RAW_MIDI_DIR)
    if not has_raw_midis:
        logger.warning(
            "RAW_MIDI_DIR (%s) not found; velocity features will default to 0.0.",
            RAW_MIDI_DIR,
        )

    code_hash = group_hash(
        extract_midi_features,
        extract_velocity_features,
        _parse_note_value_beats,
        INSTRUMENTS,
        SR,
        has_raw_midis,
    )
    key = f"midi_features|{sr}|{segment_duration}|{min_last_duration}|{code_hash}|{','.join(ids)}"
    cache_path = CACHE_DIR / f"midi_features_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"

    if use_cache and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached["X"], cached["y"], cached["groups"]

    segment_length = sr * segment_duration
    min_last_length = sr * min_last_duration
    npz_path_str = str(npz_path) if npz_path is not None and os.path.exists(npz_path) else None

    tasks = [
        (
            row["id"],
            row["composer"],
            row["work_id"],
            row["seconds"],
            labels_dir,
            sr,
            segment_length,
            min_last_length,
            npz_path_str,
        )
        for _, row in metadata_split.iterrows()
    ]

    X, y, groups = [], [], []
    workers = os.cpu_count() if n_jobs == -1 else max(1, int(n_jobs))

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_init_midi_npz_worker,
            initargs=(npz_path_str,),
        ) as executor:
            for X_rec, y_rec, g_rec in tqdm(
                executor.map(_extract_recording_midi_features, tasks),
                total=len(tasks),
                desc=f"Processing MIDI labels ({min(workers, len(tasks))} workers)",
            ):
                X.extend(X_rec)
                y.extend(y_rec)
                groups.extend(g_rec)
    else:
        npz_archive = (
            np.load(npz_path_str, encoding="latin1", allow_pickle=True)
            if npz_path_str is not None
            else None
        )
        try:
            for task in tqdm(tasks, total=len(tasks), desc="Processing MIDI labels"):
                composition_id, composer, work_id, seconds = task[0], task[1], task[2], task[3]
                notes = _load_notes(labels_dir, composition_id, npz_archive=npz_archive)
                raw_notes = _load_raw_notes(composer, composition_id)
                total_length = int(seconds * sr)

                for start in range(0, total_length, segment_length):
                    end = min(start + segment_length, total_length)
                    if end - start < min_last_length:
                        continue

                    segment_notes = notes[(notes["start_time"] >= start) & (notes["start_time"] < end)]
                    if len(segment_notes) < 2:
                        continue

                    velocity_features = extract_velocity_features(raw_notes, start / sr, end / sr)
                    X.append(
                        extract_midi_features(
                            segment_notes,
                            window_seconds=(end - start) / sr,
                            velocity_features=velocity_features,
                        )
                    )
                    y.append(composer)
                    groups.append(work_id)
        finally:
            if npz_archive is not None:
                npz_archive.close()

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    groups = np.array(groups)

    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez(cache_path, X=X, y=y, groups=groups)

    return X, y, groups


def extract_piano_roll(notes, start_sample, end_sample, sr=SR, fps=10, raw_notes=None):
    """Build a 3-channel (3, 88, T) piano-roll tensor for one segment:
      - channel 0: note sustain / activation (0 or 1)
      - channel 1: note onset (1 at starting frame)
      - channel 2: normalized velocity in [0, 1] (from raw .mid if available, else 0.5 on active frames)
    """
    duration_sec = (end_sample - start_sample) / sr
    n_frames = max(1, int(round(duration_sec * fps)))
    roll = np.zeros((3, PIANO_ROLL_N_PITCHES, n_frames), dtype=np.float32)

    default_vel = 0.5
    if raw_notes is not None and len(raw_notes) > 0:
        start_sec = start_sample / sr
        end_sec = end_sample / sr
        mask = (raw_notes[:, 0] >= start_sec) & (raw_notes[:, 0] < end_sec)
        if np.any(mask):
            default_vel = float(np.clip(np.mean(raw_notes[mask, 1]) / 127.0, 0.0, 1.0))

    starts = notes["start_time"].to_numpy()
    ends = notes["end_time"].to_numpy()
    pitches = notes["note"].to_numpy()

    for s_samp, e_samp, pitch in zip(starts, ends, pitches):
        p_idx = int(pitch) - PIANO_ROLL_MIN_NOTE
        if p_idx < 0 or p_idx >= PIANO_ROLL_N_PITCHES:
            continue

        f_start = int(np.floor(((max(s_samp, start_sample) - start_sample) / sr) * fps))
        f_end = int(np.ceil(((min(e_samp, end_sample) - start_sample) / sr) * fps))
        f_start = max(0, min(n_frames - 1, f_start))
        f_end = max(f_start + 1, min(n_frames, f_end))

        roll[0, p_idx, f_start:f_end] = 1.0
        if s_samp >= start_sample:
            roll[1, p_idx, f_start] = 1.0
        roll[2, p_idx, f_start:f_end] = default_vel

    return roll


def make_midi_dataset_nn(
    metadata_split,
    labels_dir,
    sr=SR,
    segment_duration=SEGMENT_DURATION,
    min_last_duration=MIN_LAST_DURATION,
    fps=10,
    use_cache=True,
    npz_path=MUSICNET_NPZ_PATH,
):
    """Build and cache a 4D piano-roll dataset (N, 3, 88, T) for CNN/CRNN MIDI models.
    Always returns numpy arrays (X, y, groups) on both cache hit and cache miss, with a cache
    key completely separate from make_midi_dataset()."""
    ids = sorted(metadata_split["id"].astype(str).tolist())
    has_raw_midis = os.path.isdir(RAW_MIDI_DIR)
    code_hash = group_hash(
        extract_piano_roll,
        PIANO_ROLL_MIN_NOTE,
        PIANO_ROLL_N_PITCHES,
        fps,
        has_raw_midis,
    )
    key = f"midi_pianoroll|{sr}|{segment_duration}|{min_last_duration}|{fps}|{code_hash}|{','.join(ids)}"
    cache_path = CACHE_DIR / f"midi_pianoroll_{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"

    if use_cache and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return cached["X"], cached["y"], cached["groups"]

    X, y, groups = [], [], []
    segment_length = sr * segment_duration
    min_last_length = sr * min_last_duration
    npz_path_str = str(npz_path) if npz_path is not None and os.path.exists(npz_path) else None
    npz_archive = (
        np.load(npz_path_str, encoding="latin1", allow_pickle=True)
        if npz_path_str is not None
        else None
    )

    try:
        for _, row in tqdm(
            metadata_split.iterrows(),
            total=len(metadata_split),
            desc="Processing MIDI piano-rolls",
        ):
            notes = _load_notes(labels_dir, row["id"], npz_archive=npz_archive)
            raw_notes = _load_raw_notes(row["composer"], row["id"])
            total_length = int(row["seconds"] * sr)

            for start in range(0, total_length, segment_length):
                end = min(start + segment_length, total_length)
                if end - start < min_last_length:
                    continue

                # Include notes sounding inside [start, end), including sustained notes
                segment_notes = notes[(notes["end_time"] > start) & (notes["start_time"] < end)]
                if len(segment_notes) < 2:
                    continue

                X.append(extract_piano_roll(segment_notes, start, end, sr=sr, fps=fps, raw_notes=raw_notes))
                y.append(row["composer"])
                groups.append(row["work_id"])
    finally:
        if npz_archive is not None:
            npz_archive.close()

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    groups = np.array(groups)

    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y, groups=groups)

    return X, y, groups
