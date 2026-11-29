from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
import logging
import time

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import SR, SEGMENT_DURATION, MIN_LAST_DURATION, MIN_WORKS_PER_COMPOSER
from src.utils.paths import CACHE_DIR, FEATURE_CACHE_DIR, METADATA_PATH, MUSICNET_NPZ_PATH
from src.utils.cache_hash import group_hash
from src.features import feature_engineering

logger = logging.getLogger(__file__)


AUDIO_SPLIT_DIRS = ("train_data", "test_data")


def filter_metadata(
    metadata,
    min_works_per_composer=MIN_WORKS_PER_COMPOSER,
    exclude_composers=None,
):
    """Return a filtered copy with a work_id for grouping movements of one work.

    Count distinct works (composer + composition), not recordings or movements.
    Keep composers with at least min_works_per_composer works, then optionally
    exclude named composers. Preserve the input's row order and index without
    modifying it. exclude_composers accepts a name or an iterable of names.
    """
    required_columns = {"id", "composer", "composition"}
    missing_columns = required_columns.difference(metadata.columns)
    if missing_columns:
        raise ValueError(f"Missing metadata columns: {', '.join(sorted(missing_columns))}")
    if min_works_per_composer < 1:
        raise ValueError("min_works_per_composer must be at least 1")

    metadata = metadata.copy()
    metadata["work_id"] = (
        metadata["composer"].astype(str)
        + " | "
        + metadata["composition"].astype(str)
    )

    work_counts = metadata.groupby("composer")["work_id"].nunique()
    valid_composers = work_counts[work_counts >= min_works_per_composer].index
    keep = metadata["composer"].isin(valid_composers)

    if exclude_composers is not None:
        if isinstance(exclude_composers, str):
            exclude_composers = [exclude_composers]
        keep &= ~metadata["composer"].isin(exclude_composers)

    return metadata.loc[keep].copy()


def load_metadata(
    metadata_path=METADATA_PATH,
    *,
    min_works_per_composer=MIN_WORKS_PER_COMPOSER,
    exclude_composers=None,
):
    """Read MusicNet metadata and apply filter_metadata, ready for dataset builders."""
    return filter_metadata(
        pd.read_csv(metadata_path),
        min_works_per_composer=min_works_per_composer,
        exclude_composers=exclude_composers,
    )


def make_work_level_dataset(X, y, groups):
    """Aggregate segment features into one mean/std feature vector per work.

    Return (X_work, y_work, work_ids), ordered by work ID.
    """
    X_work = []
    y_work = []
    work_ids = []

    for work_id in np.unique(groups):
        mask = groups == work_id
        X_segments = X[mask]
        y_segments = y[mask]

        mean_features = X_segments.mean(axis=0)
        std_features = X_segments.std(axis=0)
        work_features = np.concatenate([mean_features, std_features])

        X_work.append(work_features)
        y_work.append(y_segments[0])
        work_ids.append(work_id)

    return np.array(X_work), np.array(y_work), np.array(work_ids)


MUSICNET_NATIVE_SR = 44100
_WORKER_NPZ_ARCHIVE = None


def _find_audio_path(audio_dir, composition_id):
    """
    MusicNet recordings are split across train_data/ and test_data/ folders.
    Since data quantity is low - we use cross validation so we don't care for the splits,
    we collect the audio files from both sources and delay the split.
    """
    for split_dir in AUDIO_SPLIT_DIRS:
        path = os.path.join(audio_dir, split_dir, f"{composition_id}.wav")

        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"No audio file for composition_id={composition_id} under {audio_dir} "
        f"(looked in {AUDIO_SPLIT_DIRS})"
    )


def _find_audio_path_optional(audio_dir, composition_id):
    for split_dir in AUDIO_SPLIT_DIRS:
        path = os.path.join(audio_dir, split_dir, f"{composition_id}.wav")
        if os.path.exists(path):
            return path
    return None


def _load_audio_cached(path, composition_id, sr, use_cache=True, npz_archive=None):
    """Loads a recording waveform from cache, .wav file, or musicnet.npz archive."""
    cache_path = CACHE_DIR / f"audio_{composition_id}_{sr}.npy"

    if use_cache and os.path.exists(cache_path):
        logger.debug(f"Cache hit for {composition_id}. Loading it...")
        return np.load(cache_path)

    if path is not None and os.path.exists(path):
        logger.debug(f"Cache miss for {composition_id}. Loading it from .wav...")
        audio, _ = librosa.load(path, sr=sr)

        if use_cache:
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.save(cache_path, audio)

        logger.debug(f"Composition {composition_id} loaded and saved to cache.")
        return audio

    if npz_archive is not None:
        audio, _ = npz_archive[str(composition_id)]
        audio = np.asarray(audio, dtype=np.float32)
        if sr != MUSICNET_NATIVE_SR:
            audio = librosa.resample(audio, orig_sr=MUSICNET_NATIVE_SR, target_sr=sr)
        return audio

    raise FileNotFoundError(
        f"No audio file for composition_id={composition_id} (checked .wav path {path!r} "
        f"and archive {MUSICNET_NPZ_PATH})"
    )


def _init_npz_worker(npz_path):
    global _WORKER_NPZ_ARCHIVE
    if npz_path is not None and os.path.exists(npz_path):
        _WORKER_NPZ_ARCHIVE = np.load(npz_path, encoding="latin1", allow_pickle=True)


def _extract_recording_segments(task):
    composition_id, composer, work_id, audio_dir, sr, segment_length, min_last_length, missing_groups, use_cache, npz_path = task
    path = _find_audio_path_optional(audio_dir, composition_id)
    npz_archive = _WORKER_NPZ_ARCHIVE
    close_local = False
    if path is None and npz_archive is None and npz_path is not None and os.path.exists(npz_path):
        npz_archive = np.load(npz_path, encoding="latin1", allow_pickle=True)
        close_local = True

    try:
        audio = _load_audio_cached(path, composition_id, sr, use_cache=use_cache, npz_archive=npz_archive)
    finally:
        if close_local and npz_archive is not None:
            npz_archive.close()

    computed = {name: [] for name in missing_groups}
    computing_time = {name: 0.0 for name in missing_groups}
    context_time = 0.0
    y = []
    groups = []

    for start in range(0, len(audio), segment_length):
        segment = audio[start: min(start + segment_length, len(audio))]

        if len(segment) < min_last_length:
            continue

        if missing_groups:
            start_time_ = time.time()
            ctx = feature_engineering._build_context(segment, sr, needed_groups=missing_groups)
            context_time += time.time() - start_time_

            for name in missing_groups:
                start_time_ = time.time()
                values_fn, _ = feature_engineering.FEATURE_REGISTRY[name]
                computed[name].append(values_fn(ctx))
                computing_time[name] += time.time() - start_time_

        y.append(composer)
        groups.append(work_id)

    return computed, y, groups, context_time, computing_time


def make_dataset(
    metadata_split,
    audio_dir,
    sr=SR,
    segment_duration=SEGMENT_DURATION,
    min_last_duration=MIN_LAST_DURATION,
    use_cache=True,
    n_jobs=1,
    npz_path=MUSICNET_NPZ_PATH,
):
    """
    Caches each feature group separately.
    Adding, removing or editing one group in feature_engineering.FEATURE_REGISTRY
    only recomputes that group. Falls back to musicnet.npz when .wav files are absent.
    """
    ids = sorted(metadata_split["id"].astype(str).tolist())
    dataset_id = hashlib.sha1(
        f"{sr}|{segment_duration}|{min_last_duration}|{','.join(ids)}".encode()
    ).hexdigest()[:12]

    os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)

    group_paths = {}
    for name in feature_engineering.FEATURE_REGISTRY:
        h = group_hash(*feature_engineering.GROUP_DEPENDENCIES[name])
        group_paths[name] = FEATURE_CACHE_DIR / f"feature_{name}_v_{h}_{dataset_id}.npz"

    meta_path = FEATURE_CACHE_DIR / f"meta_{dataset_id}.npz"

    cached_groups = {}
    missing_groups = []

    for name, path in group_paths.items():
        if use_cache and os.path.exists(path):
            logger.info(f"Cache hit for feature group {name}. Loading cached values...")
            cached_groups[name] = np.load(path)["X"]
        else:
            logger.info(f"Cache miss from feature group {name}. Features will be regenerated...")
            missing_groups.append(name)

    if not missing_groups and use_cache and os.path.exists(meta_path):
        meta = np.load(meta_path, allow_pickle=True)
        X = np.concatenate(
            [cached_groups[name] for name in feature_engineering.FEATURE_REGISTRY], axis=1
        )
        logger.info("No cache misses. Loaded all data")
        return X, meta["y"], meta["groups"]

    computed = {name: [] for name in missing_groups}
    computing_time = {name: 0.0 for name in missing_groups}
    context_time = 0.0

    y = []
    groups = []

    segment_length = sr * segment_duration
    min_last_length = sr * min_last_duration

    npz_path_str = str(npz_path) if npz_path is not None and os.path.exists(npz_path) else None
    tasks = [
        (
            row["id"],
            row["composer"],
            row["work_id"],
            audio_dir,
            sr,
            segment_length,
            min_last_length,
            missing_groups,
            use_cache,
            npz_path_str,
        )
        for _, row in metadata_split.iterrows()
    ]

    workers = os.cpu_count() if n_jobs == -1 else max(1, int(n_jobs))

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=_init_npz_worker,
            initargs=(npz_path_str,),
        ) as executor:
            results_iter = tqdm(
                executor.map(_extract_recording_segments, tasks),
                total=len(tasks),
                desc=f"Processing (grouped, {min(workers, len(tasks))} workers)",
            )
            for rec_computed, rec_y, rec_groups, rec_ctx_t, rec_comp_t in results_iter:
                context_time += rec_ctx_t
                for name in missing_groups:
                    computed[name].extend(rec_computed[name])
                    computing_time[name] += rec_comp_t[name]
                y.extend(rec_y)
                groups.extend(rec_groups)
    else:
        npz_archive = (
            np.load(npz_path_str, encoding="latin1", allow_pickle=True)
            if npz_path_str is not None
            else None
        )
        try:
            for task in tqdm(tasks, total=len(tasks), desc="Processing (grouped)"):
                composition_id, composer, work_id = task[0], task[1], task[2]
                path = _find_audio_path_optional(audio_dir, composition_id)
                audio = _load_audio_cached(
                    path, composition_id, sr, use_cache=use_cache, npz_archive=npz_archive
                )

                for start in range(0, len(audio), segment_length):
                    segment = audio[start: min(start + segment_length, len(audio))]

                    if len(segment) < min_last_length:
                        continue

                    if missing_groups:
                        start_time_ = time.time()
                        ctx = feature_engineering._build_context(segment, sr, needed_groups=missing_groups)
                        context_time += time.time() - start_time_

                        for name in missing_groups:
                            start_time_ = time.time()
                            values_fn, _ = feature_engineering.FEATURE_REGISTRY[name]
                            computed[name].append(values_fn(ctx))
                            computing_time[name] += time.time() - start_time_

                    y.append(composer)
                    groups.append(work_id)
        finally:
            if npz_archive is not None:
                npz_archive.close()

    logger.info(f"Total time for context build: {context_time:.2f} seconds")

    y = np.array(y)
    groups = np.array(groups)

    for name in missing_groups:
        arr = np.array(computed[name], dtype=np.float32)
        cached_groups[name] = arr

        if use_cache:
            logger.info(f"Saved cache for feature group {name} | Total: {computing_time[name]:.2f} seconds")
            np.savez(group_paths[name], X=arr)

    if use_cache:
        np.savez(meta_path, y=y, groups=groups)

    X = np.concatenate(
        [cached_groups[name] for name in feature_engineering.FEATURE_REGISTRY], axis=1
    )

    return X, y, groups
