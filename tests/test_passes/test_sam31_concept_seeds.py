"""SAM 3.1 several seed frames on part concepts: the concept mix-up guard of
the track merge. Synthetic masks only (no model, no GPU)."""

from __future__ import annotations

import numpy as np

from live_action_aov.passes.matte.sam3 import SAM3MattePass
from live_action_aov.passes.matte.sam31_merge import (
    MergeConfig,
    assemble,
    concept_mixups,
    make_track,
    merge_tracks,
)

N, H, W = 12, 60, 80
GUARD = MergeConfig(concept_guard=0.5)


def _box(y0: int, y1: int, x0: int, x1: int, frames: range | None = None) -> np.ndarray:
    st = np.zeros((N, H, W), np.uint8)
    for f in frames if frames is not None else range(N):
        st[f, y0:y1, x0:x1] = 1
    return st


def _tracks(specs: list[tuple[np.ndarray, str, int, int]], cfg: MergeConfig) -> list:
    out = []
    for st, label, session, oid in specs:
        t = make_track(st, label, session, session, oid, lambda st=st: st, cfg)
        assert t is not None
        out.append(t)
    return out


def _face_read_as_ears() -> list[tuple[np.ndarray, str, int, int]]:
    """Primary seed: a face and a small ear beside it. A secondary seed's
    "ears" session tracks the ear, and on frames 2-7 reads the whole face
    and the ear together as "ears" instead (the side of the head)."""
    face = _box(10, 40, 20, 45)
    ear = _box(20, 28, 46, 50)
    wrong = ear.copy()
    wrong[2:8, 10:40, 20:46] = 1
    return [(face, "face", 0, 0), (ear, "ears", 0, 0), (wrong, "ears", 1, 0)]


def test_without_the_guard_the_ears_object_takes_the_face() -> None:
    cfg = MergeConfig()
    tracks = _tracks(_face_read_as_ears(), cfg)
    clusters, rep = merge_tracks(tracks, cfg)
    ears = next(c for c in clusters if tracks[c[0]].label == "ears")
    stack = assemble(tracks, ears, cfg)
    assert stack[4, 25, 30] == 1  # a face pixel in the ears object
    assert rep.concept_frames == 0


def test_the_guard_keeps_the_primary_seeds_concept() -> None:
    tracks = _tracks(_face_read_as_ears(), GUARD)
    assert concept_mixups(tracks, GUARD) == {(2, f) for f in range(2, 8)}
    clusters, rep = merge_tracks(tracks, GUARD)
    assert rep.concept_frames == 6
    ears = next(c for c in clusters if tracks[c[0]].label == "ears")
    stack = assemble(tracks, ears, GUARD)
    assert stack[4, 25, 30] == 0 and stack[4, 24, 47] == 1  # the ear, not the face
    face = next(c for c in clusters if tracks[c[0]].label == "face")
    assert assemble(tracks, face, GUARD)[4, 25, 30] == 1


def test_a_primary_track_never_loses_a_frame() -> None:
    face = _box(10, 40, 20, 45)
    hair_reads_face = _box(10, 40, 20, 45)  # the primary "hair" session got it wrong too
    specs = [(face, "face", 0, 0), (hair_reads_face, "hair", 0, 0), (face.copy(), "face", 1, 0)]
    assert concept_mixups(_tracks(specs, GUARD), GUARD) == set()


def test_two_secondary_claims_more_sessions_win_a_tie_keeps_both() -> None:
    region = _box(10, 40, 20, 45)
    elsewhere = (_box(45, 58, 60, 78), "person", 0, 0)  # the primary seed, away from it
    specs = [
        elsewhere,
        (region, "face", 1, 0),
        (region.copy(), "face", 2, 0),
        (region.copy(), "ears", 3, 0),
    ]
    assert {i for i, _ in concept_mixups(_tracks(specs, GUARD), GUARD)} == {3}
    tie = [elsewhere, (region, "face", 1, 0), (region.copy(), "ears", 2, 0)]
    assert concept_mixups(_tracks(tie, GUARD), GUARD) == set()


def test_a_whole_and_its_parts_are_not_mixups() -> None:
    """Person / face / ear are different sizes: the IoU stays low, nothing is left out."""
    person = _box(5, 58, 10, 60)
    specs = [
        (person, "person", 0, 0),
        (_box(10, 40, 20, 45), "face", 1, 0),
        (_box(20, 28, 46, 50), "ears", 1, 0),
    ]
    assert concept_mixups(_tracks(specs, GUARD), GUARD) == set()


def test_the_guard_turns_on_with_several_seed_frames_only() -> None:
    assert MergeConfig().concept_guard == 0.0
    # "auto" (the default): off with one seed frame, on with several.
    assert SAM3MattePass({})._sam31_merge_config().concept_guard == 0.0
    assert SAM3MattePass({})._sam31_merge_config(1).concept_guard == 0.0
    assert SAM3MattePass({})._sam31_merge_config(3).concept_guard == 0.5
    # A value the user sets wins, either way.
    assert SAM3MattePass({"sam31_concept_guard": 0})._sam31_merge_config(3).concept_guard == 0.0
    on = SAM3MattePass({"sam31_concept_guard": 0.3})._sam31_merge_config(1)
    assert on.concept_guard == 0.3


def _guard_seen_by_merge(monkeypatch, params: dict) -> list[float]:  # type: ignore[no-untyped-def]
    """The concept guard the merge gets in a (stubbed) small-objects run."""
    from live_action_aov.passes.matte import sam31_bridge
    from live_action_aov.passes.matte.sam31_merge import MergeReport

    seen: list[float] = []

    def fake_merge(found, cfg):  # type: ignore[no-untyped-def]
        seen.append(cfg.concept_guard)
        return [], MergeReport(), []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", lambda *a, **k: [])
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    monkeypatch.setattr(sam31_bridge, "merge_sessions", fake_merge)
    p = SAM3MattePass({"concepts": ["person", "ears"], "sam31_merge": "tracks", **params})
    p._instances, p._priority = [], {}
    p._add_sam31_small(np.full((30, 40, 50, 3), 0.5, np.float32), ["person", "ears"], 15, 1)
    return seen


def test_a_multi_seed_run_merges_with_the_guard_on(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    assert _guard_seen_by_merge(monkeypatch, {"sam31_seed_frames": "multi"}) == [0.5]
    assert _guard_seen_by_merge(monkeypatch, {"small_objects": "max"}) == [0.5]  # "auto" seeds


def test_a_single_seed_run_merges_with_the_guard_off(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    assert _guard_seen_by_merge(monkeypatch, {}) == [0.0]
    assert _guard_seen_by_merge(monkeypatch, {"sam31_seed_frames": "single"}) == [0.0]
    off = {"sam31_seed_frames": "multi", "sam31_concept_guard": 0}
    assert _guard_seen_by_merge(monkeypatch, off) == [0.0]


def test_seed_concepts_gives_several_seed_frames_to_the_listed_concepts_only(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    from live_action_aov.passes.matte import sam31_bridge

    calls: list = []

    def fake_small(frames, concepts, seeds, python, **kw):  # type: ignore[no-untyped-def]
        calls.append((list(concepts), list(seeds)))
        return []

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", fake_small)
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    n = 30
    frames = np.full((n, 40, 50, 3), 0.5, np.float32)
    base = {"concepts": ["person", "face", "ears"], "sam31_seed_frames": "multi"}
    p = SAM3MattePass({**base, "sam31_seed_concepts": ["Ears"]})
    p._instances, p._priority = [], {}
    p._add_sam31_small(frames, base["concepts"], 15, 1)
    assert calls == [(["person", "face"], [15]), (["ears"], [15, 0, 29])]
    calls.clear()
    q = SAM3MattePass(base)  # "all" (the default): one run, every concept on every seed
    q._instances, q._priority = [], {}
    q._add_sam31_small(frames, base["concepts"], 15, 1)
    assert calls == [(["person", "face", "ears"], [15, 0, 29])]
    calls.clear()
    r = SAM3MattePass(
        {"concepts": ["person"], "sam31_seed_concepts": ["ears"]}
    )  # one seed: unchanged
    r._instances, r._priority = [], {}
    r._add_sam31_small(frames, ["person"], 15, 1)
    assert calls == [(["person"], [15])]


def test_primary_means_the_primary_seed_frame_not_session_zero() -> None:
    """The worker numbers sessions across concepts (person 0-3, hair 4-7,
    ...): every concept's primary-seed track keeps its frames, and a
    secondary seed cannot take a region the primary seed gave another
    concept."""
    cfg = GUARD
    hair = _box(10, 40, 20, 45)
    person = _box(8, 42, 18, 47)  # the person seen from behind: mostly hair
    specs = [
        (person, "person", 0, 0),
        (person.copy(), "person", 1, 0),
        (hair, "hair", 2, 0),
        (hair.copy(), "hair", 3, 0),
    ]
    tracks = []
    for (st, label, session, oid), seed in zip(specs, [70, 0, 70, 0], strict=True):
        t = make_track(st, label, session, seed, oid, lambda st=st: st, cfg)
        assert t is not None
        tracks.append(t)
    drop = concept_mixups(tracks, cfg)
    assert all(tracks[i].seed != 70 for i, _ in drop)  # primary-seed tracks keep theirs
    clusters, _ = merge_tracks(tracks, cfg)
    hair_c = next(c for c in clusters if tracks[c[0]].label == "hair")
    assert assemble(tracks, hair_c, cfg).reshape(N, -1).any(1).all()


def test_the_runs_primary_seed_wins_when_its_lowest_session_found_nothing() -> None:
    """The first session (primary seed) found nothing, so the lowest surviving
    session is a secondary seed's: told the run's primary seed, the guard
    still protects the primary-seed face and drops the secondary "ears"."""
    face = _box(10, 40, 20, 45)
    wrong = _box(20, 28, 46, 50)
    wrong[2:8, 10:40, 20:46] = 1  # frames 2-7: the face read as "ears"
    specs = [(wrong, "ears", 0, 0), (face, "face", 5, 0)]  # (stack, label, session, seed)
    seeds = [0, 70]

    def tracks(cfg: MergeConfig) -> list:
        out = []
        for (st, label, session, oid), seed in zip(specs, seeds, strict=True):
            t = make_track(st, label, session, seed, oid, lambda st=st: st, cfg)
            assert t is not None
            out.append(t)
        return out

    guessed = MergeConfig(concept_guard=0.5)  # infers the primary from the lowest session
    assert concept_mixups(tracks(guessed), guessed) == {(1, f) for f in range(2, 8)}
    told = MergeConfig(concept_guard=0.5, primary_seed=70)
    assert concept_mixups(tracks(told), told) == {(0, f) for f in range(2, 8)}
    assert SAM3MattePass({})._sam31_merge_config(3, 70).primary_seed == 70


def test_the_gpu_check_counts_the_seed_frames_actually_run(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from live_action_aov.passes.matte import sam31_bridge

    monkeypatch.setattr(sam31_bridge, "run_sam31_small", lambda *a, **k: [])
    monkeypatch.setattr(sam31_bridge, "find_python", lambda p: "py312")
    frames = np.full((30, 40, 50, 3), 0.5, np.float32)
    for pick, want in ((["glasses"], 1), ([], 1), (["ears"], 3), ("all", 3)):
        asked: list[int] = []
        p = SAM3MattePass({"sam31_seed_frames": "multi", "sam31_seed_concepts": pick})
        monkeypatch.setattr(p, "_sam31_vram_preflight", asked.append)
        p._instances, p._priority = [], {}
        p._add_sam31_small(frames, ["person", "ears"], 15, 1)
        assert asked == [want], pick
