# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""What is in a plate folder: image sequences and movie files.

Used by "Add shot" / drag and drop (the import chooser) and by the CLI. Pure
Python, no Qt, no pixel reads except the one header probe per sequence that
gives its resolution.

Rules:

- image sequences: EXR, PNG, JPG and TIFF files whose name ends in a frame
  number (`shot.1001.exr`, `shot_1001.png`, `shot1001.tif`). Two or more
  frames make a sequence; a single numbered still is listed only when the
  artist picked that file;
- LAOV's own outputs are never offered as plates: sidecar names
  (`.utility.`, `.hero.`, `.mask.`) and output folders (`*_utility`, `v001`,
  `passes`...) are skipped;
- movies: `.mov`, `.mp4` and the other common containers;
- the folder itself plus its direct subfolders are scanned (one level down,
  so dropping a folder of shot folders works);
- a movie whose name matches a sequence found in the same place (the same
  base name, or a sequence folder called like the movie) is marked as a
  likely preview and unticked by default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS: tuple[str, ...] = (".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
MOVIE_EXTS: tuple[str, ...] = (
    ".mov",
    ".mp4",
    ".m4v",
    ".mxf",
    ".avi",
    ".mkv",
    ".webm",
)
FORMAT_LABELS: dict[str, str] = {
    ".exr": "EXR",
    ".png": "PNG",
    ".jpg": "JPG",
    ".jpeg": "JPG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}

#: Output files of a previous run (see `core.output_layout`).
SIDECAR_TOKENS: tuple[str, ...] = (".utility.", ".hero.", ".mask.", ".crypto.")
#: Folders LAOV writes into; never plates.
_OUTPUT_DIR_RE = re.compile(
    r"(?:_utility$|^v\d{3,}$|^passes$|^camera$|^splat$|^logs$|^source(?:_v\d{3,})?$)"
)

# Last run of digits before the extension = the frame number.
_TAIL_DIGITS_RE = re.compile(r"(\d+)(?=\.[A-Za-z0-9]+$)")


@dataclass
class FoundSequence:
    folder: Path
    pattern: str  # shot.####.exr
    frames: list[int]
    first_file: Path
    resolution: tuple[int, int] | None = None
    in_subfolder: bool = False
    shares_folder: bool = False  # other sequences sit in the same folder

    @property
    def kind(self) -> str:
        return "sequence"

    @property
    def ext(self) -> str:
        return Path(self.pattern).suffix.lower()

    @property
    def format_label(self) -> str:
        return FORMAT_LABELS.get(self.ext, self.ext.lstrip(".").upper())

    @property
    def frame_range(self) -> tuple[int, int]:
        return (min(self.frames), max(self.frames))

    @property
    def count(self) -> int:
        return len(self.frames)

    @property
    def missing(self) -> int:
        a, b = self.frame_range
        return (b - a + 1) - self.count

    @property
    def base_name(self) -> str:
        """`shot` for `shot.####.exr` / `shot_####.png` (separators dropped)."""
        stem = self.pattern.split("#", 1)[0]
        return stem.rstrip("._- ")

    @property
    def display_name(self) -> str:
        return self.pattern if not self.in_subfolder else f"{self.folder.name}/{self.pattern}"

    @property
    def shot_name(self) -> str:
        """The name the shot gets: the plate folder, like before, unless the
        folder holds several sequences (then the sequence's own name)."""
        if self.shares_folder and self.base_name:
            return self.base_name
        return self.folder.name


@dataclass
class FoundMovie:
    path: Path
    in_subfolder: bool = False
    frames: int | None = None
    fps: float | None = None
    resolution: tuple[int, int] | None = None
    codec: str = ""
    likely_preview: bool = False
    preview_of: str = ""

    @property
    def kind(self) -> str:
        return "movie"

    @property
    def format_label(self) -> str:
        label = self.path.suffix.lstrip(".").upper()
        return f"{label} ({self.codec})" if self.codec else label

    @property
    def display_name(self) -> str:
        return (
            self.path.name if not self.in_subfolder else f"{self.path.parent.name}/{self.path.name}"
        )

    @property
    def shot_name(self) -> str:
        return self.path.stem


@dataclass
class ScanResult:
    root: Path
    sequences: list[FoundSequence] = field(default_factory=list)
    movies: list[FoundMovie] = field(default_factory=list)

    @property
    def items(self) -> list[FoundSequence | FoundMovie]:
        return [*self.sequences, *self.movies]

    def default_ticked(self, item: FoundSequence | FoundMovie) -> bool:
        """What the chooser ticks before the artist touches it: everything at
        the top of the dropped folder except likely previews; subfolder items
        only when the top level holds no sequence (a folder of shot folders)."""
        if isinstance(item, FoundMovie) and item.likely_preview:
            return False
        top_has_sequence = any(not s.in_subfolder for s in self.sequences)
        return not (item.in_subfolder and top_has_sequence)

    def single_clear_item(self) -> FoundSequence | FoundMovie | None:
        """The one thing to import when there is no choice to make: exactly
        one item found, or exactly one sequence with only its own previews
        next to it."""
        items = self.items
        if len(items) == 1:
            return items[0]
        if len(self.sequences) == 1 and all(m.likely_preview for m in self.movies):
            return self.sequences[0]
        return None


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def is_movie(path: Path) -> bool:
    return path.suffix.lower() in MOVIE_EXTS


def is_output_name(name: str) -> bool:
    return any(tok in name for tok in SIDECAR_TOKENS)


def frame_template(name: str) -> tuple[str, int] | None:
    """`shot.1001.exr` -> (`shot.####.exr`, 1001); None without a frame number."""
    m = _TAIL_DIGITS_RE.search(name)
    if not m:
        return None
    digits = m.group(1)
    return name[: m.start()] + "#" * len(digits) + name[m.end() :], int(digits)


def find_sequences(folder: Path, *, min_frames: int = 2) -> list[FoundSequence]:
    """Every image sequence directly inside `folder`, biggest first."""
    groups: dict[str, list[tuple[int, Path]]] = {}
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return []
    for p in entries:
        if not p.is_file() or not is_image(p) or is_output_name(p.name):
            continue
        t = frame_template(p.name)
        if t is None:
            continue
        pattern, frame = t
        groups.setdefault(pattern, []).append((frame, p))
    found = []
    for pattern, members in groups.items():
        if len(members) < min_frames:
            continue
        members.sort(key=lambda t: t[0])
        found.append(
            FoundSequence(
                folder=folder,
                pattern=pattern,
                frames=[f for f, _ in members],
                first_file=members[0][1],
            )
        )
    # Biggest sequence first; ties by name so the order is stable.
    found.sort(key=lambda s: (-s.count, s.pattern))
    return found


def sequence_for_file(path: Path) -> FoundSequence | None:
    """The sequence a picked frame file belongs to (a single numbered still
    is a one-frame sequence; a still without a number is not a sequence)."""
    t = frame_template(path.name)
    if t is None:
        return None
    pattern = t[0]
    for s in find_sequences(path.parent, min_frames=1):
        if s.pattern == pattern:
            return s
    return None


def _skip_dir(p: Path) -> bool:
    return p.name.startswith((".", "_")) or bool(_OUTPUT_DIR_RE.search(p.name))


def scan_folder(folder: Path, *, probe: bool = True) -> ScanResult:
    """Sequences and movies in `folder` and in its direct subfolders.

    `probe` reads one header per sequence (resolution) and opens each movie
    (frames, fps, size); turn it off for a fast listing in tests.
    """
    folder = Path(folder)
    result = ScanResult(root=folder)
    places: list[tuple[Path, bool]] = [(folder, False)]
    try:
        places += [(p, True) for p in sorted(folder.iterdir()) if p.is_dir() and not _skip_dir(p)]
    except OSError:
        pass
    for place, sub in places:
        seqs = find_sequences(place)
        if not seqs and not sub:
            # A folder holding a single numbered frame still imports, as before.
            seqs = find_sequences(place, min_frames=1)
        for s in seqs:
            s.in_subfolder = sub
            s.shares_folder = len(seqs) > 1
            result.sequences.append(s)
        try:
            files = sorted(place.iterdir())
        except OSError:
            continue
        for p in files:
            if p.is_file() and is_movie(p):
                result.movies.append(FoundMovie(path=p, in_subfolder=sub))

    if probe:
        for s in result.sequences:
            s.resolution = probe_image_size(s.first_file)
        from live_action_aov.io.movie_ingest import probe_movie

        for m in result.movies:
            try:
                info = probe_movie(m.path)
            except Exception:
                continue
            m.frames, m.fps, m.codec = info.frames, info.fps, info.codec
            m.resolution = (info.width, info.height)
    mark_previews(result)
    return result


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def mark_previews(result: ScanResult) -> None:
    """A movie next to a sequence with the same name is likely its preview.

    Same name = the movie's base name equals the sequence's base name or
    the name of the folder that holds the sequence (the usual
    `shot.mov` next to `shot/shot.####.exr`). A movie of exactly the same
    length as a sequence in the same folder also counts.
    """
    for m in result.movies:
        stem = _norm(m.path.stem)
        for s in result.sequences:
            same_place = s.folder == m.path.parent or s.folder.parent == m.path.parent
            if not same_place:
                continue
            names = {n for n in (_norm(s.base_name), _norm(s.folder.name)) if n}
            # `shot.mov`, `shot_LowRes.mov`, `shot_preview.mp4` next to `shot`.
            same_name = any(stem == n or stem.startswith(n) for n in names)
            same_len = m.frames is not None and m.frames == s.count and s.folder == m.path.parent
            if same_name or same_len:
                m.likely_preview = True
                m.preview_of = s.folder.name if s.folder != m.path.parent else s.pattern
                break


def probe_image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from the file header, without reading pixels."""
    try:
        import OpenImageIO as oiio
    except ImportError:  # pragma: no cover - environment-dependent
        return None
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        return None
    try:
        spec = inp.spec()
        return (int(spec.width), int(spec.height))
    finally:
        inp.close()


__all__ = [
    "FORMAT_LABELS",
    "IMAGE_EXTS",
    "MOVIE_EXTS",
    "SIDECAR_TOKENS",
    "FoundMovie",
    "FoundSequence",
    "ScanResult",
    "find_sequences",
    "frame_template",
    "is_image",
    "is_movie",
    "mark_previews",
    "probe_image_size",
    "scan_folder",
    "sequence_for_file",
]
