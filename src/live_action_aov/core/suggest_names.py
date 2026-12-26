# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Suggest names: what is on screen, as a short list of names for the mattes.

SAM only finds the names it is given. This looks at a few frames of a plate
and proposes names; the artist decides which ones a run gets. Three steps,
for one plate or many:

1. `pick_frames`: a few frames of the work range, read the way a run reads
   them (crop, de-squeeze, colourspace, exposure).
2. a `Namer` says what it sees on each frame, `merge` makes one short list.
3. a `Check` asks SAM 3.1 for each name on the same frames. A name it finds
   on none of them is most likely not there.

Nothing here changes a shot or starts a run. The naming model runs on this
machine only (`OllamaNamer` talks to 127.0.0.1 and nothing else).
"""

from __future__ import annotations

import base64
import collections
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from live_action_aov.core.pass_base import DisplayTransformParams

CAP = 8  # names per plate
N_FRAMES = 5
_SAMPLES = 16  # frames looked at to choose the N_FRAMES
FRAME_WIDTH = 1600


class StoppedError(Exception):
    """The artist pressed Stop."""


class CannotNameError(RuntimeError):
    """No names can be made; the text is one plain sentence for the artist."""


class CannotCheckError(RuntimeError):
    """The names cannot be checked; the text is one plain sentence."""


# --- the list -----------------------------------------------------------------

PROMPT = (
    "This is one frame of a film shot. List the separate, concrete things you can clearly see that a compositor "
    "might want to cut out (rotoscope). Rules: simple English nouns, one or two words, singular, no colours, no adjectives. "
    "Any man, woman or child is just 'person'. Include objects people hold or wear if they stand out. "
    "Most important first, large background things (sky, sea, wall) last. Only what is really visible; do not guess. "
    "At most 10 names."
)
_SCHEMA = {
    "type": "object",
    "properties": {"names": {"type": "array", "items": {"type": "string"}, "maxItems": 10}},
    "required": ["names"],
}


def _words(text: str) -> frozenset[str]:
    return frozenset(w.strip() for w in text.split(",") if w.strip())


_SAME = {
    **dict.fromkeys(
        ("man", "woman", "boy", "girl", "child", "people", "human", "worker", "fisherman"),
        "person",
    ),
    **dict.fromkeys(("men", "women", "actor"), "person"),
    **dict.fromkeys(("ocean", "seawater"), "sea"),
    **dict.fromkeys(("stone", "boulder"), "rock"),
    **dict.fromkeys(("foliage", "leaves"), "leaf"),
    **dict.fromkeys(("clapper", "clapper board"), "clapperboard"),
}
_VAGUE = _words(
    "background, foreground, scene, object, thing, shadow, texture, surface, area, view, landscape, "
    "nature, blur, reflection, darkness, environment, item, shape, color, sunlight, horizon, bokeh"
)
_STUFF = _words(
    "sky, sea, water, wall, ground, floor, grass, vegetation, ceiling, sand, dirt, cloud, wave, leaf, path"
)
_PARTS = _words(
    "hand, arm, face, head, hair, leg, finger, beard, eye, ear, foot, skin, neck, nose, mouth, mustache, sleeve"
)
_WORN = _words(
    "shirt, t-shirt, tank top, top, blouse, sweater, hoodie, vest, waistcoat, jacket, coat, suit, dress, "
    "skirt, pants, trousers, jeans, shorts, shoe, boot, sock, scarf, tie, belt, uniform, robe, apron, "
    "ring, necklace, bracelet, earring, watch, wristband, tattoo, piercing, bandana"
)
_TINY = _words(
    "button, logo, label, collar, pocket, zipper, seam, screw, bolt, sticker, tag, knob, cuff, fur, mane, fringe, stitch"
)
_ADJECTIVES = _words(
    "white, black, red, green, blue, brown, grey, gray, yellow, dark, large, small, old, metal, wooden, blurry, rocky, purple"
)
# The same thing under two names: with the first in the list, the others go.
_SAME_THING = {
    "tree": _words("trunk, tree trunk, branch, bark"),
    "building": _words("house"),
    "sea": _words("water"),
    "ground": _words("floor, dirt"),
}
_KEEP_BOTH = _words("green screen, string light, led light, fairy light")
_ALWAYS_S = _words(
    "glasses, sunglasses, goggles, binoculars, headphones, scissors, pliers, tongs, trousers, pants, shorts, "
    "jeans, tights, leggings, overalls, clothes, stairs, harness, grass, dress, canvas, lens, gas, atlas, "
    "christmas, chess, compass, mattress, glass"
)
_IRREGULAR = {
    "cacti": "cactus",
    "knives": "knife",
    "shelves": "shelf",
    "leaves": "leaf",
    "wolves": "wolf",
    "scarves": "scarf",
    "loaves": "loaf",
    "mice": "mouse",
    "geese": "goose",
    "teeth": "tooth",
    "feet": "foot",
    "shoes": "shoe",
    "canoes": "canoe",
    "tomatoes": "tomato",
    "potatoes": "potato",
    "movies": "movie",
    "ties": "tie",
    "buses": "bus",
    "lenses": "lens",
    "glass": "glass",
    "headphone": "headphones",
    "police": "police",
}


def _singular(w: str) -> str:
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if w in _ALWAYS_S or re.search(r"(us|is|ss)$", w):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(ch|sh|x|ss|us)es$", w):
        return w[:-2]
    return w[:-1] if w.endswith("s") else w


def _plain(name: str) -> str:
    """Lower case, no article, singular: "The Red Cars" -> "red car"."""
    n = re.sub(r"[^a-z\- ]", "", name.lower()).strip()
    w = re.sub(r"^(a|an|the|some) ", "", n).split()
    if not w:
        return ""
    w[-1] = _singular(w[-1])
    return " ".join(w)


def clean(name: str) -> str:
    """One name as the list shows it ("" = nothing left)."""
    w = _plain(name).split()
    if " ".join(w) not in _KEEP_BOTH:
        while len(w) > 1 and w[0] in _ADJECTIVES and " ".join(w[:2]) not in _KEEP_BOTH:
            w = w[1:]
    n = " ".join(w)
    return _SAME.get(n, n)


def merge(per_frame: list[list[str]], cap: int = CAP) -> list[str]:
    """The names of a few frames as one list: things first, then scenery, then
    what a person wears and body parts (only a few of those)."""
    votes: collections.Counter[str] = collections.Counter()
    rank: dict[str, list[int]] = {}
    for names in per_frame:
        seen: list[str] = []
        for n in map(clean, names):
            if n and n not in _VAGUE and n not in seen:
                seen.append(n)
        for i, n in enumerate(seen):
            votes[n] += 1
            rank.setdefault(n, []).append(i)

    def join(into: str, gone: str) -> None:
        votes[into] = min(len(per_frame), votes[into] + votes.pop(gone))
        rank[into] += rank.pop(gone)

    # "fishing rod" and "rod" on two frames are one thing.
    for n in sorted(votes, key=len, reverse=True):
        head = n.split()[-1]
        if head == n or head not in votes:
            continue
        if head == "light":
            join(n, head)  # "string light" says more than "light"
        elif n not in _KEEP_BOTH:
            join(head, n)

    for name, others in _SAME_THING.items():
        if name in votes:
            for n in others & votes.keys():
                del votes[n], rank[n]

    # A shirt or a ring with nobody in the picture can be the product itself.
    somebody = "person" in votes

    def tier(n: str) -> int:
        if n in _TINY:
            return 4
        if somebody and n in _PARTS:
            return 3
        if somebody and n in _WORN:
            return 2
        return 1 if n in _STUFF else 0

    out: list[str] = []
    used: collections.Counter[int] = collections.Counter()
    limit = {2: 2, 3: 1, 4: 1}
    for n in sorted(votes, key=lambda n: (tier(n), -votes[n], sum(rank[n]) / len(rank[n]))):
        t = tier(n)
        if used[t] < limit.get(t, cap):
            out.append(n)
            used[t] += 1
    return out[:cap]


# --- the names field ("person, red car") ----------------------------------------


def is_listed(text: str, name: str) -> bool:
    """Is `name` in the comma-separated field (any case, singular or plural)?"""
    return any(_plain(p) == _plain(name) for p in text.split(",") if p.strip())


def add_name(text: str, name: str) -> str:
    """`text` with `name` at the end. What is already there is not touched."""
    if is_listed(text, name):
        return text
    kept = text.rstrip().rstrip(",").rstrip()
    return f"{kept}, {name}" if kept else name


def remove_name(text: str, name: str) -> str:
    """`text` without `name`; the other names stay as they were typed."""
    kept = [p for p in text.split(",") if not p.strip() or _plain(p) != _plain(name)]
    return ",".join(kept).strip().strip(",").strip()


def means_the_same(text: str, name: str) -> bool:
    """Does the field already ask for this under another word (people / person)?"""
    want = _SAME.get(_plain(name), _plain(name))
    return any(_SAME.get(_plain(p), _plain(p)) == want for p in text.split(",") if p.strip())


# --- the frames -----------------------------------------------------------------


@dataclass(frozen=True)
class Plate:
    """What a run would read, copied from the shot when the button is pressed."""

    name: str
    folder: Path
    pattern: str
    frames: tuple[int, int]
    colorspace: str
    exposure_ev: float | None = None  # None = measured on the frames, as the CLI does
    crop: tuple[int, int, int, int] | None = None
    pixel_aspect: float = 1.0
    desqueeze: bool = True


def pick_frames(
    plate: Plate,
    stop: threading.Event | None = None,
    lock: AbstractContextManager[Any] | None = None,
) -> list[np.ndarray]:
    """Up to `N_FRAMES` display frames ((H, W, 3) uint8): the first, the middle,
    the last, and the ones that look most different from those. `lock` is held
    for each read (the GUI decodes one image at a time)."""
    import cv2

    from live_action_aov.io import ocio_color
    from live_action_aov.io.display_transform import DisplayTransform
    from live_action_aov.io.readers.crop import wrap_if_crop
    from live_action_aov.io.readers.desqueeze import wrap_if_desqueeze
    from live_action_aov.io.readers.oiio_sequence import reader_for

    reader: Any = wrap_if_crop(reader_for(plate.folder, plate.pattern), plate.crop)
    reader = wrap_if_desqueeze(reader, plate.pixel_aspect, plate.desqueeze)
    first, last = plate.frames
    steps = min(_SAMPLES, last - first + 1)
    wanted = sorted({first + round(k * (last - first) / max(steps - 1, 1)) for k in range(steps)})
    linear: dict[int, np.ndarray] = {}
    for f in wanted:
        if stop is not None and stop.is_set():
            raise StoppedError
        with lock or nullcontext():
            px: np.ndarray = np.asarray(reader.read_frame(f)[0], np.float32)
            px = np.repeat(px[..., :1], 3, axis=-1) if px.shape[-1] < 3 else px[..., :3]
            h, w = px.shape[:2]
            if w > FRAME_WIDTH:
                size = (FRAME_WIDTH, max(1, round(FRAME_WIDTH * h / w)))
                px = np.asarray(
                    cv2.resize(np.ascontiguousarray(px), size, interpolation=cv2.INTER_AREA)
                )
            linear[f] = ocio_color.to_linear(px, plate.colorspace)
    params = DisplayTransformParams(
        input_colorspace=plate.colorspace, manual_exposure_ev=plate.exposure_ev
    )
    view = DisplayTransform()
    analysis = view.analyze_clip(list(linear.values()), params)
    shown = {f: np.clip(view.apply(px, params, analysis), 0, 1) for f, px in linear.items()}
    small = {f: cv2.resize(px, (64, 36), interpolation=cv2.INTER_AREA) for f, px in shown.items()}
    picked = list(dict.fromkeys((wanted[0], wanted[len(wanted) // 2], wanted[-1])))
    while len(picked) < min(N_FRAMES, len(wanted)):
        rest = [f for f in wanted if f not in picked]
        picked.append(
            max(rest, key=lambda f: min(float(np.abs(small[f] - small[p]).mean()) for p in picked))
        )
    return [(shown[f] * 255 + 0.5).astype(np.uint8) for f in sorted(picked)]


# --- the naming model -------------------------------------------------------------


class Namer(Protocol):
    def problem(self) -> str:
        """Why it cannot be used now, in one plain sentence; "" = ready."""

    def names(self, frame: np.ndarray, stop: threading.Event) -> list[str]:
        """What is on this frame. [] for an answer that makes no sense."""

    def unload(self) -> None:
        """Give its memory back, and wait until that is done."""


class OllamaNamer:
    """The naming model through Ollama on this machine. Always 127.0.0.1: a
    plate never goes to another computer, also when Ollama is set up for one."""

    model = "qwen3.5:4b"
    need_commit_gb = 20.0
    timeout_s = 180.0

    def __init__(self, port: int | None = None) -> None:
        m = re.search(r":(\d+)/?$", os.environ.get("OLLAMA_HOST", ""))
        self.port = port or (int(m.group(1)) if m else 11434)

    def problem(self) -> str:
        try:
            listed = self._call("GET", "/api/tags", None, timeout=3.0)["models"]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            return (
                "Suggest names needs Ollama, and it is not running on this machine. "
                "Menu Models > Models… says how to get it."
            )
        for m in listed:
            if m.get("name") == self.model and not m.get("remote_host"):
                return ""
        return (
            "Suggest names needs its naming model, and it is not on this machine. "
            "Menu Models > Models… says how to get it."
        )

    def names(self, frame: np.ndarray, stop: threading.Event) -> list[str]:
        import cv2

        h, w = frame.shape[:2]
        size = (1280, max(1, round(1280 * h / w)))
        img = cv2.resize(frame[..., ::-1], size, interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        body = {
            "model": self.model,
            "stream": False,
            "think": False,
            "format": _SCHEMA,
            "keep_alive": "60s",
            "options": {"temperature": 0, "seed": 1, "num_ctx": 4096, "num_predict": 200},
            "messages": [
                {"role": "user", "content": PROMPT, "images": [base64.b64encode(jpg).decode()]}
            ],
        }
        try:
            answer = self._call("POST", "/api/chat", body, timeout=self.timeout_s, stop=stop)
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise CannotNameError("Ollama stopped answering. Restart it and try again.") from e
        try:
            got = json.loads(answer["message"]["content"])["names"]
            return [n for n in got if isinstance(n, str)]
        except (KeyError, TypeError, ValueError):
            return []

    def unload(self) -> None:
        try:
            self._call("POST", "/api/generate", {"model": self.model, "keep_alive": 0}, timeout=15)
            for _ in range(40):
                loaded = self._call("GET", "/api/ps", None, timeout=3.0).get("models", [])
                if all(m.get("name") != self.model for m in loaded):
                    return
                time.sleep(0.25)
        except (OSError, http.client.HTTPException, ValueError, AttributeError):
            pass  # not running any more: nothing is loaded

    def _call(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        timeout: float,
        stop: threading.Event | None = None,
    ) -> Any:
        """One request. `stop` closes the connection, which also makes Ollama
        drop the request."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        out: dict[str, Any] = {}

        def work() -> None:
            try:
                data = json.dumps(body).encode() if body is not None else None
                conn.request(method, path, data, {"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise http.client.HTTPException(f"{resp.status}: {raw[:200]!r}")
                out["value"] = json.loads(raw)
            except Exception as e:
                out["error"] = e

        try:
            if stop is None:
                work()
            else:
                t = threading.Thread(target=work, daemon=True)
                t.start()
                while t.is_alive():
                    t.join(0.1)
                    if stop.is_set():
                        if conn.sock is not None:
                            _wake(conn.sock)
                        raise StoppedError
        finally:
            conn.close()
        if "error" in out:
            raise out["error"]
        return out["value"]


def _wake(sock: socket.socket) -> None:
    """Wake a thread that is waiting on this socket."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def free_commit_gb() -> float | None:
    """The memory Windows can still promise to programs (RAM + page file), in
    GB. A model that does not fit in it fails to load. None = not Windows."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                *[
                    (n, ctypes.c_ulonglong)
                    for n in (
                        "phys",
                        "phys_free",
                        "commit",
                        "commit_free",
                        "virt",
                        "virt_free",
                        "ext",
                    )
                ],
            ]

        s = Status()
        s.length = ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return float(s.commit_free) / 1e9
    return None


# --- the flow ---------------------------------------------------------------------

#: `(plate index, frames seen so far, the names found on the last of them)`
OnFrame = Callable[[int, int, frozenset[str]], None]


class Check(Protocol):
    def __call__(
        self, jobs: list[tuple[list[np.ndarray], list[str]]], stop: threading.Event, tell: OnFrame
    ) -> None:
        """Look for each job's names on its frames, frame by frame. Raises
        `CannotCheckError` when it cannot (at the start or half way)."""


@dataclass
class Suggestion:
    name: str
    found: int = 0  # frames SAM 3.1 finds it on, of `seen`
    seen: int = 0


@dataclass
class PlateNames:
    """One plate's list as it grows. `state`: "waiting", "naming", "checking",
    "checked", "unchecked" (why in `note`) or "failed" (why in `note`)."""

    state: str = "waiting"
    names: list[Suggestion] = field(default_factory=list)
    frames: int = 0
    note: str = ""


def suggest(
    plates: list[Plate],
    namer: Namer,
    check: Check,
    stop: threading.Event,
    tell: Callable[[int, PlateNames], None],
    lock: AbstractContextManager[Any] | None = None,
) -> list[PlateNames]:
    """Names for every plate, then the check for every plate: each model is
    loaded once, and the naming model is gone before SAM 3.1 starts. `tell`
    gets a plate's list after every change. Raises `StoppedError` or `CannotNameError`
    (nothing named at all); what was told until then stands."""
    out = [PlateNames() for _ in plates]
    why = namer.problem()
    if why:
        raise CannotNameError(why)
    free = free_commit_gb()
    need = float(getattr(namer, "need_commit_gb", 0.0))
    if free is not None and free < need:
        raise CannotNameError(
            f"Not enough free memory to look at the plate ({free:.0f} GB, it needs about "
            f"{need:.0f}). Close another program and try again."
        )
    pictures: dict[int, list[np.ndarray]] = {}
    try:
        for i, plate in enumerate(plates):
            res = out[i]
            res.state = "naming"
            tell(i, res)
            try:
                frames = pick_frames(plate, stop, lock)
            except StoppedError:
                raise
            except Exception as e:
                res.state, res.note = "failed", f"The frames could not be read ({e})."
                tell(i, res)
                continue
            names = merge([namer.names(f, stop) for f in frames])
            res.names, res.frames = [Suggestion(n) for n in names], len(frames)
            if names:
                pictures[i] = frames
                res.state = "checking"
            else:
                res.state, res.note = "failed", "Nothing to suggest for this plate."
            tell(i, res)
    finally:
        namer.unload()
    if stop.is_set():
        raise StoppedError
    if not pictures:
        return out

    order = list(pictures)

    def on_frame(job: int, seen: int, found: frozenset[str]) -> None:
        res = out[order[job]]
        for s in res.names:
            s.seen = seen
            s.found += s.name in found
        if seen >= res.frames:
            res.state = "checked"
        tell(order[job], res)

    try:
        check([(pictures[i], [s.name for s in out[i].names]) for i in order], stop, on_frame)
    except CannotCheckError as e:
        for i in order:
            if out[i].state == "checking":
                out[i].state, out[i].note = "unchecked", str(e)
                for s in out[i].names:
                    s.found = s.seen = 0
                tell(i, out[i])
    return out


__all__ = [
    "CannotCheckError",
    "CannotNameError",
    "Namer",
    "OllamaNamer",
    "Plate",
    "PlateNames",
    "StoppedError",
    "Suggestion",
    "add_name",
    "clean",
    "free_commit_gb",
    "is_listed",
    "means_the_same",
    "merge",
    "pick_frames",
    "remove_name",
    "suggest",
]
