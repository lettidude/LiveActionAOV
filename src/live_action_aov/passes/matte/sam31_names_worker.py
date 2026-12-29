# LiveActionAOV
# Copyright (c) 2026 Leonardo Paolini
# Developed with Claude (Anthropic)
# License: BUSL-1.1 (see LICENSE)

"""Which of these names does SAM 3.1 find on these frames? Runs INSIDE the
SAM 3.1 environment, like `sam31_worker.py` (started by `sam31_names`).

Usage: python -I sam31_names_worker.py JOBS.json [--device cuda] [--need-gb N] [--parent PID]
JOBS: [{"frames": [folder with one JPEG, ...], "names": ["person", ...]}, ...]

Prints one line per frame, `@@{"job": 0, "seen": 1, "found": ["person"]}`.
Only looks at single frames: no tracking, no masks written. Exit 3 = no
NVIDIA card, 4 = the card is too full. Stops by itself when the program that started it is gone.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

NO_CARD, CARD_FULL = 3, 4


def _stop_with(pid: int) -> None:
    """End when process `pid` (the app) ends. Not by reading stdin: on Windows
    a thread waiting there blocks torch while it loads."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if handle:
            kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)
    else:
        while True:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(2)
    os._exit(1)


def _matte_worker() -> Any:
    # By file: its folder also holds the app's own sam3.py, which would hide
    # Meta's `sam3` package if the folder were on the path.
    spec = importlib.util.spec_from_file_location(
        "sam31_worker", Path(__file__).with_name("sam31_worker.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def look(pred: Any, jobs: list[dict[str, Any]], say: Any = print) -> None:
    for j, job in enumerate(jobs):
        for i, folder in enumerate(job["frames"]):
            sid = pred.handle_request({"type": "start_session", "resource_path": folder})[
                "session_id"
            ]
            found = []
            for name in job["names"]:
                pred.handle_request({"type": "reset_session", "session_id": sid})
                out = pred.handle_request(
                    {"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": name}
                )["outputs"]
                if len(out["out_binary_masks"]):
                    found.append(name)
            pred.handle_request({"type": "close_session", "session_id": sid})
            say("@@" + json.dumps({"job": j, "seen": i + 1, "found": found}), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--device", default="")
    ap.add_argument("--need-gb", type=float, default=0.0)
    ap.add_argument("--parent", type=int, default=0, help="end when this process ends")
    a = ap.parse_args(argv)
    if a.parent:
        threading.Thread(target=_stop_with, args=(a.parent,), daemon=True).start()
    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))

    import torch
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available():
        return NO_CARD
    if torch.cuda.mem_get_info()[0] / 1e9 < a.need_gb:
        return CARD_FULL
    worker = _matte_worker()
    print(worker._hold_to_free_memory(torch), flush=True)
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    worker._shims()
    # Never a download from here: the button is not the place for one.
    ckpt = hf_hub_download("facebook/sam3.1", "sam3.1_multiplex.pt", local_files_only=True)
    try:
        pred = build_sam3_multiplex_video_predictor(checkpoint_path=ckpt, use_fa3=False)
        worker._drop_unknown_kwargs(pred)
        look(pred, jobs)
    except torch.cuda.OutOfMemoryError:
        return CARD_FULL
    return 0


if __name__ == "__main__":
    sys.exit(main())
