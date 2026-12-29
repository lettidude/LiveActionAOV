"""The head matte held inside the run's person matte."""

from __future__ import annotations

import numpy as np
import pytest

from live_action_aov.post.head_matte import HeadMattePost, is_person_label


@pytest.mark.parametrize(
    ("label", "person"),
    [
        ("person", True),
        ("mask.person", True),
        ("old_man", True),
        ("Woman", True),
        ("man's hand", False),
        ("sword", False),
        ("mannequin", False),
        ("", False),
    ],
)
def test_person_labels(label: str, person: bool) -> None:
    assert is_person_label(label) is person


def _apply(chans: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return HeadMattePost().apply({1: chans}, None, "s")[1]


def test_head_is_the_smaller_of_the_two_mattes() -> None:
    head = np.array([[1.0, 1.0, 0.5, 0.0]], np.float32)
    person = np.array([[1.0, 0.25, 0.8, 1.0]], np.float32)
    z = np.ones_like(head)
    out = _apply({"head.alpha": head, "mask.person": person, "mask.sword": 1 - person, "head.Z": z})
    np.testing.assert_allclose(out["head.alpha"], [[1.0, 0.25, 0.5, 0.0]])
    assert out["head.Z"] is z and out["mask.person"] is person  # nothing else is touched
    np.testing.assert_allclose(head, [[1.0, 1.0, 0.5, 0.0]])  # nor the input


def test_two_people_are_one_matte() -> None:
    a, b = np.array([[1.0, 0.0]], np.float32), np.array([[0.0, 1.0]], np.float32)
    out = _apply({"head.alpha": np.ones((1, 2), np.float32), "mask.man": a, "mask.woman": b})
    np.testing.assert_allclose(out["head.alpha"], [[1.0, 1.0]])


def test_without_a_person_matte_the_head_stays_as_drawn() -> None:
    head = np.ones((2, 2), np.float32)
    frames = {1: {"head.alpha": head, "mask.sword": np.zeros((2, 2), np.float32)}}
    assert HeadMattePost().apply(frames, None, "s") is frames
