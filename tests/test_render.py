from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib import animation

from looktogether import render, style
from looktogether.feedback import Feedback
from looktogether.patrol import CHI2_95, Negotiation, PatrolRun, herding_patrol, run_patrol


def polygon_area(points: np.ndarray) -> float:
    x, y = points.T
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@pytest.fixture(scope="module")
def short_run() -> PatrolRun:
    patrol = herding_patrol()
    return run_patrol(
        patrol, Negotiation(feedback=Feedback.EXACT, rounds=20), 3, np.random.default_rng(0)
    )


def test_ellipse_matches_the_95_percent_area():
    cov = np.array([[2.0, 0.6], [0.6, 0.5]])
    points = render.ellipse_points(cov, (3.0, -1.0), magnify=2.0, n=2001)
    expected = 4.0 * np.pi * CHI2_95 * np.sqrt(np.linalg.det(cov))
    assert polygon_area(points) == pytest.approx(expected, rel=1e-4)


def test_ellipse_boundary_is_the_chi2_contour():
    cov = np.array([[2.0, 0.6], [0.6, 0.5]])
    offset = render.ellipse_points(cov, (3.0, -1.0)) - np.array([3.0, -1.0])
    distance = np.einsum("ni,ij,nj->n", offset, np.linalg.inv(cov), offset)
    np.testing.assert_allclose(distance, CHI2_95)


def test_arc_ends_on_the_line_and_peaks_midway():
    arc = render.arc_points(2.0, 12.0, -3.0, n=41)
    np.testing.assert_allclose(arc[[0, -1]], [[2.0, 0.0], [12.0, 0.0]])
    assert arc[20] == pytest.approx([7.0, -3.0])
    assert arc[:, 1].min() == pytest.approx(-3.0)


def test_information_hits_every_epoch_boundary(short_run):
    for k, t in enumerate(short_run.times):
        np.testing.assert_allclose(render.information_at(short_run, t), short_run.information[k])
        assert render.team_information_at(short_run, t) == pytest.approx(
            short_run.team_information[k]
        )


def test_information_never_decreases_within_an_epoch(short_run):
    t = np.linspace(0.0, short_run.times[-1], 200)
    info = [render.team_information_at(short_run, x) for x in t]
    assert np.all(np.diff(info) >= -1e-12)


def test_frames_cover_every_epoch_and_round():
    frames = render.patrol_frames(3, 6.0, 150, negotiate=20, observe=40, lead=5, hold=7)
    assert len(frames) == 5 + 3 * 60 + 7
    rounds = [f.round for f in frames if f.round is not None and f.epoch == 1]
    assert rounds == sorted(rounds)
    assert (rounds[0], rounds[-1], len(rounds)) == (0, 150, 20)
    observing = [f.time for f in frames if f.round is None and f.epoch == 1][:40]
    assert observing[0] > 6.0
    assert observing[-1] == pytest.approx(12.0)
    assert frames[-1].time == pytest.approx(18.0)


def test_panel_follows_negotiation_then_commitment(short_run):
    style.apply()
    patrol = herding_patrol()
    fig, ax = style.plt.subplots()
    panel = render.PatrolPanel(ax, patrol, short_run, style.BLUE, ("h", "n", "s"))
    targets = patrol.target_positions

    panel.update(render.Frame(epoch=1, time=6.0, round=5))
    proposed = short_run.negotiation[1][5]
    for line, target in zip(panel.sight, proposed, strict=True):
        assert line.get_xydata()[1] == pytest.approx(targets[target])
        assert line.get_linestyle() == "--"

    panel.update(render.Frame(epoch=1, time=9.0, round=None))
    for line, target in zip(panel.sight, short_run.assignment[1], strict=True):
        assert line.get_xydata()[1] == pytest.approx(targets[target])
        assert line.get_linestyle() == "-"
    count = np.bincount(short_run.assignment[1], minlength=3)
    assert panel.labels[0].get_text().endswith(f"{count[0]} robot{'s' if count[0] != 1 else ''}")
    style.plt.close(fig)


@pytest.mark.parametrize("suffix", [".mp4", ".gif"])
def test_frames_are_written(tmp_path: Path, suffix: str):
    if suffix == ".mp4" and not animation.writers.is_available("ffmpeg"):
        pytest.skip("ffmpeg is not on the PATH")
    fig, ax = style.plt.subplots(figsize=(2, 2), dpi=50)
    (line,) = ax.plot([], [])
    path = render.write_frames(
        fig, lambda i: line.set_data([0, i], [0, i]), 3, tmp_path / f"clip{suffix}", fps=5
    )
    style.plt.close(fig)
    assert path.suffix == suffix
    assert path.stat().st_size > 0
