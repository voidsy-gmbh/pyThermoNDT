from io import StringIO

import pytest
from tqdm import notebook, std

from pythermondt.io.backends import progress


@pytest.mark.parametrize(("elapsed", "expected"), [(1.0, ""), (5.0, "100% (00:05)")])
def test_small_transfer_respects_display_delay(monkeypatch, elapsed, expected):
    """A fast transfer is silent; a slow transfer reports progress and elapsed time."""
    current_time = 100.0

    def clock():
        return current_time

    monkeypatch.setattr(progress, "tqdm", std.tqdm)
    monkeypatch.setattr(progress, "monotonic", clock, raising=False)
    monkeypatch.setattr(std, "time", clock)
    output = StringIO()

    bar_format = "{percentage:.0f}% ({elapsed})"
    with progress.TqdmCallback(total=None, desc="Downloading", file=output, bar_format=bar_format) as bar:
        current_time += elapsed
        bar.cumulative_callback(12, 12)

    assert output.getvalue().strip() == expected


@pytest.mark.parametrize(("total", "visible"), [(12, False), (40 * 1024**2, True)])
def test_notebook_progress_visibility(monkeypatch, total, visible):
    """A fast small transfer stays hidden, while a large transfer displays its widget."""
    monkeypatch.setattr(progress, "tqdm", notebook.tqdm)
    displayed_widgets = []
    monkeypatch.setattr(notebook, "display", displayed_widgets.append)

    with progress.TqdmCallback(total=None, desc="Downloading", file=StringIO()) as bar:
        bar.cumulative_callback(total, total)
        assert len(displayed_widgets) == int(visible)
        if visible:
            assert displayed_widgets[0].children[1].max == total


def test_cumulative_progress_preserves_count_when_total_arrives_later(monkeypatch):
    """Older callbacks never reduce the count, even if they supply the total."""
    monkeypatch.setattr(progress, "tqdm", std.tqdm)
    output = StringIO()
    with progress.TqdmCallback(
        total=None, desc="Downloading", delay=0, file=output, mininterval=0, unit_scale=False, bar_format="{n}/{total}"
    ) as bar:
        bar.cumulative_callback(4, None)
        bar.cumulative_callback(2, 12)
        assert output.getvalue().endswith("4/12")
        bar.cumulative_callback(3, 12)
        assert output.getvalue().endswith("4/12")
        bar.cumulative_callback(12, 12)
        assert output.getvalue().endswith("12/12")


def test_incremental_progress_without_total(monkeypatch: pytest.MonkeyPatch):
    """Byte increments report their running sum even when no total is available."""
    monkeypatch.setattr(progress, "tqdm", std.tqdm)
    output = StringIO()
    with progress.TqdmCallback(
        total=None,
        desc="Downloading",
        delay=0,
        file=output,
        mininterval=0,
        unit_scale=False,
        bar_format="{n_fmt} {unit}",
    ) as bar:
        assert output.getvalue() == ""
        bar.callback(4)
        assert output.getvalue().endswith("4 B")
        bar.callback(8)
        assert output.getvalue().endswith("12 B")
