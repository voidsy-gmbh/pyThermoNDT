from io import StringIO

import pytest

from pythermondt.io.backends.progress import TqdmCallback


@pytest.mark.parametrize(("total", "delay"), [(12, 4.0), (40 * 1024**2, 0.0)])
def test_cumulative_progress_learns_total(total, delay):
    """The reported bytes never decrease, and display delay follows the transfer size."""
    with TqdmCallback(total=None, desc="Downloading", file=StringIO()) as progress:
        progress.cumulative_callback(4, total)
        assert progress.total == total
        assert progress.delay == delay

        progress.cumulative_callback(2, total)
        assert progress.n == 4

        progress.cumulative_callback(total, total)
        assert progress.n == total


def test_cumulative_progress_preserves_count_when_total_arrives_later():
    """An older callback can supply the total without moving progress backwards."""
    with TqdmCallback(total=None, desc="Downloading", file=StringIO()) as progress:
        progress.cumulative_callback(4, None)
        progress.cumulative_callback(2, 12)

        assert progress.total == 12
        assert progress.n == 4
