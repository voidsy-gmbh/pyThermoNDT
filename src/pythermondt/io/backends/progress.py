from threading import Lock

from tqdm.auto import tqdm

TQDM_DEFAULT_KWARGS = {
    "unit": "B",
    "unit_scale": True,
    "unit_divisor": 1024,
    "leave": False,
}


def get_tqdm_delay(file_size: int, delay: float = 4.0) -> float:
    """Get delay value based on file size."""
    return delay if file_size < 40 * 1024 * 1024 else 0


def get_tqdm_default_kwargs(file_size: int = 0, delay: float = 4.0) -> dict:
    """Get default tqdm kwargs."""
    return {**TQDM_DEFAULT_KWARGS, "total": file_size, "delay": get_tqdm_delay(file_size, delay)}


class TqdmCallback(tqdm):
    """Progress bar for transfer callbacks that report increments or cumulative bytes."""

    def __init__(self, total: int | None, desc: str, delay: float = 4.0, **kwargs):
        """Initialize with automatic delay-based display.

        Args:
            total (int | None): Total bytes expected, if known.
            desc (str): Progress description.
            delay (float, optional): Display delay in seconds for transfers smaller than 40 MiB.
            **kwargs: Additional tqdm arguments.
        """
        merged_kwargs = {
            **TQDM_DEFAULT_KWARGS,
            "total": total,
            "desc": desc,
            "delay": get_tqdm_delay(total or 0, delay),
            **kwargs,  # User overrides
        }
        super().__init__(**merged_kwargs)
        self._small_transfer_delay = delay
        self._progress_lock = Lock()

    def set_total(self, total: int) -> None:
        """Start progress tracking once the total size is known."""
        if not self.disable:
            self.delay = get_tqdm_delay(total, self._small_transfer_delay)
        # Reset also updates the progress bar range in notebooks.
        self.reset(total=total)

    def callback(self, bytes_amount: int) -> None:
        """Advance by the number of bytes transferred since the last callback."""
        self.update(bytes_amount)

    def cumulative_callback(self, current_bytes: int, _total_bytes: int | None) -> None:
        """Update from a cumulative byte count, ignoring stale reports from parallel workers."""
        with self._progress_lock:
            new_bytes = current_bytes - self.n
            if new_bytes > 0:
                self.update(new_bytes)
