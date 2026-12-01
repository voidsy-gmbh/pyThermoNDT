from threading import Lock
from time import monotonic
from types import TracebackType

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


def get_tqdm_default_kwargs(file_size: int | None = 0, delay: float = 4.0) -> dict:
    """Get default tqdm kwargs."""
    return {**TQDM_DEFAULT_KWARGS, "total": file_size, "delay": get_tqdm_delay(file_size or 0, delay)}


class TqdmCallback:
    """Adapt transfer callbacks to tqdm, deferring bar creation when the total is unknown."""

    def __init__(self, total: int | None, desc: str, delay: float = 4.0, **kwargs: object) -> None:
        """Configure progress reporting for a transfer.

        Args:
            total (int | None): Total bytes expected, if known.
            desc (str): Progress description.
            delay (float, optional): Display delay in seconds for transfers smaller than 40 MiB.
            **kwargs: Additional tqdm arguments.
        """
        self.__started_at = monotonic() if total is None else None
        self.__bar_kwargs = {"desc": desc, **kwargs}
        self.__small_transfer_delay = delay
        self.__bar = self._create_bar(total) if total is not None else None
        self.__reported_bytes = 0
        self.__progress_lock = Lock()

    def __enter__(self) -> "TqdmCallback":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        if self.__bar is not None:
            self.__bar.__exit__(exc_type, exc, traceback)

    def callback(self, bytes_amount: int) -> None:
        """Advance by the number of bytes transferred since the last callback."""
        if self.__bar is None:
            self.__bar = self._create_bar(None)
        self.__bar.update(bytes_amount)

    def cumulative_callback(self, current_bytes: int, total_bytes: int | None) -> None:
        """Advance to the highest reported count once the total is known."""
        # Parallel range requests can report progress from different threads.
        with self.__progress_lock:
            self.__reported_bytes = max(self.__reported_bytes, current_bytes)
            if self.__bar is None:
                if total_bytes is None:
                    return
                self.__bar = self._create_bar(total_bytes)

            new_bytes = self.__reported_bytes - self.__bar.n
            if new_bytes > 0:
                self.__bar.update(new_bytes)

    def _create_bar(self, total: int | None) -> tqdm:
        """Pass the size and delay to the notebook widget at construction."""
        defaults = get_tqdm_default_kwargs(total, self.__small_transfer_delay)
        progress_bar = tqdm(**(defaults | self.__bar_kwargs))
        if self.__started_at is not None and not progress_bar.disable:
            # Include time spent before the first callback in the delay and transfer rate.
            elapsed = monotonic() - self.__started_at
            progress_bar.start_t -= elapsed
            progress_bar.last_print_t -= elapsed
        return progress_bar
