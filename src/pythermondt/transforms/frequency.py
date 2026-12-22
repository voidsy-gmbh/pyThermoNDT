import math
from collections.abc import Sequence

import torch

from ..data import DataContainer
from ..data.units import dimensionless, hertz
from .base import ThermoTransform


class PulsePhaseThermography(ThermoTransform):
    """Transform thermal data from time domain to frequency domain using FFT.

    Applies FFT to temperature data and stores complex-valued frequency components
    at specified frequencies. The complex representation preserves both amplitude
    and phase information, which can be extracted as needed for analysis.

    The time-domain data at **/Data/Tdata** is replaced with complex frequency components,
    and **/MetaData/DomainValues** is updated from time (seconds) to frequency (hertz).
    Any existing **/MetaData/ExcitationSignal** is removed as it has no meaning in the
    frequency domain.
    """

    def __init__(self, freq_indices: Sequence[int] | None = None):
        """Initialize PPT transform.

        Args:
            freq_indices: Specific frequency bin indices to keep after FFT. If None, all frequencies are retained.
                Index 0 = DC component, 1 = first harmonic, etc.

        Raises:
            ValueError: If freq_indices is an empty sequence.
        """
        super().__init__()
        if freq_indices is not None and len(freq_indices) == 0:
            raise ValueError("freq_indices must be None or a non-empty sequence")

        self.freq_indices = list(freq_indices) if freq_indices is not None else None

    def forward(self, container: DataContainer) -> DataContainer:
        # Extract data
        tdata, domain_values = container.get_datasets("/Data/Tdata", "/MetaData/DomainValues")

        # Verify time domain
        if container.get_unit("/MetaData/DomainValues").quantity != "time":
            raise ValueError("PulsePhaseThermography requires time-domain data")

        if domain_values.numel() < 2:
            raise ValueError("PulsePhaseThermography requires at least two time points to compute frequency spacing")

        # Check each time step because the uniformity tolerance can hide small reversals.
        diffs = torch.diff(domain_values)
        if not torch.all(torch.isfinite(diffs) & (diffs > 0)):
            raise ValueError("Domain values must be finite and strictly increasing for FFT")

        # Validate uniform sampling (required for FFT frequency calculation)
        dt = diffs[0]
        if not torch.allclose(diffs, dt, rtol=1e-5):
            raise ValueError("Domain values must be uniformly spaced for FFT")

        # Compute FFT along time axis (dim=-1)
        # Use rfft to only get positive frequencies below the Nyquist limit
        fft_result = torch.fft.rfft(tdata, dim=-1)

        # Calculate frequency bins
        freqs = torch.fft.rfftfreq(len(domain_values), d=dt.item())

        # Select specific frequencies if requested
        if self.freq_indices is not None:
            # Validate indices
            max_idx = fft_result.shape[-1]
            if any(idx < 0 or idx >= max_idx for idx in self.freq_indices):
                raise ValueError(f"freq_indices must be in range [0, {max_idx - 1}], got {self.freq_indices}")

            fft_result = fft_result[..., self.freq_indices]
            freqs = freqs[self.freq_indices]

        # Update container with complex FFT results
        container.update_dataset("/Data/Tdata", fft_result)  # Unit stays the same
        container.update_dataset("/MetaData/DomainValues", freqs)
        container.update_unit("/MetaData/DomainValues", hertz)  # Unit is now frequency (hertz)
        # TODO: Refactor once public API of DataContainer is improved
        if container._is_datanode("/MetaData/ExcitationSignal"):  # pylint: disable=protected-access
            container.remove_dataset(
                "/MetaData/ExcitationSignal"
            )  # ExcitationSignal is meaningless in frequency domain
        return container


class ExtractAmplitude(ThermoTransform):
    """Extract amplitude images from complex thermal data."""

    def forward(self, container: DataContainer) -> DataContainer:
        tdata = container.get_dataset("/Data/Tdata")

        if not torch.is_complex(tdata):
            raise ValueError(
                "Data must be complex (FFT result). Apply PulsePhaseThermography transform first to "
                "convert time-domain data to frequency domain."
            )

        # Extract amplitude
        amplitude = torch.abs(tdata)
        container.update_dataset("/Data/Tdata", amplitude)  # Unit stays the same
        return container


class ExtractPhase(ThermoTransform):
    """Extract phase images from complex thermal data."""

    def __init__(self, unwrap: bool = True) -> None:
        """Initialize phase extraction transform.

        Args:
            unwrap: If True, the phase information is unwrapped to avoid discontinuities. Defaults to True.
        """
        super().__init__()
        self.unwrap = unwrap

    def _unwrap(self, phase: torch.Tensor, discont: float = math.pi, dim: int = -1) -> torch.Tensor:
        """Unwrap phase information along the specified dimension. Matches numpy.unwrap behavior.

        Args:
            phase: Input tensor containing phase values in radians.
            discont: Discontinuity threshold, typically set to pi.
            dim: Dimension along which to unwrap the phase. Default is the last dimension.
        """
        # Normalize dim to positive index
        dim = dim if dim >= 0 else phase.ndim + dim

        # Compute differences along specified dimension
        d = torch.diff(phase, dim=dim)
        d_mod = (d + discont) % (2 * discont) - discont

        # Handle edge case where difference is exactly -discont
        mask = (d_mod == -discont) & (d > 0)
        d_mod = torch.where(mask, torch.full_like(d_mod, discont), d_mod)

        # Compute correction and accumulate
        corr = d_mod - d
        correction = torch.cumsum(corr, dim=dim)

        # Pad on the correct dimension to account for reduced size after diff
        pad_shape = list(correction.shape)
        pad_shape[dim] = 1
        zeros = torch.zeros(pad_shape, dtype=phase.dtype, device=phase.device)
        correction = torch.cat([zeros, correction], dim=dim)

        return phase + correction

    def forward(self, container: DataContainer) -> DataContainer:
        tdata = container.get_dataset("/Data/Tdata")

        if not torch.is_complex(tdata):
            raise ValueError(
                "Data must be complex (FFT result). Apply PulsePhaseThermography transform first to "
                "convert time-domain data to frequency domain."
            )

        # Extract phase and unwrap
        phase = torch.angle(tdata)
        if self.unwrap:
            phase = self._unwrap(phase, dim=-1)
        container.update_dataset("/Data/Tdata", phase)
        container.update_unit("/Data/Tdata", dimensionless)  # Phase images are now radians (dimensionless)
        return container
