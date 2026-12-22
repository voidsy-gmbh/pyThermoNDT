"""Unit tests for frequency-domain transforms (PPT, amplitude, and phase extraction)."""

import numpy as np
import pytest
import torch

from pythermondt.data.units import dimensionless, hertz, kelvin
from pythermondt.transforms import ExtractAmplitude, ExtractPhase, PulsePhaseThermography

from .utils import ThermoSequenceFactory, has_dataset

EXCITATION_SIGNAL = "/MetaData/ExcitationSignal"
TDATA = "/Data/Tdata"
DOMAIN_VALUES = "/MetaData/DomainValues"


def test_ppt_rejects_empty_freq_indices():
    """Verify passing an empty sequence to freq_indices raises a ValueError."""
    with pytest.raises(ValueError, match="freq_indices must be None or a non-empty sequence"):
        PulsePhaseThermography(freq_indices=[])


@pytest.mark.parametrize("excitation_signal", [True, False])
def test_ppt_converts_time_to_frequency(thermo_sequence: ThermoSequenceFactory, excitation_signal: bool):
    """At 20 Hz, 16 frames give nine frequency bins from 0 to 10 Hz."""
    container = thermo_sequence(n_frames=16, dt=0.05, excitation_signal=excitation_signal)
    container.update_unit(TDATA, kelvin)

    result = PulsePhaseThermography()(container)

    fft_tdata, freqs = result.get_datasets(TDATA, DOMAIN_VALUES)
    assert fft_tdata.is_complex()
    assert fft_tdata.shape[-1] == freqs.numel()
    torch.testing.assert_close(freqs, torch.linspace(0, 10, 9))
    assert result.get_unit(DOMAIN_VALUES) == hertz
    assert result.get_unit(TDATA) == kelvin
    assert not has_dataset(result, EXCITATION_SIGNAL)


def test_ppt_selects_specific_freq_indices(thermo_sequence: ThermoSequenceFactory):
    """With a one-second recording, each bin index equals its frequency in hertz."""
    container = thermo_sequence(n_frames=16, dt=1 / 16)
    indices = [0, 2, 5]
    expected_fft = torch.fft.rfft(container.get_dataset(TDATA), dim=-1)[..., indices]

    result = PulsePhaseThermography(freq_indices=indices)(container)

    fft_tdata, freqs = result.get_datasets(TDATA, DOMAIN_VALUES)
    torch.testing.assert_close(fft_tdata, expected_fft)
    torch.testing.assert_close(freqs, torch.tensor([0.0, 2.0, 5.0]))


@pytest.mark.parametrize("bad_indices", [[-1], [9], [0, 12]])
def test_ppt_rejects_out_of_range_freq_indices(thermo_sequence: ThermoSequenceFactory, bad_indices: list[int]):
    """A real FFT of 16 frames only has bins 0 through 8."""
    container = thermo_sequence(n_frames=16)

    with pytest.raises(ValueError, match="freq_indices must be in range"):
        PulsePhaseThermography(freq_indices=bad_indices)(container)


def test_ppt_rejects_non_time_domain_data(thermo_sequence: ThermoSequenceFactory):
    """Verify PPT raises ValueError if DomainValues is already in frequency domain."""
    container = thermo_sequence(n_frames=16)
    freq_container = PulsePhaseThermography()(container)

    with pytest.raises(ValueError, match="requires time-domain data"):
        PulsePhaseThermography()(freq_container)


def test_ppt_rejects_fewer_than_two_time_points(thermo_sequence: ThermoSequenceFactory):
    """Verify PPT raises ValueError when fewer than 2 frames are provided."""
    container = thermo_sequence(n_frames=1)

    with pytest.raises(ValueError, match="at least two time points"):
        PulsePhaseThermography()(container)


@pytest.mark.parametrize("bad_dt", [0.0, -0.01])
def test_ppt_rejects_non_positive_dt(thermo_sequence: ThermoSequenceFactory, bad_dt: float):
    """Uniform timestamps must still increase."""
    container = thermo_sequence(n_frames=8, dt=bad_dt)

    with pytest.raises(ValueError, match="strictly increasing"):
        PulsePhaseThermography()(container)


@pytest.mark.parametrize("timestamp", [np.inf, np.nan])
def test_ppt_rejects_non_finite_timestamps(thermo_sequence: ThermoSequenceFactory, timestamp: float):
    """A non-finite timestamp cannot define the frequency spacing."""
    container = thermo_sequence(n_frames=2)
    container.update_dataset(DOMAIN_VALUES, torch.tensor([0.0, timestamp], dtype=torch.float64))

    with pytest.raises(ValueError, match="finite"):
        PulsePhaseThermography()(container)


def test_ppt_rejects_time_reversal_within_tolerance(thermo_sequence: ThermoSequenceFactory):
    """The uniformity check's absolute tolerance must not hide a backwards step."""
    container = thermo_sequence(n_frames=3)
    container.update_dataset(DOMAIN_VALUES, torch.tensor([0.0, 1e-9, 0.0], dtype=torch.float64))

    with pytest.raises(ValueError, match="strictly increasing"):
        PulsePhaseThermography()(container)


def test_ppt_rejects_non_uniform_domain_values(thermo_sequence: ThermoSequenceFactory):
    """Verify PPT raises ValueError when DomainValues are not uniformly spaced."""
    container = thermo_sequence(n_frames=3)
    container.update_dataset(DOMAIN_VALUES, torch.tensor([0.0, 0.01, 0.03], dtype=torch.float64))

    with pytest.raises(ValueError, match="uniformly spaced"):
        PulsePhaseThermography()(container)


def test_extract_amplitude_computes_magnitude(thermo_sequence: ThermoSequenceFactory):
    """Verify ExtractAmplitude returns real magnitude while preserving data unit."""
    container = thermo_sequence(n_frames=16)
    container.update_unit(TDATA, kelvin)
    freq_container = PulsePhaseThermography()(container)
    expected = torch.abs(freq_container.get_dataset(TDATA))

    result = ExtractAmplitude()(freq_container)

    torch.testing.assert_close(result.get_dataset(TDATA), expected)
    assert result.get_unit(TDATA) == kelvin


def test_extract_amplitude_rejects_real_data(thermo_sequence: ThermoSequenceFactory):
    """Amplitude extraction requires complex input."""
    container = thermo_sequence()

    with pytest.raises(ValueError, match="Data must be complex"):
        ExtractAmplitude()(container)


@pytest.mark.parametrize("unwrap", [False, True])
def test_extract_phase_matches_numpy(thermo_sequence: ThermoSequenceFactory, unwrap: bool):
    """Compare phase with NumPy for jumps in both directions and steps of exactly pi."""
    angles = torch.tensor([0.0, np.pi, 0.0, 2.5, -2.5, -1.5, 2.0, 1.0], dtype=torch.float64)
    angles = torch.stack([angles, -angles]).unsqueeze(0)
    complex_tdata = torch.polar(torch.ones_like(angles), angles)
    container = thermo_sequence(n_frames=8, height=1, width=2)
    container.update_dataset(TDATA, complex_tdata)

    expected = np.angle(complex_tdata.numpy())
    if unwrap:
        expected = np.unwrap(expected, axis=-1)

    result = ExtractPhase(unwrap=unwrap)(container)

    torch.testing.assert_close(result.get_dataset(TDATA), torch.from_numpy(expected))
    assert result.get_unit(TDATA) == dimensionless


def test_extract_phase_preserves_single_bin_phase(thermo_sequence: ThermoSequenceFactory):
    """A one-frame delay in four frames shifts the first harmonic by -pi/2."""
    container = thermo_sequence(n_frames=4, height=1, width=1)
    container.update_dataset(TDATA, torch.tensor([[[0.0, 1.0, 0.0, 0.0]]]))
    freq_container = PulsePhaseThermography(freq_indices=[1])(container)

    result = ExtractPhase(unwrap=True)(freq_container)

    torch.testing.assert_close(result.get_dataset(TDATA), torch.tensor([[[-np.pi / 2]]]))


def test_extract_phase_rejects_real_data(thermo_sequence: ThermoSequenceFactory):
    """Phase extraction requires complex input."""
    container = thermo_sequence()

    with pytest.raises(ValueError, match="Data must be complex"):
        ExtractPhase()(container)
