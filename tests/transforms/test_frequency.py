"""Unit tests for frequency-domain transforms (PPT, amplitude, and phase extraction)."""

import math

import pytest
import torch

from pythermondt.data.units import dimensionless, hertz, kelvin
from pythermondt.transforms import ExtractAmplitude, ExtractPhase, PulsePhaseThermography


@pytest.mark.parametrize("transform_cls", [PulsePhaseThermography, ExtractAmplitude, ExtractPhase])
def test_frequency_transforms_are_deterministic(transform_cls):
    """Verify all frequency transforms report is_random as False."""
    assert transform_cls().is_random is False


@pytest.mark.parametrize("empty_indices", [[], (), range(0)])
def test_ppt_rejects_empty_freq_indices(empty_indices):
    """Verify passing an empty sequence to freq_indices raises a ValueError."""
    with pytest.raises(ValueError, match="freq_indices cannot be empty"):
        PulsePhaseThermography(freq_indices=empty_indices)


def test_ppt_converts_time_to_frequency_and_removes_excitation(thermo_sequence):
    """Verify PPT computes rfft, sets DomainValues unit to hertz, and removes ExcitationSignal."""
    container = thermo_sequence(n_frames=16, dt=0.05, excitation_signal=True)
    container.update_unit("/Data/Tdata", kelvin)
    raw_tdata = container.get_dataset("/Data/Tdata").clone()

    result = PulsePhaseThermography()(container)
    fft_tdata = result.get_dataset("/Data/Tdata")
    freqs = result.get_dataset("/MetaData/DomainValues")

    assert torch.is_complex(fft_tdata)
    torch.testing.assert_close(fft_tdata, torch.fft.rfft(raw_tdata, dim=-1))
    torch.testing.assert_close(freqs, torch.fft.rfftfreq(16, d=0.05))
    assert result.get_unit("/MetaData/DomainValues") == hertz
    assert result.get_unit("/Data/Tdata") == kelvin
    assert "/MetaData/ExcitationSignal" not in result.nodes


def test_ppt_works_without_excitation_signal(thermo_sequence):
    """Verify PPT succeeds when ExcitationSignal is absent from the container."""
    container = thermo_sequence(n_frames=12, excitation_signal=False)
    result = PulsePhaseThermography()(container)

    assert torch.is_complex(result.get_dataset("/Data/Tdata"))
    assert result.get_unit("/MetaData/DomainValues") == hertz


def test_ppt_selects_specific_freq_indices(thermo_sequence):
    """Verify freq_indices filters both Tdata frequency bins and DomainValues."""
    container = thermo_sequence(n_frames=16, dt=0.02)
    raw_tdata = container.get_dataset("/Data/Tdata").clone()
    indices = [0, 2, 5]

    result = PulsePhaseThermography(freq_indices=indices)(container)
    fft_tdata = result.get_dataset("/Data/Tdata")
    freqs = result.get_dataset("/MetaData/DomainValues")

    expected_fft = torch.fft.rfft(raw_tdata, dim=-1)[..., indices]
    expected_freqs = torch.fft.rfftfreq(16, d=0.02)[indices]

    assert fft_tdata.shape[-1] == len(indices)
    torch.testing.assert_close(fft_tdata, expected_fft)
    torch.testing.assert_close(freqs, expected_freqs)


@pytest.mark.parametrize("bad_indices", [[-1], [9], [0, 12]])
def test_ppt_rejects_out_of_range_freq_indices(thermo_sequence, bad_indices):
    """Verify out-of-bounds frequency indices raise a ValueError."""
    # n_frames=16 -> rfft produces 9 bins (valid indices 0..8)
    container = thermo_sequence(n_frames=16)
    with pytest.raises(ValueError, match="freq_indices must be in range"):
        PulsePhaseThermography(freq_indices=bad_indices)(container)


def test_ppt_rejects_non_time_domain_data(thermo_sequence):
    """Verify PPT raises ValueError if DomainValues is already in frequency domain."""
    container = thermo_sequence(n_frames=16)
    freq_container = PulsePhaseThermography()(container)

    with pytest.raises(ValueError, match="requires time-domain data"):
        PulsePhaseThermography()(freq_container)


def test_ppt_rejects_fewer_than_two_time_points(thermo_sequence):
    """Verify PPT raises ValueError when fewer than 2 frames are provided."""
    container = thermo_sequence(n_frames=1)
    with pytest.raises(ValueError, match="at least two time points"):
        PulsePhaseThermography()(container)


@pytest.mark.parametrize("bad_dt", [0.0, -0.01])
def test_ppt_rejects_non_positive_dt(thermo_sequence, bad_dt):
    """Verify constant or decreasing DomainValues raise a ValueError."""
    container = thermo_sequence(n_frames=8, dt=bad_dt)
    with pytest.raises(ValueError, match="strictly increasing"):
        PulsePhaseThermography()(container)


def test_ppt_rejects_non_uniform_domain_values(thermo_sequence):
    """Verify PPT raises ValueError when DomainValues are not uniformly spaced."""
    container = thermo_sequence(n_frames=8)
    non_uniform = torch.tensor([0.0, 0.01, 0.02, 0.05, 0.06, 0.07, 0.08, 0.09], dtype=torch.float64)
    container.update_dataset("/MetaData/DomainValues", non_uniform)

    with pytest.raises(ValueError, match="uniformly spaced"):
        PulsePhaseThermography()(container)


def test_extract_amplitude_computes_magnitude(thermo_sequence):
    """Verify ExtractAmplitude returns real magnitude while preserving data unit."""
    container = thermo_sequence(n_frames=16)
    container.update_unit("/Data/Tdata", kelvin)
    freq_container = PulsePhaseThermography()(container)
    complex_tdata = freq_container.get_dataset("/Data/Tdata").clone()

    result = ExtractAmplitude()(freq_container)
    amp_tdata = result.get_dataset("/Data/Tdata")

    assert not torch.is_complex(amp_tdata)
    torch.testing.assert_close(amp_tdata, torch.abs(complex_tdata))
    assert result.get_unit("/Data/Tdata") == kelvin


def test_extract_amplitude_rejects_real_time_domain_data(thermo_sequence):
    """Verify ExtractAmplitude raises ValueError if input is not complex."""
    container = thermo_sequence(n_frames=16)
    with pytest.raises(ValueError, match="Data must be complex"):
        ExtractAmplitude()(container)


def test_extract_phase_wrapped_and_unwrapped(thermo_sequence):
    """Verify ExtractPhase produces radians, sets unit to dimensionless, and unwraps jumps."""
    angles = torch.tensor([0.0, 1.0, 2.0, 3.0, -2.5, -1.5, -0.5, 0.5], dtype=torch.float64)
    complex_tdata = torch.polar(torch.ones_like(angles), angles).view(1, 1, 8).expand(4, 5, 8).clone()

    wrapped_container = thermo_sequence(n_frames=8)
    wrapped_container.update_dataset("/Data/Tdata", complex_tdata.clone())
    wrapped_result = ExtractPhase(unwrap=False)(wrapped_container)
    wrapped_phase = wrapped_result.get_dataset("/Data/Tdata")

    torch.testing.assert_close(wrapped_phase, torch.angle(complex_tdata))
    assert wrapped_result.get_unit("/Data/Tdata") == dimensionless

    unwrapped_container = thermo_sequence(n_frames=8)
    unwrapped_container.update_dataset("/Data/Tdata", complex_tdata.clone())
    unwrapped_result = ExtractPhase(unwrap=True)(unwrapped_container)
    unwrapped_phase = unwrapped_result.get_dataset("/Data/Tdata")

    diffs = torch.diff(unwrapped_phase, dim=-1)
    assert torch.all(torch.abs(diffs) < math.pi)
    assert unwrapped_result.get_unit("/Data/Tdata") == dimensionless


def test_extract_phase_single_frequency_bin_unwraps_cleanly(thermo_sequence):
    """Verify ExtractPhase with unwrap=True handles a single-bin frequency spectrum."""
    container = thermo_sequence(n_frames=8)
    freq_container = PulsePhaseThermography(freq_indices=[1])(container)

    result = ExtractPhase(unwrap=True)(freq_container)
    phase = result.get_dataset("/Data/Tdata")

    assert phase.shape[-1] == 1
    assert torch.isfinite(phase).all()
    assert result.get_unit("/Data/Tdata") == dimensionless


def test_extract_phase_rejects_real_time_domain_data(thermo_sequence):
    """Verify ExtractPhase raises ValueError if input is not complex."""
    container = thermo_sequence(n_frames=16)
    with pytest.raises(ValueError, match="Data must be complex"):
        ExtractPhase()(container)
