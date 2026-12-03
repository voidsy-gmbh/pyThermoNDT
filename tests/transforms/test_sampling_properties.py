"""Tests for sampling invariants using Hypothesis.

Create a fresh container in each example because sampling transforms modify it in place.
Pytest runs function-scoped fixtures once per test case, not once per Hypothesis example.
"""

import pytest
import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st

from pythermondt.data import ThermoContainer
from pythermondt.data.units import hertz, second
from pythermondt.transforms import NonUniformSampling, SelectFrameRange, SelectFrames

EXCITATION_SIGNAL = "/MetaData/ExcitationSignal"
TDATA = "/Data/Tdata"
DOMAIN_VALUES = "/MetaData/DomainValues"


@pytest.mark.parametrize("time_domain", [False, True], ids=["frequency", "time"])
@pytest.mark.parametrize("with_excitation", [False, True], ids=["no_excitation", "excitation"])
@pytest.mark.parametrize("select_range", [False, True], ids=["indices", "range"])
@settings(max_examples=50, deadline=None)
@given(
    data=st.data(),
    n_frames=st.integers(1, 48),
    height=st.integers(1, 4),
    width=st.integers(1, 4),
    origin=st.integers(1, 100),
    step=st.sampled_from([0.001, 0.01, 0.1, 1.0, 10.0]),
)
def test_selection_preserves_alignment(
    data: st.DataObject,
    n_frames: int,
    height: int,
    width: int,
    origin: int,
    step: float,
    time_domain: bool,
    with_excitation: bool,
    select_range: bool,
) -> None:
    """Selection preserves frame identity and resets only the time origin."""
    transform: SelectFrameRange | SelectFrames
    # Draw bounds from the generated frame count so every selection is valid and non-empty.
    if select_range:
        start = data.draw(st.integers(0, n_frames - 1), label="start")
        end = data.draw(st.integers(start, n_frames - 1), label="end")
        indices = list(range(start, end + 1))
        transform = SelectFrameRange(start, end)
    else:
        # Allow duplicates and reordering: SelectFrames must preserve the requested sequence.
        indices = data.draw(st.lists(st.integers(0, n_frames - 1), min_size=1, max_size=48), label="indices")
        transform = SelectFrames(indices)

    container = ThermoContainer()
    # Unique values expose incorrect frame selection at any spatial location.
    thermal = torch.arange(height * width * n_frames, dtype=torch.float64).reshape(height, width, n_frames)
    domain = origin + step * torch.arange(n_frames, dtype=torch.float64)
    signal = torch.arange(n_frames, dtype=torch.float64) ** 2
    container.update_datasets((TDATA, thermal), (DOMAIN_VALUES, domain))
    unit = second if time_domain else hertz
    container.update_unit(DOMAIN_VALUES, unit)
    if with_excitation:
        container.update_dataset(EXCITATION_SIGNAL, signal)
    else:
        container.remove_dataset(EXCITATION_SIGNAL)

    result = transform(container)

    # Build references frame by frame, independently of bulk tensor indexing.
    expected_thermal = torch.stack([thermal[..., index] for index in indices], dim=-1)
    expected_domain = torch.tensor([origin + step * index for index in indices], dtype=torch.float64)
    if time_domain:
        expected_domain -= origin + step * indices[0]
    assert torch.equal(result.get_dataset(TDATA), expected_thermal)
    assert torch.equal(result.get_dataset(DOMAIN_VALUES), expected_domain)
    assert result.get_unit(DOMAIN_VALUES) == unit
    if with_excitation:
        assert torch.equal(result.get_dataset(EXCITATION_SIGNAL), torch.tensor(indices, dtype=torch.float64) ** 2)
    else:
        assert EXCITATION_SIGNAL not in result.get_all_dataset_paths()


# PyTorch initialization and thread scheduling are not performance assertions.
@settings(max_examples=100, deadline=None)
@given(
    data=st.data(),
    n_frames=st.integers(2, 64),
    height=st.integers(1, 4),
    width=st.integers(1, 4),
    step=st.sampled_from([0.001, 0.01, 0.1, 1.0]),
    slope=st.integers(-20, 20),
    offset=st.integers(-100, 100),
    tau=st.sampled_from([0.01, 0.1, 1.0, 10.0]),
)
def test_linear_sampling_preserves_affine_signals(
    data: st.DataObject,
    n_frames: int,
    height: int,
    width: int,
    step: float,
    slope: int,
    offset: int,
    tau: float,
) -> None:
    """Check that linear interpolation preserves straight-line signals.

    The thermal data and excitation signal each follow a line a*t+b. For example,
    a signal defined by 2*t+1 has values 3 and 5 at t=1 and t=2. Linear interpolation
    at t=1.5 must give 4, the same as evaluating the line directly.

    Evaluate each input line at the returned sample times to check the output values.
    """
    # test_sampling.py covers the single-sample NaN regression.
    n_samples = data.draw(st.integers(2, n_frames), label="n_samples")
    domain = torch.arange(n_frames, dtype=torch.float64) * step
    # Distinct pixel offsets expose mixing of spatial locations during interpolation.
    spatial_offset = torch.arange(height * width, dtype=torch.float64).reshape(height, width, 1)
    thermal = slope * domain + offset + spatial_offset
    signal = -2 * domain + 3
    container = ThermoContainer()
    container.update_datasets((TDATA, thermal), (DOMAIN_VALUES, domain), (EXCITATION_SIGNAL, signal))

    result = NonUniformSampling(n_samples, tau=tau, interpolate="linear")(container)

    sampled_domain = result.get_dataset(DOMAIN_VALUES)
    assert sampled_domain.shape == (n_samples,)
    assert result.get_dataset(TDATA).shape == (height, width, n_samples)
    assert torch.all(sampled_domain[1:] > sampled_domain[:-1])
    # Float64 roundoff can put the analytically exact endpoint just outside the interval.
    assert sampled_domain.min().item() >= -1e-12
    assert sampled_domain.max().item() <= domain[-1].item() + 1e-12
    torch.testing.assert_close(sampled_domain[[0, -1]], domain[[0, -1]], rtol=1e-12, atol=1e-12)
    # Evaluate the analytical signals at returned times, without repeating the interpolation algorithm.
    torch.testing.assert_close(
        result.get_dataset(TDATA), slope * sampled_domain + offset + spatial_offset, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(result.get_dataset(EXCITATION_SIGNAL), -2 * sampled_domain + 3, rtol=1e-12, atol=1e-12)


@settings(max_examples=50, deadline=None)
@given(
    n_frames=st.integers(3, 64),
    step=st.sampled_from([0.001, 0.01, 0.1, 1.0]),
    tau=st.sampled_from([0.01, 0.1, 1.0, 10.0]),
)
@example(n_frames=5, step=1.0, tau=1.0)
def test_linear_sampling_uses_neighboring_frames(n_frames: int, step: float, tau: float) -> None:
    """Check that linear interpolation uses the two frames around each sample time.

    A straight-line signal gives the same answer even with the wrong pair of frames.
    For a synthetic thermal signal t², interpolation at t=1.5 between frames at
    t=1 and t=2 gives 2.5, while using t=0 and t=1 gives 1.5.

    In general, if a sample is a fraction f of the way from one frame to the next,
    the line between those frames lies step² * f * (1 - f) above t².
    """
    domain = torch.arange(n_frames, dtype=torch.float64) * step
    thermal = domain.square().reshape(1, 1, n_frames)
    container = ThermoContainer()
    container.update_datasets((TDATA, thermal), (DOMAIN_VALUES, domain), (EXCITATION_SIGNAL, torch.zeros_like(domain)))

    # Three output samples include an interior time; the explicit example places it between frames.
    result = NonUniformSampling(3, tau=tau, interpolate="linear")(container)

    sampled_times = result.get_dataset(DOMAIN_VALUES)
    frame_fraction = (sampled_times / step).frac()
    expected_thermal = sampled_times.square() + step**2 * frame_fraction * (1 - frame_fraction)
    torch.testing.assert_close(result.get_dataset(TDATA)[0, 0], expected_thermal, rtol=1e-12, atol=1e-12)
