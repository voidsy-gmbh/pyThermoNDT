"""Unit tests for normalization transforms."""

import pytest
import torch

from pythermondt.data.units import dimensionless
from pythermondt.transforms import MaxNormalize, MinMaxNormalize, ZScoreNormalize


@pytest.mark.parametrize("transform_cls", [MinMaxNormalize, MaxNormalize, ZScoreNormalize])
def test_normalization_is_deterministic(transform_cls):
    """Verify all normalization transforms report is_random as False."""
    transform = transform_cls()
    assert transform.is_random is False


@pytest.mark.parametrize("transform_cls", [MinMaxNormalize, MaxNormalize, ZScoreNormalize])
@pytest.mark.parametrize("bad_eps", [0.0, -1e-12, -1.0, float("nan"), float("inf"), float("-inf")])
def test_normalization_rejects_invalid_eps(transform_cls, bad_eps):
    """Verify non-positive and non-finite eps values raise a ValueError."""
    with pytest.raises(ValueError, match="eps must be positive"):
        transform_cls(eps=bad_eps)


@pytest.mark.parametrize("transform_cls", [MinMaxNormalize, MaxNormalize, ZScoreNormalize])
def test_normalization_warns_on_large_eps(transform_cls):
    """Verify eps larger than 1e-3 triggers a UserWarning."""
    with pytest.warns(UserWarning, match="larger than 1e-3"):
        transform = transform_cls(eps=1e-2)
    assert transform.eps == 1e-2


def test_minmax_normalize_scales_to_unit_interval(thermo_sequence):
    """Verify MinMaxNormalize maps Tdata to [0, 1] and sets unit to dimensionless."""
    container = thermo_sequence(n_frames=10)
    raw_tdata = container.get_dataset("/Data/Tdata").clone()

    transform = MinMaxNormalize(eps=1e-12)
    result = transform(container)
    norm_tdata = result.get_dataset("/Data/Tdata")

    expected = (raw_tdata - raw_tdata.min()) / (raw_tdata.max() - raw_tdata.min() + 1e-12)
    torch.testing.assert_close(norm_tdata, expected)
    assert float(norm_tdata.min()) == pytest.approx(0.0, abs=1e-12)
    assert float(norm_tdata.max()) == pytest.approx(1.0, abs=1e-12)
    assert result.get_unit("/Data/Tdata") == dimensionless


def test_max_normalize_divides_by_max(thermo_sequence):
    """Verify MaxNormalize divides Tdata by max + eps and sets unit to dimensionless."""
    container = thermo_sequence(n_frames=10)
    raw_tdata = container.get_dataset("/Data/Tdata").clone()

    transform = MaxNormalize(eps=1e-12)
    result = transform(container)
    norm_tdata = result.get_dataset("/Data/Tdata")

    expected = raw_tdata / (raw_tdata.max() + 1e-12)
    torch.testing.assert_close(norm_tdata, expected)
    assert result.get_unit("/Data/Tdata") == dimensionless


def test_zscore_normalize_standardizes_distribution(thermo_sequence):
    """Verify ZScoreNormalize produces zero mean and unit standard deviation."""
    container = thermo_sequence(n_frames=10)
    raw_tdata = container.get_dataset("/Data/Tdata").clone()

    transform = ZScoreNormalize(eps=1e-12)
    result = transform(container)
    norm_tdata = result.get_dataset("/Data/Tdata")

    expected = (raw_tdata - raw_tdata.mean()) / (raw_tdata.std() + 1e-12)
    torch.testing.assert_close(norm_tdata, expected)
    assert float(norm_tdata.mean()) == pytest.approx(0.0, abs=1e-12)
    assert float(norm_tdata.std()) == pytest.approx(1.0, abs=1e-11)
    assert result.get_unit("/Data/Tdata") == dimensionless


@pytest.mark.parametrize("transform_cls", [MinMaxNormalize, MaxNormalize, ZScoreNormalize])
def test_normalization_constant_tensor_is_finite(thermo_sequence, transform_cls):
    """Verify constant Tdata tensors produce finite zeros rather than NaN or Inf."""
    container = thermo_sequence(n_frames=8)
    constant_value = 300.0 if transform_cls is not MaxNormalize else 0.0
    constant_tdata = torch.full_like(container.get_dataset("/Data/Tdata"), constant_value)
    container.update_dataset("/Data/Tdata", constant_tdata)

    result = transform_cls(eps=1e-12)(container)
    norm_tdata = result.get_dataset("/Data/Tdata")

    assert torch.isfinite(norm_tdata).all()
    torch.testing.assert_close(norm_tdata, torch.zeros_like(norm_tdata))
