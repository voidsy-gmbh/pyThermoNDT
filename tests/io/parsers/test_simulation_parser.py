import io
import json
from re import escape
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
from scipy.io import savemat

from pythermondt.data import ThermoContainer, container_diff
from pythermondt.io.parsers import SimulationParser
from pythermondt.io.utils import IOPathWrapper
from tests.utils import format_container_diff

if TYPE_CHECKING:
    from pathlib import Path


def test_simulation_parser_empty_bytes():
    """Test that SimulationParser raises appropriate error with empty BytesIO."""
    empty_bytes = IOPathWrapper(io.BytesIO())
    with pytest.raises(ValueError, match=escape("The given IOPathWrapper object is empty")):
        SimulationParser.parse(empty_bytes)


def test_simulation_parser_invalid_bytes():
    """Test that SimulationParser raises appropriate error with invalid MAT file."""
    invalid_bytes = IOPathWrapper(io.BytesIO(b"not a mat file"))
    with pytest.raises(ValueError, match=escape("The given IOPathWrapper object does not contain a valid .mat file")):
        SimulationParser.parse(invalid_bytes)


@patch("pythermondt.io.parsers.simulation_parser.pymatreader.read_mat")
def test_simulation_parser_basic_parsing(mock_loadmat):
    """Test that SimulationParser correctly parses a simple MAT file."""
    # Setup mock data structure - use dict instead of MagicMock for keys
    sim_result = {
        "Tdata": np.zeros((10, 10, 5)),
        "Time": np.linspace(0, 1, 5),
        "GroundTruth": {"DefectMask": np.zeros((10, 10)), "LabelIds": json.dumps({"label1": 1, "label2": 2})},
        "LookUpTable": np.linspace(0, 100, 100),
        "ExcitationSignal": np.ones(5),
    }

    # Create a proper return structure for loadmat
    mock_loadmat.return_value = {"SimResult": sim_result}

    # Create a ThermoContainer to check against
    expected = ThermoContainer()
    expected.add_attributes(path="/MetaData", Source="Simulation")
    expected.update_dataset(path="/Data/Tdata", data=sim_result["Tdata"])
    expected.update_dataset(path="/MetaData/DomainValues", data=sim_result["Time"])
    expected.update_dataset(path="/GroundTruth/DefectMask", data=sim_result["GroundTruth"]["DefectMask"])
    expected.add_attributes(path="/GroundTruth/DefectMask", LabelIds=json.loads(sim_result["GroundTruth"]["LabelIds"]))
    expected.update_dataset(path="/MetaData/LookUpTable", data=sim_result["LookUpTable"])
    expected.update_dataset(path="/MetaData/ExcitationSignal", data=sim_result["ExcitationSignal"])

    # Parse the mock data
    parsed = SimulationParser.parse(IOPathWrapper(io.BytesIO(b"dummy")))

    # Check containers match
    differences = list(container_diff(parsed, expected))
    assert not differences, f"Parsed data does not match expected data:\n{format_container_diff(differences)}"


@pytest.mark.parametrize("label_ids", [None, '{"panel":'], ids=["missing", "invalid-json"])
def test_simulation_parser_keeps_defect_mask_without_label_ids(tmp_path: "Path", label_ids: str | None):
    """Missing or invalid label names do not prevent import of the labeled pixels."""
    mask = np.array([[0, 2, 0], [1, 0, 2]], dtype=np.uint8)
    ground_truth: dict[str, np.ndarray | str] = {"DefectMask": mask}
    if label_ids is not None:
        ground_truth["LabelIds"] = label_ids
    source = tmp_path / "simulation.mat"
    savemat(source, {"SimResult": {"GroundTruth": ground_truth}})

    with IOPathWrapper(str(source)) as data:
        container = SimulationParser.parse(data)

    path = "/GroundTruth/DefectMask"
    np.testing.assert_array_equal(container.get_dataset(path).numpy(), mask)
    assert "LabelIds" not in container.get_all_attributes(path)


def test_simulation_parser_preserves_parameters_with_non_json_value(tmp_path: "Path"):
    """A parameter outside the JSON number format is kept as readable metadata."""
    parameters = np.array(["h", "Inf", "Heat transfer coefficient", np.inf, "W/(m^2*K)"], dtype=object)
    source = tmp_path / "simulation.mat"
    savemat(source, {"SimResult": {"ComsolParameters": parameters}})

    with IOPathWrapper(str(source)) as data:
        container = SimulationParser.parse(data)

    metadata = container.get_attribute("/MetaData", "SimulationParameter")
    assert isinstance(metadata, str)
    assert "inf" in metadata
    assert "Heat transfer coefficient" in metadata
    assert "W/(m^2*K)" in metadata
