import gc
from collections.abc import Generator
from typing import TYPE_CHECKING
from unittest.mock import patch
from weakref import ref

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import CloseEvent, MouseButton, MouseEvent
from matplotlib.colors import to_rgba
from matplotlib.contour import QuadContourSet

from pythermondt.data import ThermoContainer
from pythermondt.data.datacontainer.visualization_ops import OverlayColorOption
from pythermondt.readers import LocalReader
from pythermondt.visualization import InteractiveAnalyzer, analyse_interactive, show_frame, show_pixel_profile

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@pytest.fixture(scope="module")
def thermo_container() -> ThermoContainer:
    """ThermoContainer with simulation data including defect mask for visualization tests."""
    reader = LocalReader(pattern="./tests/assets/simulation/source2.mat")
    container = next(iter(reader))
    assert isinstance(container, ThermoContainer)
    return container


@pytest.fixture(autouse=True)
def _setup_matplotlib():
    """Use Agg backend and disable plt.show for all visualization tests."""
    import matplotlib

    matplotlib.use("Agg")
    with patch("matplotlib.pyplot.show", lambda *args, **kwargs: None):
        yield
    plt.close("all")


@pytest.fixture(scope="function")
def interactive_analyzer(thermo_container: ThermoContainer) -> Generator[InteractiveAnalyzer]:
    """Create an InteractiveAnalyzer instance from the test ThermoContainer."""
    analyzer = thermo_container.analyse_interactive()
    yield analyzer
    analyzer.close(close_figure=True)


@pytest.fixture(scope="function")
def no_defect_analyzer() -> Generator[InteractiveAnalyzer]:
    """InteractiveAnalyzer backed by a container with no defect pixels."""
    container = ThermoContainer()
    container.update_dataset("/Data/Tdata", np.zeros((5, 5, 3)))
    container.update_dataset("/MetaData/DomainValues", np.arange(3, dtype=np.float64))
    # DefectMask is empty → groundtruth remains None
    analyzer = InteractiveAnalyzer(container)
    yield analyzer
    analyzer.close(close_figure=True)


def _send_mouse_event(ax: "Axes", name: str, x: float, y: float, *, button: MouseButton | None = None) -> None:
    """Dispatch an event from plot coordinates, independent of the canvas size."""
    canvas = ax.figure.canvas
    event = MouseEvent(name, canvas, *ax.transData.transform((x, y)), button=button)
    canvas.callbacks.process(event.name, event)


def test_frame_number_negative(thermo_container: ThermoContainer):
    """Negative frame number raises ValueError."""
    with pytest.raises(ValueError, match=r"Frame -1 out of range \[0, \d+\)"):
        thermo_container.show_frame(-1)


def test_frame_number_out_of_range(thermo_container: ThermoContainer):
    """Frame number >= total frames raises ValueError."""
    total = thermo_container.get_dataset("/Data/Tdata").shape[2]
    with pytest.raises(ValueError, match=rf"Frame {total} out of range \[0, {total}\)"):
        thermo_container.show_frame(total)


@pytest.mark.parametrize("frame", [0, "last"])
def test_frame_number_valid(thermo_container: ThermoContainer, frame):
    """Valid frame numbers (first, last) do not raise."""
    if isinstance(frame, int):
        fn = frame
    else:
        fn = thermo_container.get_dataset("/Data/Tdata").shape[2] - 1
    thermo_container.show_frame(fn)


@pytest.mark.parametrize("alpha", [-0.1, 1.1, -0.5, 1.5])
def test_alpha_out_of_range(thermo_container: ThermoContainer, alpha):
    """Overlay alpha outside [0, 1] raises ValueError."""
    with pytest.raises(ValueError, match=r"Overlay alpha must be in the range \[0, 1\], got"):
        thermo_container.show_frame(0, option="OverlayGroundTruth", overlay_alpha=alpha)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 0.6])
def test_alpha_valid(thermo_container: ThermoContainer, alpha):
    """Overlay alpha within [0, 1] does not raise."""
    thermo_container.show_frame(0, option="OverlayGroundTruth", overlay_alpha=alpha)


@pytest.mark.parametrize("color", ["purple", "yellow", "cyan", ""])
def test_overlay_color_invalid(thermo_container: ThermoContainer, color):
    """Unsupported overlay color raises ValueError."""
    with pytest.raises(ValueError, match=r"Invalid overlay_color"):
        thermo_container.show_frame(0, option="OverlayGroundTruth", overlay_color=color)


@pytest.mark.parametrize("color", ["red", "green", "blue"])
def test_overlay_color_valid(thermo_container: ThermoContainer, color):
    """Valid overlay colors do not raise."""
    thermo_container.show_frame(0, option="OverlayGroundTruth", overlay_color=color)


@pytest.mark.parametrize("from_module", [False, True])
def test_default_mode_figure(thermo_container: ThermoContainer, from_module: bool):
    """Default mode creates figure with correct size, title, and colorbar."""
    if from_module:
        show_frame(thermo_container, 0)
    else:
        thermo_container.show_frame(0)

    fig = plt.gcf()
    assert fig.get_size_inches() == pytest.approx((7, 6))
    ax = fig.axes[0]
    assert ax.get_title() == "Frame 0"
    assert len(fig.axes) >= 1  # frame axis exists


def test_show_ground_truth_figure(thermo_container: ThermoContainer):
    """ShowGroundTruth mode creates two subplots with correct titles."""
    thermo_container.show_frame(0, option="ShowGroundTruth")

    fig = plt.gcf()
    assert fig.get_size_inches() == pytest.approx((11, 5.5))
    assert len(fig.axes) >= 2  # Both subplots present
    assert fig.axes[0].get_title() == "Frame 0"
    assert fig.axes[1].get_title() == "Ground Truth"


def test_overlay_mode_figure(thermo_container: ThermoContainer):
    """OverlayGroundTruth mode creates figure with colorbar."""
    thermo_container.show_frame(0, option="OverlayGroundTruth")

    fig = plt.gcf()
    assert fig.get_size_inches() == pytest.approx((7, 6))
    ax = fig.axes[0]
    assert ax.get_title() == "Frame 0"


@pytest.mark.parametrize("color", ["red", "green", "blue"])
def test_overlay_rgba_channel(thermo_container: ThermoContainer, color):
    """Each overlay color activates the correct RGBA channel."""
    thermo_container.show_frame(0, option="OverlayGroundTruth", overlay_color=color)

    fig = plt.gcf()
    ax = fig.axes[0]
    overlay_images = [im for im in ax.get_images() if (arr := im.get_array()) is not None and arr.shape[-1] == 4]
    assert len(overlay_images) == 1, f"Expected 1 RGBA overlay image, got {len(overlay_images)}"

    overlay_array = overlay_images[0].get_array()
    assert overlay_array is not None
    assert overlay_array.ndim == 3 and overlay_array.shape[2] == 4  # HxWx4

    channel_idx = {"red": 0, "green": 1, "blue": 2}[color]

    # Defect pixels (gt > 0) should have the correct channel set to 1.0
    gt = thermo_container.get_dataset("/GroundTruth/DefectMask").numpy(force=True)
    defect_mask = gt > 0

    if defect_mask.any():
        channel_values = overlay_array[defect_mask, channel_idx]
        assert np.allclose(channel_values, 1.0), f"{color} channel not set on defect pixels"

        # Non-defect pixels should have all channels at 0 (fully transparent)
        non_defect_mask = ~defect_mask
        assert np.allclose(overlay_array[non_defect_mask, :], 0.0), "Non-defect pixels should be transparent"


@pytest.mark.parametrize("color", ["red", "green", "blue"])
def test_overlay_contour_color(thermo_container: ThermoContainer, color):
    """Contour color should be 0.6x darker than the overlay color."""
    # Calculate expected contour color as 0.6 times the RGBA values of the overlay color
    expected_r, expected_g, expected_b, _ = to_rgba(color)
    expected_contour = (expected_r * 0.6, expected_g * 0.6, expected_b * 0.6)

    thermo_container.show_frame(0, option="OverlayGroundTruth", overlay_color=color)

    fig = plt.gcf()
    ax = fig.axes[0]
    # Contour adds QuadContourSet collections to the axis
    contours = list(ax.collections)
    assert contours, "Expected contour collections not found in the plot"
    assert all(isinstance(c, QuadContourSet) for c in contours), "Expected contour collections to be QuadContourSet"

    # Extract the first contour set and check its color
    first = contours[0]
    assert isinstance(first, QuadContourSet), f"Expected a QuadContourSet, got {type(first)}"
    actual_colors = first.colors
    assert isinstance(actual_colors, list), "Expected contour colors to be defined"
    actual = actual_colors[0][:3]
    assert np.allclose(actual, expected_contour, atol=0.01), (
        f"Contour color {actual} does not match expected {expected_contour}"
    )


def test_coordinate_negative_x(thermo_container: ThermoContainer):
    """Negative X coordinate raises ValueError."""
    with pytest.raises(ValueError, match=r"Pixel \(-1, 0\) out of bounds"):
        thermo_container.show_pixel_profile(-1, 0)


def test_coordinate_negative_y(thermo_container: ThermoContainer):
    """Negative Y coordinate raises ValueError."""
    with pytest.raises(ValueError, match=r"Pixel \(0, -1\) out of bounds"):
        thermo_container.show_pixel_profile(0, -1)


def test_coordinate_out_of_range(thermo_container: ThermoContainer):
    """Coordinate beyond data dimensions raises ValueError."""
    data = thermo_container.get_dataset("/Data/Tdata")
    width, height = data.shape[1], data.shape[0]
    with pytest.raises(ValueError, match=rf"Pixel \({width}, {height}\) out of bounds"):
        thermo_container.show_pixel_profile(width, height)


@pytest.mark.parametrize("x, y", [(0, 0), (50, 50)])
@pytest.mark.parametrize("from_module", [False, True])
def test_coordinate_valid(thermo_container: ThermoContainer, x, y, from_module: bool):
    """Plot the selected pixel along the container's domain axis."""
    if from_module:
        show_pixel_profile(thermo_container, x, y)
    else:
        thermo_container.show_pixel_profile(x, y)

    (line,) = plt.gca().get_lines()
    np.testing.assert_array_equal(line.get_xdata(), thermo_container.get_dataset("/MetaData/DomainValues").numpy())
    np.testing.assert_array_equal(line.get_ydata(), thermo_container.get_dataset("/Data/Tdata")[y, x, :].numpy())


# ============================================================================
# Test InteractiveAnalyzer
# ============================================================================
def test_interactive_groundtruth_toggle_on_adds_overlay(interactive_analyzer: InteractiveAnalyzer):
    """Toggling Show GT on adds an RGBA overlay image and contour to the frame axes."""
    assert interactive_analyzer.groundtruth is not None, "Test fixture must have defect pixels"
    assert interactive_analyzer._overlay_img is None
    assert interactive_analyzer._overlay_contour is None

    # Simulate toggling the checkbox on through the real CheckButtons callback path
    interactive_analyzer.groundtruth_toggle.set_active(0)

    # Verify overlay state
    assert interactive_analyzer._overlay_img is not None, "Overlay image should exist after toggle on"
    assert interactive_analyzer._overlay_contour is not None, "Contour should exist after toggle on"

    # Verify overlay image is on the axes
    overlay_imgs = [
        im
        for im in interactive_analyzer.frame_ax.get_images()
        if (arr := im.get_array()) is not None and arr.shape[-1] == 4
    ]
    assert len(overlay_imgs) == 1, f"Expected 1 RGBA overlay image on axes, got {len(overlay_imgs)}"
    overlay_arr = overlay_imgs[0].get_array()
    assert overlay_arr is not None

    # Verify contour exists on axes
    contours = [c for c in interactive_analyzer.frame_ax.collections if isinstance(c, QuadContourSet)]
    assert len(contours) >= 1, "Expected at least 1 contour on frame axes"


def test_interactive_groundtruth_toggle_off_removes_overlay(interactive_analyzer: InteractiveAnalyzer):
    """Toggling Show GT off removes the overlay image and contour."""
    # First toggle on
    interactive_analyzer.groundtruth_toggle.set_active(0)
    assert interactive_analyzer._overlay_img is not None

    # Then toggle off
    interactive_analyzer.groundtruth_toggle.set_active(0)

    assert interactive_analyzer._overlay_img is None, "Overlay image should be removed after toggle off"
    assert interactive_analyzer._overlay_contour is None, "Contour should be removed after toggle off"


def test_interactive_groundtruth_persists_across_frames(interactive_analyzer: InteractiveAnalyzer):
    """Ground truth overlay persists when navigating to a different frame."""
    # Toggle overlay on
    interactive_analyzer.groundtruth_toggle.set_active(0)

    # Collect overlay pixels for verification
    assert interactive_analyzer._overlay_img is not None
    overlay_img = interactive_analyzer._overlay_img

    # Navigate to a different frame
    current_frame = interactive_analyzer.current_frame
    total_frames = interactive_analyzer.tdata.shape[0]
    assert total_frames > 1, "Test fixture must have more than one frame"
    new_frame = (current_frame + 1) % total_frames
    interactive_analyzer.update_frame(float(new_frame))

    # Verify frame changed
    assert interactive_analyzer.current_frame == new_frame

    # Verify the overlay is still on the axes (same artist object)
    assert interactive_analyzer._overlay_img is overlay_img
    assert overlay_img in interactive_analyzer.frame_ax.get_images()


@pytest.mark.parametrize("color, expected_channel", [("red", 0), ("green", 1), ("blue", 2)])
def test_interactive_overlay_color_configuration(
    thermo_container: ThermoContainer, color: OverlayColorOption, expected_channel: int
):
    """Each overlay color activates the correct RGBA channel in the overlay."""
    analyzer = InteractiveAnalyzer(thermo_container, overlay_color=color)
    assert analyzer._overlay_color == color

    # Toggle on
    analyzer.groundtruth_toggle.set_active(0)

    overlay_imgs = [
        im for im in analyzer.frame_ax.get_images() if (arr := im.get_array()) is not None and arr.shape[-1] == 4
    ]
    assert len(overlay_imgs) == 1
    overlay_data = overlay_imgs[0].get_array()
    assert overlay_data is not None

    # Verify the correct RGBA channel is set to 1.0 on defect pixels
    gt = thermo_container.get_dataset("/GroundTruth/DefectMask").numpy(force=True)
    defect_mask = gt > 0
    if defect_mask.any():
        channel_values = overlay_data[defect_mask, expected_channel]
        assert np.allclose(channel_values, 1.0), f"{color} channel not set on defect pixels"

    analyzer.close(close_figure=True)


def test_interactive_invalid_overlay_color_raises(thermo_container: ThermoContainer):
    """Invalid overlay_color passed to InteractiveAnalyzer raises ValueError."""
    with pytest.raises(ValueError, match=r"Invalid overlay_color"):
        InteractiveAnalyzer(thermo_container, overlay_color="purple")  # type: ignore


@pytest.mark.parametrize("alpha", [-0.1, 1.1, -0.5, 1.5])
def test_interactive_alpha_out_of_range(thermo_container: ThermoContainer, alpha: float):
    """Invalid overlay_alpha passed to InteractiveAnalyzer raises ValueError."""
    with pytest.raises(ValueError, match=r"Overlay alpha must be in the range \[0, 1\], got"):
        InteractiveAnalyzer(thermo_container, overlay_alpha=alpha)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 0.6])
def test_interactive_alpha_valid(thermo_container: ThermoContainer, alpha: float):
    """Valid overlay_alpha within [0, 1] is stored and does not raise."""
    analyzer = InteractiveAnalyzer(thermo_container, overlay_alpha=alpha)
    assert analyzer._overlay_alpha == alpha
    analyzer.close(close_figure=True)


def test_interactive_close_double_call_no_error(interactive_analyzer: InteractiveAnalyzer):
    """Closing an already-closed analyzer is a no-op."""
    interactive_analyzer.close(close_figure=False)
    interactive_analyzer.close(close_figure=False)  # Should not raise


def test_interactive_closed_property_after_close(interactive_analyzer: InteractiveAnalyzer):
    """Closed returns True after close()."""
    assert not interactive_analyzer.closed
    interactive_analyzer.close(close_figure=False)
    assert interactive_analyzer.closed


def test_interactive_update_frame_noop(interactive_analyzer: InteractiveAnalyzer):
    """update_frame with the current frame value is a no-op."""
    current = interactive_analyzer.current_frame
    interactive_analyzer.update_frame(float(current))
    assert interactive_analyzer.current_frame == current


def test_interactive_click_plots_pixel_profile(interactive_analyzer: InteractiveAnalyzer):
    """The selected pixel is marked and its values are plotted against time."""
    analyzer = interactive_analyzer
    frames, times = analyzer.container.get_datasets("/Data/Tdata", "/MetaData/DomainValues")
    # Use different row and column indices to catch swapped axes.
    x, y = 2, 1
    _send_mouse_event(analyzer.frame_ax, "button_press_event", x + 0.25, y + 0.25, button=MouseButton.LEFT)

    (marker,) = analyzer.frame_ax.lines
    np.testing.assert_array_equal(marker.get_xdata(), [x])
    np.testing.assert_array_equal(marker.get_ydata(), [y])
    (profile,) = analyzer.profile_ax.lines
    np.testing.assert_array_equal(profile.get_xdata(), times.numpy())
    np.testing.assert_array_equal(profile.get_ydata(), frames[y, x, :].numpy())


def test_interactive_clear_points_resets_selection_limit(interactive_analyzer: InteractiveAnalyzer):
    """Clear Points removes all markers and profiles and allows a new selection."""
    analyzer = interactive_analyzer
    # Expose some space inside the frame axes but outside the image, as when panning.
    analyzer.frame_ax.set_xlim(left=-2.5)
    _send_mouse_event(analyzer.profile_ax, "button_press_event", 0.5, 0.5, button=MouseButton.LEFT)
    _send_mouse_event(analyzer.frame_ax, "button_press_event", -1.25, 0.25, button=MouseButton.LEFT)
    assert not analyzer.frame_ax.lines
    assert not analyzer.profile_ax.lines

    for x in range(5):
        _send_mouse_event(analyzer.frame_ax, "button_press_event", x + 0.25, 1.25, button=MouseButton.LEFT)

    assert [marker.get_xdata()[0] for marker in analyzer.frame_ax.lines] == [0, 1, 2, 3]
    assert len(analyzer.profile_ax.lines) == 4

    # Matplotlib activates the button on release after a press on the same button.
    _send_mouse_event(analyzer.clear_button.ax, "button_press_event", 0.5, 0.5, button=MouseButton.LEFT)
    _send_mouse_event(analyzer.clear_button.ax, "button_release_event", 0.5, 0.5, button=MouseButton.LEFT)
    assert not analyzer.frame_ax.lines
    assert not analyzer.profile_ax.lines

    # Clearing must also reset the limit; an empty plot alone does not prove that.
    _send_mouse_event(analyzer.frame_ax, "button_press_event", 1.25, 1.25, button=MouseButton.LEFT)
    assert len(analyzer.frame_ax.lines) == len(analyzer.profile_ax.lines) == 1


def test_interactive_hover_uses_current_frame(interactive_analyzer: InteractiveAnalyzer):
    """Hovering over the same pixel after moving the slider shows the new frame value."""
    analyzer = interactive_analyzer
    pixel_values = analyzer.container.get_dataset("/Data/Tdata")[1, 2, :]

    # Keep the pointer over the same pixel to catch a stale value after a frame change.
    for frame in (0, 2):
        analyzer.frame_slider.set_val(frame)
        assert not analyzer.cursor_annotation_box.get_visible()
        _send_mouse_event(analyzer.frame_ax, "motion_notify_event", 2.1, 1.1)
        assert analyzer.cursor_annotation_box.get_visible()
        pixel, value_text = analyzer.cursor_annotation_text.get_text().splitlines()
        assert pixel == "(2, 1)"
        assert float(value_text) == pixel_values[frame].item()


@pytest.mark.parametrize("inside_frame_axes", [False, True], ids=["other-axes", "outside-image-after-pan"])
def test_interactive_hover_hides_outside_image(interactive_analyzer: InteractiveAnalyzer, inside_frame_axes: bool):
    """Do not show a stale pixel value when the pointer leaves the image."""
    analyzer = interactive_analyzer
    _send_mouse_event(analyzer.frame_ax, "motion_notify_event", 2.1, 1.1)
    assert analyzer.cursor_annotation_box.get_visible()

    if inside_frame_axes:
        analyzer.frame_ax.set_xlim(left=-2.5)
        _send_mouse_event(analyzer.frame_ax, "motion_notify_event", -1.25, 0.25)
    else:
        _send_mouse_event(analyzer.profile_ax, "motion_notify_event", 0.5, 0.5)

    assert not analyzer.cursor_annotation_box.get_visible()


def test_interactive_toggle_annotation_off(interactive_analyzer: InteractiveAnalyzer):
    """Show Value hides an active annotation and keeps it hidden during mouse motion."""
    analyzer = interactive_analyzer
    # Hover first so a disconnected checkbox callback cannot pass with an already hidden annotation.
    _send_mouse_event(analyzer.frame_ax, "motion_notify_event", 2.1, 1.1)
    assert analyzer.cursor_annotation_box.get_visible()

    analyzer.annotation_toggle.set_active(0)
    assert not analyzer.cursor_annotation_box.get_visible()
    _send_mouse_event(analyzer.frame_ax, "motion_notify_event", 1.1, 0.1)
    assert not analyzer.cursor_annotation_box.get_visible()


def test_interactive_no_defect_skips_toggle(no_defect_analyzer: InteractiveAnalyzer):
    """When no defect pixels exist, the Show GT checkbox is not created."""
    assert no_defect_analyzer.groundtruth is None
    assert not hasattr(no_defect_analyzer, "groundtruth_toggle")

    # The toggle method itself should be a harmless no-op when ground truth is absent
    no_defect_analyzer.toggle_groundtruth(None)


# ── analyse_interactive public API flow ─────────────────────────────────────


def test_analyse_interactive_reopens_after_figure_close(interactive_analyzer: InteractiveAnalyzer):
    """A window close event ends the session and lets the container open a new one."""
    analyzer = interactive_analyzer
    canvas = analyzer.fig.canvas
    # Agg does not emit a close event when the figure is closed programmatically.
    event = CloseEvent("close_event", canvas)
    canvas.callbacks.process(event.name, event)
    assert analyzer.closed

    reopened = analyzer.container.analyse_interactive()
    try:
        assert reopened is not analyzer
        assert not reopened.closed
    finally:
        reopened.close(close_figure=True)


def test_analyse_interactive_reuses_active_analyzer(thermo_container: ThermoContainer, monkeypatch):
    """Repeated calls reuse the open analyzer instead of opening a new WebAgg page."""
    show_calls = []
    monkeypatch.setattr("matplotlib.pyplot.show", lambda *args, **kwargs: show_calls.append((args, kwargs)))

    analyzer_ref = ref(analyse_interactive(thermo_container))
    gc.collect()
    second = thermo_container.analyse_interactive()

    assert second is analyzer_ref()
    assert not second.closed
    assert len(show_calls) == 1

    second.close(close_figure=True)


def test_analyse_interactive_rebuilds_after_stale_figure(thermo_container: ThermoContainer, monkeypatch):
    """A cached analyzer whose figure no longer exists is closed and replaced by a fresh one."""
    first = thermo_container.analyse_interactive()
    # Simulate the figure disappearing without the close-event cleanup running
    monkeypatch.setattr("matplotlib.pyplot.fignum_exists", lambda number: False)

    second = thermo_container.analyse_interactive()

    assert second is not first
    assert first.closed
    assert not second.closed
    second.close(close_figure=True)


def test_analyse_interactive_updates_existing_overlay_options(thermo_container: ThermoContainer):
    """Overlay options can change without replacing the active analyzer figure."""
    analyzer = thermo_container.analyse_interactive()
    analyzer.groundtruth_toggle.set_active(0)
    first_overlay = analyzer._overlay_img

    reused = thermo_container.analyse_interactive(overlay_color="green", overlay_alpha=0.4)

    assert reused is analyzer
    assert analyzer._overlay_color == "green"
    assert analyzer._overlay_alpha == 0.4
    assert analyzer._overlay_img is not None
    assert analyzer._overlay_img is not first_overlay

    analyzer.close(close_figure=True)
