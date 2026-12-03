from unittest.mock import patch, sentinel

from pythermondt import visualization
from pythermondt.data import DataContainer


def test_show_frame_forwards_options():
    container = DataContainer()
    with patch.object(visualization, "show_frame") as show_frame:
        container.show_frame(7, option="OverlayGroundTruth", cmap="viridis", overlay_color="blue", overlay_alpha=0.25)

    show_frame.assert_called_once_with(container, 7, "OverlayGroundTruth", "viridis", "blue", 0.25)


def test_show_pixel_profile_forwards_coordinates():
    container = DataContainer()
    with patch.object(visualization, "show_pixel_profile") as show_pixel_profile:
        container.show_pixel_profile(pixel_pos_x=3, pixel_pos_y=5)

    show_pixel_profile.assert_called_once_with(container, 3, 5)


def test_analyse_interactive_forwards_options_and_returns_analyzer():
    container = DataContainer()
    with patch.object(visualization, "analyse_interactive", return_value=sentinel.analyzer) as analyse_interactive:
        analyzer = container.analyse_interactive(overlay_color="green", overlay_alpha=0.4)

    analyse_interactive.assert_called_once_with(container, "green", 0.4)
    assert analyzer is sentinel.analyzer
