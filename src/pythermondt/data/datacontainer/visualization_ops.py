from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .attribute_ops import AttributeOps
from .dataset_ops import DatasetOps
from .group_ops import GroupOps

if TYPE_CHECKING:
    from ...visualization import InteractiveAnalyzer

type FrameOption = Literal["ShowGroundTruth", "OverlayGroundTruth", ""]
type OverlayColorOption = Literal["red", "green", "blue"]


class VisualizationOps(GroupOps, DatasetOps, AttributeOps):
    def show_frame(
        self,
        frame_number: int,
        option: FrameOption = "",
        cmap: str = "plasma",
        overlay_color: OverlayColorOption = "red",
        overlay_alpha: float = 0.6,
    ) -> None:
        """Display a thermal frame, optionally with its ground truth.

        Args:
            frame_number: Zero-based frame index.
            option: Use "ShowGroundTruth" for a separate mask, "OverlayGroundTruth"
                for an overlay, or an empty string for the frame alone.
            cmap: Matplotlib color map for the thermal frame.
            overlay_color: Overlay color: "red", "green", or "blue".
            overlay_alpha: Overlay opacity in the range [0, 1].

        Raises:
            ValueError: If the frame index or overlay options are invalid.
        """
        # Load Matplotlib only when a visualization method is called.
        from ...visualization import show_frame  # pylint: disable=import-outside-toplevel

        show_frame(self, frame_number, option, cmap, overlay_color, overlay_alpha)

    def show_pixel_profile(self, pixel_pos_x: int, pixel_pos_y: int) -> None:
        """Plot a pixel's values along the domain axis.

        Args:
            pixel_pos_x: Zero-based column index.
            pixel_pos_y: Zero-based row index.

        Raises:
            ValueError: If the pixel is outside the frame.
        """
        from ...visualization import show_pixel_profile  # pylint: disable=import-outside-toplevel

        show_pixel_profile(self, pixel_pos_x, pixel_pos_y)

    def analyse_interactive(
        self, overlay_color: OverlayColorOption = "red", overlay_alpha: float = 0.6
    ) -> InteractiveAnalyzer:
        """Launch interactive analysis for thermal data.

        Args:
            overlay_color: Color for the ground truth overlay: "red", "green", or "blue".
            overlay_alpha: Overlay opacity in the range [0, 1].

        Returns:
            The active analyzer. Repeated calls reuse the existing open analyzer.
            Close it and call this method again to reload data from the container.

        Raises:
            ValueError: If the overlay options are invalid.
        """
        from ...visualization import analyse_interactive  # pylint: disable=import-outside-toplevel

        return analyse_interactive(self, overlay_color, overlay_alpha)
