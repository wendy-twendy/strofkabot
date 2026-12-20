"""
Tests for visualization functions.
Focuses on verifying that functions return valid BytesIO objects with PNG data.
"""

import io

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")  # Use non-interactive backend for testing

from strofkabot.utils import (
    calculate_monthly_inflation,
    calculate_yearly_inflation,
    create_gdp_plot,
    create_hdi_plot,
    create_monthly_inflation_plot,
    create_yearly_inflation_plot,
)


class TestInflationPlots:
    """Tests for inflation visualization functions."""

    def test_create_monthly_inflation_plot_returns_bytesio(self, sample_monthly_data):
        """Test that monthly inflation plot returns BytesIO."""
        inflation_data = calculate_monthly_inflation(sample_monthly_data)

        if not inflation_data:
            pytest.skip("Not enough data for inflation calculation")

        result = create_monthly_inflation_plot(inflation_data)

        assert isinstance(result, io.BytesIO)
        # Verify it's a PNG by checking magic bytes
        result.seek(0)
        header = result.read(8)
        assert header[:4] == b"\x89PNG"

    def test_create_yearly_inflation_plot_returns_bytesio(self, sample_yearly_data):
        """Test that yearly inflation plot returns BytesIO."""
        inflation_data = calculate_yearly_inflation(sample_yearly_data)

        if not inflation_data:
            pytest.skip("Not enough data for inflation calculation")

        result = create_yearly_inflation_plot(inflation_data)

        assert isinstance(result, io.BytesIO)
        result.seek(0)
        assert result.read(4) == b"\x89PNG"

    def test_monthly_plot_position_is_zero(self, sample_monthly_data):
        """Test that the BytesIO position is at start (ready to read)."""
        inflation_data = calculate_monthly_inflation(sample_monthly_data)

        if not inflation_data:
            pytest.skip("Not enough data")

        result = create_monthly_inflation_plot(inflation_data)

        assert result.tell() == 0  # Position should be at start


class TestGDPPlot:
    """Tests for GDP plot visualization."""

    def test_create_gdp_plot_returns_bytesio(self, sample_gdp_data):
        """Test that GDP plot returns BytesIO with PNG data."""
        result = create_gdp_plot(sample_gdp_data)

        assert isinstance(result, io.BytesIO)
        result.seek(0)
        assert result.read(4) == b"\x89PNG"

    def test_gdp_plot_handles_single_datapoint(self):
        """Test GDP plot with single data point."""
        data = [{"year": 2024, "month": 1, "total_messages": 1000}]

        result = create_gdp_plot(data)

        assert isinstance(result, io.BytesIO)

    def test_gdp_plot_ready_for_reading(self, sample_gdp_data):
        """Test that GDP plot BytesIO is seeked to start."""
        result = create_gdp_plot(sample_gdp_data)

        assert result.tell() == 0

    def test_gdp_plot_handles_large_dataset(self):
        """Test GDP plot with 84+ months of data (7 years)."""
        # Generate 84 months of data
        data = []
        for year in range(2018, 2025):
            for month in range(1, 13):
                if year == 2024 and month > 12:
                    break
                data.append(
                    {
                        "year": year,
                        "month": month,
                        "total_messages": 1000 + (year - 2018) * 100 + month * 10,
                    }
                )

        result = create_gdp_plot(data)

        assert isinstance(result, io.BytesIO)
        result.seek(0)
        assert result.read(4) == b"\x89PNG"


class TestHDIPlot:
    """Tests for HDI plot visualization."""

    def test_create_hdi_plot_returns_bytesio(self, sample_hdi_data):
        """Test that HDI plot returns BytesIO with PNG data."""
        result = create_hdi_plot(sample_hdi_data)

        assert isinstance(result, io.BytesIO)
        result.seek(0)
        assert result.read(4) == b"\x89PNG"

    def test_hdi_plot_ready_for_reading(self, sample_hdi_data):
        """Test that HDI plot BytesIO is seeked to start."""
        result = create_hdi_plot(sample_hdi_data)

        assert result.tell() == 0

    def test_hdi_plot_single_datapoint(self):
        """Test HDI plot with single data point."""
        data = [
            {"year": 2024, "month": 1, "quality_count": 100, "total_count": 1000, "hdi_ratio": 0.1}
        ]

        result = create_hdi_plot(data)

        assert isinstance(result, io.BytesIO)


class TestActivityHeatmap:
    """Tests for activity heatmap visualization."""

    def test_create_activity_heatmap_returns_bytesio(self):
        """Test that heatmap returns BytesIO with PNG data."""
        from strofkabot.utils import create_activity_heatmap

        data = np.random.randint(0, 100, size=(7, 24))

        result = create_activity_heatmap(data, "TestUser")

        assert isinstance(result, io.BytesIO)
        result.seek(0)
        assert result.read(4) == b"\x89PNG"

    def test_create_activity_heatmap_zero_data(self):
        """Test heatmap handles all-zero data without error."""
        from strofkabot.utils import create_activity_heatmap

        data = np.zeros((7, 24), dtype=int)

        result = create_activity_heatmap(data, "InactiveUser")

        assert isinstance(result, io.BytesIO)

    def test_create_activity_heatmap_with_timezone_label(self):
        """Test custom timezone label is accepted."""
        from strofkabot.utils import create_activity_heatmap

        data = np.random.randint(0, 50, size=(7, 24))

        result = create_activity_heatmap(data, "User", timezone_label="CET")

        assert isinstance(result, io.BytesIO)

    def test_create_activity_heatmap_ready_for_reading(self):
        """Test that buffer position is at start."""
        from strofkabot.utils import create_activity_heatmap

        data = np.ones((7, 24), dtype=int) * 10

        result = create_activity_heatmap(data, "User")

        assert result.tell() == 0


async def test_render_serializes_off_loop():
    import asyncio
    import threading
    import time

    from strofkabot.utils.visualization import render

    running = threading.Lock()

    def draw():
        assert threading.current_thread() is not threading.main_thread()
        assert running.acquire(blocking=False)
        time.sleep(0.02)
        running.release()

    await asyncio.gather(render(draw), render(draw))


def test_plot_failure_closes_only_its_figure(monkeypatch):
    import matplotlib.pyplot as plt

    from strofkabot.utils.visualization import create_gdp_plot

    existing = plt.figure()

    def fail(*args, **kwargs):
        assert kwargs["dpi"] == 150
        raise RuntimeError("save failed")

    monkeypatch.setattr(plt, "savefig", fail)
    try:
        with pytest.raises(RuntimeError, match="save failed"):
            create_gdp_plot([{"year": 2024, "month": 1, "total_messages": 2}])
        assert plt.get_fignums() == [existing.number]
    finally:
        plt.close(existing)
