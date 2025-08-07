"""Tests for strike.plots.util module"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib import figure
from matplotlib.colors import hex2color

from strike.plots.util import (
    colour_from_instruments,
    golden_ratio,
    init_plot,
    latexfilename,
    latexnumber,
    sigma_region,
)


class TestPlotsUtil:
    """Test cases for plots util module"""

    def test_golden_ratio(self):
        """Test that golden ratio is correctly calculated"""
        expected = (1.0 + np.sqrt(5.0)) / 2.0
        assert golden_ratio == pytest.approx(expected)

    def test_colour_from_instruments_single(self):
        """Test colour_from_instruments with single instrument"""
        # Test single instrument with default colors
        colour = colour_from_instruments(["H1"])
        expected = np.array(hex2color("#ee0000"))
        np.testing.assert_array_almost_equal(colour, expected)

        # Test another single instrument
        colour = colour_from_instruments(["L1"])
        expected = np.array(hex2color("#4ba6ff"))
        np.testing.assert_array_almost_equal(colour, expected)

    def test_colour_from_instruments_multiple(self):
        """Test colour_from_instruments with multiple instruments"""
        # Test two instruments
        colour = colour_from_instruments(["H1", "L1"])
        # Should be normalized and desaturated
        assert colour.max() == 1.0
        assert len(colour) == 3  # RGB

    def test_colour_from_instruments_custom_colours(self):
        """Test colour_from_instruments with custom colour dictionary"""
        custom_colours = {
            "H1": np.array([1.0, 0.0, 0.0]),
            "L1": np.array([0.0, 1.0, 0.0]),
        }
        colour = colour_from_instruments(["H1"], colours=custom_colours)
        np.testing.assert_array_almost_equal(colour, [1.0, 0.0, 0.0])

    def test_colour_from_instruments_all_detectors(self):
        """Test colour_from_instruments with all known detectors"""
        # Test that all default detectors work
        for det in ["G1", "H1", "L1", "V1", "K1", "E1", "E2", "E3"]:
            colour = colour_from_instruments([det])
            assert len(colour) == 3
            assert all(0 <= c <= 1 for c in colour)

    def test_init_plot_minimal(self):
        """Test init_plot with minimal arguments"""
        fig, axes = init_plot()
        assert isinstance(fig, figure.Figure)
        assert axes is not None
        # Check default size (width=165mm)
        width_inches = 165.0 / 25.4
        assert fig.get_figwidth() == pytest.approx(width_inches)
        assert fig.get_figheight() == pytest.approx(width_inches / golden_ratio)

    def test_init_plot_with_labels(self):
        """Test init_plot with all labels"""
        fig, axes = init_plot(x_label="X Label", y_label="Y Label", title="Test Title")
        assert axes.get_xlabel() == "X Label"
        assert axes.get_ylabel() == "Y Label"
        assert axes.get_title() == "Test Title"

    def test_init_plot_custom_dimensions(self):
        """Test init_plot with custom width and aspect ratio"""
        width = 200.0  # mm
        aspect = 1.5
        fig, axes = init_plot(width=width, aspect=aspect)
        width_inches = width / 25.4
        assert fig.get_figwidth() == pytest.approx(width_inches)
        assert fig.get_figheight() == pytest.approx(width_inches / aspect)

    def test_init_plot_grid(self):
        """Test that init_plot enables grid"""
        fig, axes = init_plot()
        # Grid should be enabled
        assert axes.xaxis.get_gridlines()[0].get_visible()

    def test_sigma_region(self):
        """Test sigma_region calculation"""
        mean = np.array([100.0, 200.0, 300.0])
        nsigma = 2

        result = sigma_region(mean, nsigma)

        # Check shape - should be concatenated arrays
        assert len(result) == 2 * len(mean)

        # Check values
        expected_lower = mean - nsigma * np.sqrt(mean)
        expected_upper = mean + nsigma * np.sqrt(mean)

        np.testing.assert_array_almost_equal(result[:3], expected_lower)
        np.testing.assert_array_almost_equal(result[3:], expected_upper[::-1])

    def test_sigma_region_zero_mean(self):
        """Test sigma_region with zero mean"""
        mean = np.array([0.0, 0.0])
        nsigma = 1
        result = sigma_region(mean, nsigma)
        # All should be zero
        np.testing.assert_array_equal(result, np.zeros(4))

    def test_latexnumber_simple(self):
        """Test latexnumber with simple numbers"""
        # Number without scientific notation
        assert latexnumber("123.456") == "123.456"
        assert latexnumber("0.001") == "0.001"

    def test_latexnumber_scientific_positive(self):
        """Test latexnumber with positive exponent"""
        assert latexnumber("3.14159265359e18") == r"3.14159265359 \times 10^{18}"
        assert latexnumber("1.23E5") == r"1.23 \times 10^{5}"

    def test_latexnumber_scientific_negative(self):
        """Test latexnumber with negative exponent"""
        assert latexnumber("1.5e-10") == r"1.5 \times 10^{-10}"
        assert latexnumber("2.7E-3") == r"2.7 \times 10^{-3}"

    def test_latexnumber_signed(self):
        """Test latexnumber with signed mantissa"""
        assert latexnumber("-1.5e10") == r"-1.5 \times 10^{10}"
        assert latexnumber("+2.3E-5") == r"+2.3 \times 10^{-5}"

    def test_latexnumber_edge_cases(self):
        """Test latexnumber edge cases"""
        # Test the example from docstring
        import math

        result = latexnumber("%.12g" % (math.pi * 1e18))
        assert result == r"3.14159265359 \times 10^{18}"

    def test_latexfilename_empty(self):
        """Test latexfilename with empty string"""
        assert latexfilename("") == ""

    def test_latexfilename_backslash(self):
        """Test latexfilename escapes backslashes"""
        assert latexfilename(r"path\to\file") == r"path\\to\\file"

    def test_latexfilename_underscore(self):
        """Test latexfilename escapes underscores"""
        assert latexfilename("file_name_test") == r"file\_name\_test"

    def test_latexfilename_space(self):
        """Test latexfilename replaces spaces with non-breaking spaces"""
        assert latexfilename("file name test") == "file~name~test"

    def test_latexfilename_combined(self):
        """Test latexfilename with all special characters"""
        assert (
            latexfilename(r"path\to\my_file name.txt") == r"path\\to\\my\_file~name.txt"
        )
