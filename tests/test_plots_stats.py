"""Tests for strike.plots.stats module"""

from __future__ import annotations

import re
from unittest import mock

import numpy as np
import pytest

from strike.plots.stats import (
    plot_horizon_distance_vs_time,
    plot_rates,
    plot_rate_vs_ifar,
    plot_rate_vs_lnlr,
    plot_rate_vs_background_lnL,
    plot_snr_chi_pdf,
    plot_dtdphi,
    plot_likelihood_ratio_ccdf,
)


class TestBasicPlotFunctions:
    """Test cases for basic plotting functions that don't require complex setup"""

    def setup_plot_mocks(self):
        """Helper method to set up standard plot mocks"""
        mock_fig = mock.Mock()
        mock_ax = mock.Mock()

        # Mock all the plot methods to return tuples
        mock_line = mock.Mock()
        mock_ax.plot.return_value = (mock_line,)
        mock_ax.step.return_value = (mock_line,)
        mock_ax.fill.return_value = (mock_line,)
        mock_ax.loglog.return_value = None
        mock_ax.semilogy.return_value = None
        mock_ax.set_xlim.return_value = None
        mock_ax.set_ylim.return_value = None
        mock_ax.legend.return_value = None
        mock_ax.set_xlabel.return_value = None
        mock_ax.set_ylabel.return_value = None
        mock_ax.set_title.return_value = None

        return mock_fig, mock_ax

    def create_mock_fapfar(self):
        """Helper method to create mock fapfar object"""
        mock_fapfar = mock.Mock()
        mock_fapfar.livetime = 1000.0
        mock_fapfar.count_above_threshold = 10.0
        mock_fapfar.minrank = 0.0
        mock_fapfar.far_from_rank = mock.Mock(return_value=0.001)
        mock_fapfar.rank_from_fap = mock.Mock(side_effect=lambda fap: -np.log(fap))
        return mock_fapfar

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_ifar_basic(self, mock_init_plot):
        """Test plot_rate_vs_ifar function with basic data"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        ifar = np.array([1.0, 2.0, 3.0])
        mock_fapfar = self.create_mock_fapfar()

        result = plot_rate_vs_ifar(ifar, mock_fapfar)

        assert result is mock_fig
        mock_ax.loglog.assert_called()

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_ifar_open_box(self, mock_init_plot):
        """Test plot_rate_vs_ifar function with open box option"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        ifar = np.array([1.0, 2.0, 3.0])
        mock_fapfar = self.create_mock_fapfar()

        result = plot_rate_vs_ifar(ifar, mock_fapfar, is_open_box=True)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_ifar_stair_steps(self, mock_init_plot):
        """Test plot_rate_vs_ifar function with stair steps option"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        ifar = np.array([1.0, 2.0, 3.0])
        mock_fapfar = self.create_mock_fapfar()

        result = plot_rate_vs_ifar(ifar, mock_fapfar, stair_steps=True)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_lnlr(self, mock_init_plot):
        """Test plot_rate_vs_lnlr function"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        lnlr = np.array([1.0, 2.0, 3.0])
        mock_fapfar = self.create_mock_fapfar()

        result = plot_rate_vs_lnlr(lnlr, mock_fapfar, is_open_box=False)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_background_lnL(self, mock_init_plot):
        """Test plot_rate_vs_background_lnL function"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Create mock stats data
        zerolag_stats = np.array([1.0, 2.0, 3.0])
        background_stats = np.array([0.5, 1.5, 2.5])
        mock_fapfar = self.create_mock_fapfar()

        result = plot_rate_vs_background_lnL(
            zerolag_stats, background_stats, mock_fapfar
        )

        assert result is mock_fig


class TestComplexPlotFunctions(TestBasicPlotFunctions):
    """Test cases for plotting functions that require more complex setup"""

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_horizon_distance_vs_time_basic(self, mock_init_plot):
        """Test plot_horizon_distance_vs_time function"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock rankingstat object with horizon history
        mock_rankingstat = mock.Mock()
        mock_horizon_history = mock.Mock()
        mock_rankingstat.terms = {"P_of_tref_Dh": mock.Mock()}
        mock_rankingstat.terms["P_of_tref_Dh"].horizon_history = mock_horizon_history

        # Mock horizon history methods
        mock_tree = mock.Mock()
        mock_tree.keys.return_value = [1000.0, 1001.0, 1002.0]
        mock_tree.__getitem__ = mock.Mock(side_effect=lambda x: 120.0)

        # Mock horizon_history as a dict-like object with items() method
        mock_horizon_history.items.return_value = [("H1", mock_tree), ("L1", mock_tree)]
        mock_horizon_history.__getitem__ = mock.Mock(return_value=mock_tree)

        tlohi = (1000.0, 1002.0)

        result = plot_horizon_distance_vs_time(mock_rankingstat, tlohi)

        assert result is mock_fig

    def test_plot_rates_basic(self):
        """Test plot_rates function"""

        # Mock rankingstat object with trigger rates
        mock_rankingstat = mock.Mock()
        mock_triggerrates = mock.Mock()
        mock_rankingstat.terms = {"P_of_tref_Dh": mock.Mock()}
        mock_rankingstat.terms["P_of_tref_Dh"].triggerrates = mock_triggerrates

        # Mock trigger rates methods
        mock_triggerrates.counts = {"H1": 100, "L1": 150}
        mock_triggerrates.densities = {"H1": 10.0, "L1": 15.0}

        # Mock segmentlistdict
        mock_seglists = mock.Mock()
        mock_seglists.intersection = mock.Mock(return_value=1000.0)
        mock_seglists.union = mock.Mock(return_value=100.0)
        mock_seglists.__iter__ = mock.Mock(return_value=iter([]))
        mock_triggerrates.segmentlistdict = mock.Mock(return_value=mock_seglists)

        # Mock coinc_rates attribute on the P_of_tref_Dh term
        mock_coinc_rates = mock.Mock()
        mock_coinc_rates.all_instrument_combos = [
            frozenset(["H1"]),
            frozenset(["L1"]),
            frozenset(["H1", "L1"]),
        ]
        mock_rankingstat.terms["P_of_tref_Dh"].coinc_rates = mock_coinc_rates

        # Mock candidate_count_model method
        mock_rankingstat.candidate_count_model = mock.Mock()
        mock_rankingstat.candidate_count_model.return_value = {
            frozenset(["H1"]): 50,
            frozenset(["L1"]): 60,
            frozenset(["H1", "L1"]): 20,
        }

        result = plot_rates(mock_rankingstat)

        # plot_rates creates its own figure, so just check it returns a figure
        assert result is not None
        from matplotlib import figure

        assert isinstance(result, figure.Figure)


class TestPlotUtilityFunctions(TestBasicPlotFunctions):
    """Test cases for utility functions and edge cases"""

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_ifar_single_point(self, mock_init_plot):
        """Test plot_rate_vs_ifar with single data point"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Single data point
        ifar = np.array([10.0])
        mock_fapfar = self.create_mock_fapfar()
        mock_fapfar.count_above_threshold = 0.1  # Avoid division by zero

        result = plot_rate_vs_ifar(ifar, mock_fapfar)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    def test_plot_rate_vs_lnlr_open_box(self, mock_init_plot):
        """Test plot_rate_vs_lnlr with open box option"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        lnlr = np.array([1.0, 2.0, 3.0])
        mock_fapfar = self.create_mock_fapfar()

        result = plot_rate_vs_lnlr(lnlr, mock_fapfar, is_open_box=True)

        assert result is mock_fig


class TestPlotSnrChiPdf(TestBasicPlotFunctions):
    """Test cases for plot_snr_chi_pdf function"""

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_background(
        self, mock_warnings, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf with background_pdf"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with proper bins structure
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.ones((4, 4))

        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_chi": mock_binned_array}

        result = plot_snr_chi_pdf(mock_pfactor, "H1", "background_pdf", 10.0)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_injection(
        self, mock_warnings, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf with injection_pdf"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with proper bins structure
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.ones((4, 4))

        mock_pfactor.snr_chisq_lnpdf_signal = {"H1_snr_chi": mock_binned_array}

        result = plot_snr_chi_pdf(mock_pfactor, "H1", "injection_pdf", 10.0)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_zero_lag(
        self, mock_warnings, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf with zero_lag_pdf"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with proper bins structure
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.ones((4, 4))

        mock_pfactor.snr_chisq_lnpdf_zerolag = {"H1_snr_combochi": mock_binned_array}

        result = plot_snr_chi_pdf(
            mock_pfactor, "H1", "zero_lag_pdf", 10.0, combochisq=True
        )

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_lr(self, mock_warnings, mock_colors, mock_init_plot):
        """Test plot_snr_chi_pdf with LR"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_contour = mock.Mock()
        mock_ax.contour.return_value = mock_contour
        mock_ax.clabel.return_value = None
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned arrays for signal and noise
        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)

        # Create signal and noise arrays
        mock_signal_array = mock.Mock()
        mock_signal_array.bins = mock_bins
        mock_signal_array.at_centres.return_value = (
            np.ones((4, 4)) * 2.0
        )  # Different values

        mock_noise_array = mock.Mock()
        mock_noise_array.bins = mock_bins
        mock_noise_array.at_centres.return_value = np.ones((4, 4))

        # For LR calculation, we need num.count.copy() to return something with
        # array attribute
        mock_result_array = mock.Mock()
        mock_result_array.array = np.zeros((4, 4))  # This will be modified
        mock_result_array.bins = mock_bins
        mock_result_array.at_centres.return_value = np.ones((4, 4))

        mock_signal_count = mock.Mock()
        mock_signal_count.copy.return_value = mock_result_array
        mock_signal_count.array = np.ones((4, 4))
        mock_signal_array.count = mock_signal_count

        mock_pfactor.snr_chisq_lnpdf_signal = {"H1_snr_combochi": mock_signal_array}
        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_combochi": mock_noise_array}

        result = plot_snr_chi_pdf(mock_pfactor, "H1", "LR", 10.0, combochisq=True)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_with_event(
        self, mock_warnings, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf with event SNR and chi-squared"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.plot.return_value = None
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with proper bins structure
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.ones((4, 4))

        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_chi": mock_binned_array}

        result = plot_snr_chi_pdf(
            mock_pfactor, "H1", "background_pdf", 10.0, event_snr=5.0, event_chisq=2.0
        )

        assert result is mock_fig
        # Should have called plot for the event marker
        assert mock_ax.plot.call_count >= 1

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_with_sngls(
        self, mock_warnings, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf with singles scatter plot"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.plot.return_value = None
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with proper bins structure
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.ones((4, 4))

        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_chi": mock_binned_array}

        # Singles data
        sngls = [
            {"H1": (5.0, 2.0), "L1": (4.0, 1.5)},
            {"H1": (6.0, 2.5)},
        ]

        result = plot_snr_chi_pdf(
            mock_pfactor, "H1", "background_pdf", 10.0, sngls=sngls
        )

        assert result is mock_fig
        # Should have called plot for the singles scatter
        assert mock_ax.plot.call_count >= 1

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_with_nan_warning(
        self, mock_warnings, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf with NaN values warning"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with some NaN values
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        z_with_nan = np.ones((4, 4))
        z_with_nan[0, 0] = np.nan
        mock_binned_array.at_centres.return_value = z_with_nan

        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_chi": mock_binned_array}

        result = plot_snr_chi_pdf(mock_pfactor, "H1", "background_pdf", 10.0)

        assert result is mock_fig
        # Should have warned about NaNs
        mock_warnings.warn.assert_called()

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    @mock.patch("strike.plots.stats.warnings")
    def test_plot_snr_chi_pdf_all_nan(self, mock_warnings, mock_colors, mock_init_plot):
        """Test plot_snr_chi_pdf with all NaN values returns None"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with all NaN values
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.full((4, 4), np.nan)

        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_chi": mock_binned_array}

        result = plot_snr_chi_pdf(mock_pfactor, "H1", "background_pdf", 10.0)

        assert result is None
        # Should have warned about all NaN
        mock_warnings.warn.assert_called()

    def test_plot_snr_chi_pdf_invalid_which_parameter(self):
        """Test plot_snr_chi_pdf raises ValueError for invalid which parameter"""

        # Test lines 96-97: else: raise ValueError(f"invalid which ({which})")

        # Create a minimal mock PFactor to pass initial checks
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Test with various invalid which parameters
        invalid_which_values = [
            "invalid_type",
            "wrong_pdf",
            "not_a_valid_option",
            "Background_PDF",  # Wrong case
            "INJECTION_PDF",  # Wrong case
            "lr",  # Wrong case (should be "LR")
            "",  # Empty string
            None,  # None value
            123,  # Non-string type
        ]

        for invalid_which in invalid_which_values:
            with pytest.raises(
                KeyError, match=f"invalid which \\({re.escape(str(invalid_which))}\\).*"
            ):
                plot_snr_chi_pdf(mock_pfactor, "H1", invalid_which, 10.0)

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.matplotlib.colors")
    def test_plot_snr_chi_pdf_no_sngls_for_instrument(
        self, mock_colors, mock_init_plot
    ):
        """Test plot_snr_chi_pdf when no singles exist for the instrument"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock the colorbar
        mock_fig.colorbar = mock.Mock()

        # Mock colors.Normalize
        mock_norm = mock.Mock()
        mock_colors.Normalize.return_value = mock_norm

        # Mock the axes methods
        mock_ax.pcolormesh.return_value = mock.Mock()
        mock_ax.contour.return_value = mock.Mock()
        mock_ax.loglog.return_value = None
        mock_ax.grid.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.snr_min = 1.0

        # Create mock binned array with proper bins structure
        mock_binned_array = mock.Mock()

        # Create mock bins that support both indexing and centres() method
        mock_bin0 = mock.Mock()
        mock_bin0.centres.return_value = np.array([1.0, 2.0, 3.0, 4.0])
        mock_bin1 = mock.Mock()
        mock_bin1.centres.return_value = np.array([0.01, 0.1, 0.5, 1.0])

        # Mock bins that can be indexed with [0] and [1] and sliced
        mock_bins = mock.Mock()

        # When accessed with tuple slicing like bins[xlo:xhi, ylo:yhi], return slices
        # When accessed with single index like bins[0], return the mock bin
        def bins_getitem(idx):
            if isinstance(idx, tuple):
                # Return slices that can be used for array indexing
                return (slice(0, 3), slice(0, 3))
            else:
                return [mock_bin0, mock_bin1][idx]

        mock_bins.__getitem__ = mock.Mock(side_effect=bins_getitem)
        mock_binned_array.bins = mock_bins
        mock_binned_array.at_centres.return_value = np.ones((4, 4))

        mock_pfactor.snr_chisq_lnpdf_noise = {"H1_snr_chi": mock_binned_array}

        # Singles data without H1
        sngls = [
            {"L1": (4.0, 1.5), "V1": (3.0, 1.0)},
            {"L1": (5.0, 2.0)},
        ]

        result = plot_snr_chi_pdf(
            mock_pfactor, "H1", "background_pdf", 10.0, sngls=sngls
        )

        assert result is mock_fig


class TestPlotDtDphi:
    """Test cases for plot_dtdphi function"""

    @mock.patch("strike.plots.stats.pyplot")
    @mock.patch("strike.plots.stats.light_travel_time")
    def test_plot_dtdphi_basic(self, mock_light_travel_time, mock_pyplot):
        """Test plot_dtdphi basic functionality"""
        # Mock light travel time
        mock_light_travel_time.return_value = 0.01  # 10ms

        # Mock figure and axes
        mock_fig = mock.Mock()
        mock_ax1 = mock.Mock()
        mock_ax2 = mock.Mock()
        mock_ax3 = mock.Mock()

        mock_pyplot.figure.return_value = mock_fig
        mock_fig.add_subplot.side_effect = [mock_ax1, mock_ax2, mock_ax3]
        mock_fig.tight_layout.return_value = None

        # Mock axes methods
        mock_ax1.plot.return_value = None
        mock_ax1.set_ylabel.return_value = None
        mock_ax1.legend.return_value = None

        mock_ax2.pcolor.return_value = None
        mock_ax2.set_xlabel.return_value = None
        mock_ax2.set_ylabel.return_value = None

        mock_ax3.plot.return_value = None
        mock_ax3.set_xlabel.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.time_phase_snr.return_value = 1.0

        # Test data
        snrs = {"H1": 10.0, "L1": 8.0}
        horizons = {"H1": 100.0, "L1": 90.0}

        result = plot_dtdphi(mock_pfactor, "H1", "L1", snrs, horizons)

        assert result is mock_fig
        mock_pyplot.figure.assert_called_once()
        assert mock_fig.add_subplot.call_count == 3

    @mock.patch("strike.plots.stats.pyplot")
    @mock.patch("strike.plots.stats.light_travel_time")
    def test_plot_dtdphi_with_event(self, mock_light_travel_time, mock_pyplot):
        """Test plot_dtdphi with event markers"""
        # Mock light travel time
        mock_light_travel_time.return_value = 0.01  # 10ms

        # Mock figure and axes
        mock_fig = mock.Mock()
        mock_ax1 = mock.Mock()
        mock_ax2 = mock.Mock()
        mock_ax3 = mock.Mock()

        mock_pyplot.figure.return_value = mock_fig
        mock_fig.add_subplot.side_effect = [mock_ax1, mock_ax2, mock_ax3]
        mock_fig.tight_layout.return_value = None

        # Mock axes methods
        mock_ax1.plot.return_value = None
        mock_ax1.set_ylabel.return_value = None
        mock_ax1.legend.return_value = None
        mock_ax1.axvline.return_value = None

        mock_ax2.pcolor.return_value = None
        mock_ax2.set_xlabel.return_value = None
        mock_ax2.set_ylabel.return_value = None
        mock_ax2.plot.return_value = None

        mock_ax3.plot.return_value = None
        mock_ax3.set_xlabel.return_value = None
        mock_ax3.axhline.return_value = None

        # Create mock PFactor
        mock_pfactor = mock.Mock()
        mock_pfactor.time_phase_snr.return_value = 1.0

        # Test data
        snrs = {"H1": 10.0, "L1": 8.0}
        horizons = {"H1": 100.0, "L1": 90.0}

        result = plot_dtdphi(
            mock_pfactor, "H1", "L1", snrs, horizons, event_dt=0.005, event_dphi=1.57
        )

        assert result is mock_fig
        # Should have called event marker methods
        mock_ax1.axvline.assert_called_once()
        mock_ax2.plot.assert_called()
        mock_ax3.axhline.assert_called_once()


class TestPlotLikelihoodRatioCcdf:
    """Test cases for plot_likelihood_ratio_ccdf function"""

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.math")
    def test_plot_likelihood_ratio_ccdf_basic(self, mock_math, mock_init_plot):
        """Test plot_likelihood_ratio_ccdf basic functionality"""
        mock_fig, mock_ax = TestBasicPlotFunctions().setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock math functions
        mock_math.ceil.return_value = 10
        mock_math.floor.return_value = -3
        mock_math.log10.return_value = -3

        # Create mock fapfar
        mock_fapfar = TestBasicPlotFunctions().create_mock_fapfar()
        mock_fapfar.fap_from_rank.return_value = 0.001

        result = plot_likelihood_ratio_ccdf(mock_fapfar, (0, 10))

        assert result is mock_fig
        mock_ax.semilogy.assert_called()
        mock_ax.set_xlim.assert_called()
        mock_ax.set_ylim.assert_called()

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.math")
    def test_plot_likelihood_ratio_ccdf_with_observations(
        self, mock_math, mock_init_plot
    ):
        """Test plot_likelihood_ratio_ccdf with observed likelihood ratios"""
        mock_fig, mock_ax = TestBasicPlotFunctions().setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock math functions
        mock_math.ceil.return_value = 10
        mock_math.floor.return_value = -3
        mock_math.log10.return_value = -3

        # Create mock fapfar
        mock_fapfar = TestBasicPlotFunctions().create_mock_fapfar()
        mock_fapfar.fap_from_rank.return_value = 0.001

        # Observed likelihood ratios
        observed = np.array([[1.0, 0.1], [2.0, 0.01], [3.0, 0.001]])

        result = plot_likelihood_ratio_ccdf(
            mock_fapfar,
            (0, 10),
            observed_ln_likelihood_ratios=observed,
            is_open_box=True,
        )

        assert result is mock_fig
        # Should have plotted the observed points
        assert mock_ax.semilogy.call_count >= 2
        mock_ax.legend.assert_called()

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.math")
    def test_plot_likelihood_ratio_ccdf_with_markers(self, mock_math, mock_init_plot):
        """Test plot_likelihood_ratio_ccdf with likelihood ratio markers"""
        mock_fig, mock_ax = TestBasicPlotFunctions().setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock math functions
        mock_math.ceil.return_value = 10
        mock_math.floor.return_value = -3
        mock_math.log10.return_value = -3

        # Mock axes methods
        mock_ax.axvline.return_value = None

        # Create mock fapfar
        mock_fapfar = TestBasicPlotFunctions().create_mock_fapfar()
        mock_fapfar.fap_from_rank.return_value = 0.001

        # Likelihood ratio markers
        markers = [5.0, 7.5, 9.0]

        result = plot_likelihood_ratio_ccdf(
            mock_fapfar, (0, 10), ln_likelihood_ratio_markers=markers
        )

        assert result is mock_fig
        # Should have called axvline for each marker
        assert mock_ax.axvline.call_count == 3

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.math")
    def test_plot_likelihood_ratio_ccdf_closed_box(self, mock_math, mock_init_plot):
        """Test plot_likelihood_ratio_ccdf with closed box (time shifted)"""
        mock_fig, mock_ax = TestBasicPlotFunctions().setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock math functions
        mock_math.ceil.return_value = 10
        mock_math.floor.return_value = -3
        mock_math.log10.return_value = -3

        # Create mock fapfar
        mock_fapfar = TestBasicPlotFunctions().create_mock_fapfar()
        mock_fapfar.fap_from_rank.return_value = 0.001

        # Observed likelihood ratios
        observed = np.array([[1.0, 0.1], [2.0, 0.01]])

        result = plot_likelihood_ratio_ccdf(
            mock_fapfar,
            (0, 10),
            observed_ln_likelihood_ratios=observed,
            is_open_box=False,
        )

        assert result is mock_fig
        # Check that legend shows "time shifted"
        mock_ax.legend.assert_called()


class TestPlotHorizonDistanceVsTime(TestBasicPlotFunctions):
    """Additional test cases for plot_horizon_distance_vs_time"""

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.plotutil.colour_from_instruments")
    @mock.patch("strike.plots.stats.matplotlib.ticker")
    @mock.patch("strike.plots.stats.math")
    def test_plot_horizon_distance_vs_time_with_tref(
        self, mock_math, mock_ticker, mock_colour, mock_init_plot
    ):
        """Test plot_horizon_distance_vs_time with reference time"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock color function
        mock_colour.return_value = "blue"

        # Mock math functions
        mock_math.floor.return_value = 1000
        mock_math.ceil.return_value = 1002

        # Mock ticker
        mock_ticker.MultipleLocator.return_value = mock.Mock()

        # Mock axes methods
        mock_ax.xaxis.set_major_locator.return_value = None
        mock_ax.yaxis.set_minor_locator.return_value = None
        mock_ax.yaxis.set_major_locator.return_value = None
        mock_ax.set_yscale.return_value = None

        # Mock rankingstat object with horizon history
        mock_rankingstat = mock.Mock()
        mock_horizon_history = mock.Mock()
        mock_rankingstat.terms = {"P_of_tref_Dh": mock.Mock()}
        mock_rankingstat.terms["P_of_tref_Dh"].horizon_history = mock_horizon_history

        # Mock horizon history methods
        mock_tree = mock.Mock()
        mock_tree.keys.return_value = [1000.0, 1001.0, 1002.0]
        mock_tree.__getitem__ = mock.Mock(side_effect=lambda x: 120.0)

        # Mock horizon_history as a dict-like object with items() method
        mock_horizon_history.items.return_value = [("H1", mock_tree), ("L1", mock_tree)]

        tlohi = (1000.0, 1002.0)

        result = plot_horizon_distance_vs_time(
            mock_rankingstat, tlohi, masses=(1.4, 1.4), tref=1001.0
        )

        assert result is mock_fig
        # Should use reference time in xlabel
        assert "Time From GPS" in mock_ax.set_xlabel.call_args[0][0]

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.plotutil.colour_from_instruments")
    @mock.patch("strike.plots.stats.matplotlib.ticker")
    @mock.patch("strike.plots.stats.math")
    def test_plot_horizon_distance_vs_time_empty_history(
        self, mock_math, mock_ticker, mock_colour, mock_init_plot
    ):
        """Test plot_horizon_distance_vs_time with empty history"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock color function
        mock_colour.return_value = "blue"

        # Mock math functions
        mock_math.floor.return_value = 1000
        mock_math.ceil.return_value = 1002

        # Mock ticker
        mock_ticker.MultipleLocator.return_value = mock.Mock()

        # Mock axes methods
        mock_ax.xaxis.set_major_locator.return_value = None
        mock_ax.yaxis.set_minor_locator.return_value = None
        mock_ax.yaxis.set_major_locator.return_value = None
        mock_ax.set_yscale.return_value = None

        # Mock rankingstat object with empty horizon history
        mock_rankingstat = mock.Mock()
        mock_horizon_history = mock.Mock()
        mock_rankingstat.terms = {"P_of_tref_Dh": mock.Mock()}
        mock_rankingstat.terms["P_of_tref_Dh"].horizon_history = mock_horizon_history

        # Mock empty horizon history
        mock_tree = mock.Mock()
        mock_tree.keys.return_value = []  # No history
        mock_tree.__getitem__ = mock.Mock(side_effect=lambda x: 120.0)

        # Mock horizon_history as a dict-like object with items() method
        mock_horizon_history.items.return_value = [("H1", mock_tree)]

        tlohi = (1000.0, 1002.0)

        result = plot_horizon_distance_vs_time(mock_rankingstat, tlohi)

        assert result is mock_fig

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.plotutil.colour_from_instruments")
    @mock.patch("strike.plots.stats.matplotlib.ticker")
    @mock.patch("strike.plots.stats.math")
    def test_plot_horizon_distance_vs_time_value_error(
        self, mock_math, mock_ticker, mock_colour, mock_init_plot
    ):
        """Test plot_horizon_distance_vs_time handles ValueError in max()"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock color function
        mock_colour.return_value = "blue"

        # Mock math functions
        mock_math.floor.return_value = 1000
        mock_math.ceil.return_value = 1002

        # Mock ticker
        mock_ticker.MultipleLocator.return_value = mock.Mock()

        # Mock axes methods
        mock_ax.xaxis.set_major_locator.return_value = None
        mock_ax.yaxis.set_minor_locator.return_value = None
        mock_ax.yaxis.set_major_locator.return_value = None
        mock_ax.set_yscale.return_value = None

        # Mock rankingstat object with horizon history
        mock_rankingstat = mock.Mock()
        mock_horizon_history = mock.Mock()
        mock_rankingstat.terms = {"P_of_tref_Dh": mock.Mock()}
        mock_rankingstat.terms["P_of_tref_Dh"].horizon_history = mock_horizon_history

        # Mock horizon history with empty y values
        mock_tree = mock.Mock()
        mock_tree.keys.return_value = [1000.0]  # Single time
        mock_tree.__getitem__ = mock.Mock(
            side_effect=lambda x: None
        )  # Will cause issues with max

        # Mock horizon_history
        mock_horizon_history.items.return_value = [("H1", mock_tree)]

        tlohi = (1000.0, 1002.0)

        # Mock max to raise ValueError
        with mock.patch("builtins.max", side_effect=[ValueError, 1.0]):
            result = plot_horizon_distance_vs_time(mock_rankingstat, tlohi)

        assert result is mock_fig


class TestPlotRateVsBackgroundLnL(TestBasicPlotFunctions):
    """Additional test cases for plot_rate_vs_background_lnL"""

    @mock.patch("strike.plots.stats.plotutil.init_plot")
    @mock.patch("strike.plots.stats.math")
    def test_plot_rate_vs_background_lnL_hi_less_than_lo(
        self, mock_math, mock_init_plot
    ):
        """Test plot_rate_vs_background_lnL when hi < lo condition"""
        mock_fig, mock_ax = self.setup_plot_mocks()
        mock_init_plot.return_value = (mock_fig, mock_ax)

        # Mock axes methods
        mock_ax.set_position.return_value = None
        mock_fig.suptitle.return_value = None
        mock_ax.twiny.return_value = mock.Mock()
        mock_twin_ax = mock_ax.twiny.return_value
        mock_twin_ax.set_xlim.return_value = None
        mock_twin_ax.set_xlabel.return_value = None
        mock_twin_ax.axvspan.return_value = None
        mock_twin_ax.set_xticks.return_value = None
        mock_twin_ax.set_xticklabels.return_value = None

        # Mock math functions
        mock_math.ceil.side_effect = lambda x: int(x) + 1
        mock_math.floor.side_effect = lambda x: int(x)
        mock_math.log10.side_effect = lambda x: np.log10(x)

        # Create mock fapfar with special rank_from_fap behavior
        mock_fapfar = self.create_mock_fapfar()
        # Make rank_from_fap return values that cause hi < lo
        mock_fapfar.rank_from_fap.side_effect = [
            10.0,
            5.0,
            3.0,
            1.0,
        ]  # Decreasing values

        # Create stats data
        zerolag_stats = np.array([1.0, 2.0, 3.0])
        background_stats = np.array([0.5, 1.5, 2.5])

        result = plot_rate_vs_background_lnL(
            zerolag_stats, background_stats, mock_fapfar
        )

        assert result is mock_fig
        # axvspan should be called fewer times due to the skip condition
        assert mock_twin_ax.axvspan.call_count < 3
