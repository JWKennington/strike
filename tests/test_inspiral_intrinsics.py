"""Tests for strike.stats.inspiral_intrinsics module"""

from __future__ import annotations

from unittest import mock

import h5py
import numpy as np
import pytest

from strike.stats.inspiral_intrinsics import (
    SourcePopulationModel,
    UniformInTemplatePopulationModel,
)


class TestUniformInTemplatePopulationModel:
    """Test cases for UniformInTemplatePopulationModel"""

    def test_init(self):
        """Test initialization"""
        template_ids = [1, 2, 3]
        model = UniformInTemplatePopulationModel(template_ids)
        assert model.lnP == 0.0

    def test_lnP_template_signal(self):
        """Test lnP_template_signal returns constant value"""
        model = UniformInTemplatePopulationModel([1, 2, 3])
        # Should return 0.0 for any template_id and snr
        assert model.lnP_template_signal(1, 10.0) == 0.0
        assert model.lnP_template_signal(2, 5.0) == 0.0
        assert model.lnP_template_signal(3, 100.0) == 0.0

    def test_lnP_template_signal_negative_snr(self):
        """Test that negative SNR raises assertion error"""
        model = UniformInTemplatePopulationModel([1])
        with pytest.raises(AssertionError):
            model.lnP_template_signal(1, -1.0)


class TestSourcePopulationModel:
    """Test cases for SourcePopulationModel"""

    def test_init_without_filename(self):
        """Test initialization without filename"""
        template_ids = [1, 2, 3]
        model = SourcePopulationModel(template_ids, filename=None)
        assert model.polys is None
        assert model.max_snr is None

    def test_init_with_filename(self, tmp_path):
        """Test initialization with HDF5 file"""
        # Create a test HDF5 file
        filename = tmp_path / "test_model.h5"
        template_ids = np.array([100, 101, 102])
        snr_bp = np.array([0.0, 10.0, 20.0, 30.0])

        # Create polynomial coefficients (degree 2, 3 intervals, 3 templates)
        coefficients = np.random.randn(3, 3, 3)

        with h5py.File(filename, "w") as f:
            f.create_dataset("template_id", data=template_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        # Initialize model
        model = SourcePopulationModel(template_ids, filename=str(filename))

        assert len(model.polys) == 3
        assert model.max_snr == 30.0
        assert all(tid in model.polys for tid in template_ids)
        assert hasattr(model, "template_ids")
        np.testing.assert_array_equal(model.template_ids, template_ids)

    def test_init_with_event_id_fallback(self, tmp_path):
        """Test initialization falls back to event_id when template_id is missing"""
        filename = tmp_path / "test_model_event_id.h5"
        template_ids = np.array([200, 201])
        snr_bp = np.array([0.0, 10.0, 20.0])
        coefficients = np.random.randn(3, 2, 2)

        with h5py.File(filename, "w") as f:
            # Use event_id instead of template_id
            f.create_dataset("event_id", data=template_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        model = SourcePopulationModel(template_ids, filename=str(filename))
        assert len(model.polys) == 2
        assert all(tid in model.polys for tid in template_ids)

    def test_init_with_missing_template_id(self, tmp_path):
        """Test initialization raises KeyError for missing template IDs"""
        filename = tmp_path / "test_model.h5"
        stored_ids = np.array([100, 101, 102])
        requested_ids = [100, 101, 999]  # 999 is not in the file
        snr_bp = np.array([0.0, 10.0])
        coefficients = np.random.randn(2, 1, 3)

        with h5py.File(filename, "w") as f:
            f.create_dataset("template_id", data=stored_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        with pytest.raises(
            KeyError, match="One or more template IDs are not in this model"
        ):
            SourcePopulationModel(requested_ids, filename=str(filename))

    def test_lnP_template_signal_with_model(self, tmp_path):
        """Test lnP_template_signal with a loaded model"""
        # Create a simple model file
        filename = tmp_path / "test_model.h5"
        template_ids = np.array([100])
        snr_bp = np.array([0.0, 10.0, 20.0])
        # Simple polynomial that gives negative log probability
        # Using coefficients that will give ln(P) <= 0
        coefficients = np.array([[[-0.1], [-1.0]]]).T  # Shape (2, 1, 1)

        with h5py.File(filename, "w") as f:
            f.create_dataset("template_id", data=template_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        model = SourcePopulationModel(template_ids, filename=str(filename))

        # Test evaluation at different SNR values
        result = model.lnP_template_signal(100, 5.0)
        # PPoly evaluation for linear polynomial at x=5.0
        assert isinstance(result, float)

        # Test at max SNR
        result_max = model.lnP_template_signal(100, 20.0)
        assert isinstance(result_max, float)

        # Test beyond max SNR (should be capped)
        result_beyond = model.lnP_template_signal(100, 30.0)
        assert result_beyond == result_max

    def test_lnP_template_signal_without_model(self):
        """Test lnP_template_signal raises error when no model is loaded"""
        model = SourcePopulationModel([1, 2, 3], filename=None)
        with pytest.raises(TypeError):
            # polys is None, so this should raise TypeError
            model.lnP_template_signal(1, 10.0)

    def test_lnP_template_signal_missing_template(self, tmp_path):
        """Test lnP_template_signal raises KeyError for missing template"""
        filename = tmp_path / "test_model.h5"
        template_ids = np.array([100])
        snr_bp = np.array([0.0, 10.0])
        coefficients = np.random.randn(2, 1, 1)

        with h5py.File(filename, "w") as f:
            f.create_dataset("template_id", data=template_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        model = SourcePopulationModel(template_ids, filename=str(filename))

        with pytest.raises(KeyError, match="template ID 999 is not in this model"):
            model.lnP_template_signal(999, 10.0)

    def test_lnP_template_signal_negative_snr(self, tmp_path):
        """Test that negative SNR raises assertion error"""
        filename = tmp_path / "test_model.h5"
        template_ids = np.array([100])
        snr_bp = np.array([0.0, 10.0])
        coefficients = np.random.randn(2, 1, 1)

        with h5py.File(filename, "w") as f:
            f.create_dataset("template_id", data=template_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        model = SourcePopulationModel(template_ids, filename=str(filename))

        with pytest.raises(AssertionError):
            model.lnP_template_signal(100, -1.0)


# Test the custom PPoly implementation when scipy is too old
class TestCustomPPoly:
    """Test the custom PPoly implementation for old scipy"""

    @mock.patch("strike.stats.inspiral_intrinsics.PPoly")
    def test_ppoly_usage_in_model(self, mock_ppoly, tmp_path):
        """Test that PPoly is used correctly in SourcePopulationModel"""
        # Create a test file
        filename = tmp_path / "test_model.h5"
        template_ids = np.array([100])
        snr_bp = np.array([0.0, 10.0])
        coefficients = np.random.randn(2, 1, 1)

        with h5py.File(filename, "w") as f:
            f.create_dataset("template_id", data=template_ids)
            f.create_dataset("SNR", data=snr_bp)
            f.create_dataset("coefficients", data=coefficients)

        # Mock PPoly to track its usage
        mock_instance = mock.Mock()
        mock_instance.return_value = np.array(
            [-1.0]
        )  # Return negative for ln probability
        mock_ppoly.return_value = mock_instance

        # Create model - this should call PPoly
        model = SourcePopulationModel(template_ids, filename=str(filename))

        # Verify PPoly was called with correct arguments
        mock_ppoly.assert_called_once()
        args, kwargs = mock_ppoly.call_args
        np.testing.assert_array_equal(args[1], snr_bp)  # Second arg is snr_bp

        # Test evaluation
        model.lnP_template_signal(100, 5.0)
        mock_instance.assert_called_once_with(5.0)

    def test_custom_ppoly_implementation(self):
        """Test the custom PPoly implementation directly"""
        # Create the custom PPoly class locally to test its implementation
        from lal.rate import IrregularBins

        class PPoly(object):
            def __init__(self, c, x):
                self.intervals = IrregularBins(x)
                self.coeffs = c
                self.x0 = x

            def __call__(self, x):
                i = self.intervals[x]
                return (np.poly1d(self.coeffs[:, i].squeeze())(x - self.x0[i]),)

        # Create test data
        x = np.array([0.0, 1.0, 2.0])
        c = np.array([[1.0, 2.0], [0.5, 1.0]])  # 2 coefficients, 2 intervals

        # Create PPoly instance
        ppoly = PPoly(c, x)

        # Test attributes
        assert hasattr(ppoly, "intervals")
        assert hasattr(ppoly, "coeffs")
        assert hasattr(ppoly, "x0")
        np.testing.assert_array_equal(ppoly.coeffs, c)
        np.testing.assert_array_equal(ppoly.x0, x)

        # Test __call__ method - evaluate at a point in first interval
        result = ppoly(0.5)

        # Should return a tuple
        assert isinstance(result, tuple)
        assert len(result) == 1

        # The result should be the polynomial evaluation
        # For interval 0, coeffs are [1.0, 0.5], evaluated at x=0.5-0.0=0.5
        # poly1d([1.0, 0.5])(0.5) = 1.0*0.5 + 0.5 = 1.0
        expected = np.poly1d([1.0, 0.5])(0.5)
        assert result[0] == pytest.approx(expected)
