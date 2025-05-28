"""
Test module to compare BinnedArray implementations.

This module demonstrates the local BinnedArray from strike.stats.rate
and provides a framework for comparing with lal's implementation if available.
"""

import pytest
import numpy as np

from strike.stats.rate import BinnedArray, NDBins, LinearBins
from lal.rate import BinnedArray as LALBinnedArray
from lal.rate import NDBins as LALNDBins
from lal.rate import LinearBins as LALLinearBins


class TestBinnedArrayComparison:
    """Test class for comparing BinnedArray implementations"""
    
    def test_local_binned_array_creation(self):
        """Test creating a BinnedArray with the local implementation"""
        # Create 1D binned array
        bins_1d = NDBins((LinearBins(0, 10, 5),))
        ba_1d = BinnedArray(bins_1d)
        
        assert ba_1d.array.shape == (5,)
        assert len(ba_1d) == 5
        
        # Create 2D binned array
        bins_2d = NDBins((LinearBins(-0.5, 1.5, 2), LinearBins(-0.5, 1.5, 2)))
        ba_2d = BinnedArray(bins_2d)
        
        assert ba_2d.array.shape == (2, 2)
    
    def test_local_binned_array_indexing(self):
        """Test indexing and value assignment in local BinnedArray"""
        bins = NDBins((LinearBins(0, 10, 5),))
        ba = BinnedArray(bins)
        
        # Test assignment - both 0 and 0.5 go to the same bin
        ba[0,] = 1.0
        ba[0.5,] = 2.0
        
        # Both values should be the same since they're in the same bin
        assert ba[0,] == 2.0  # Last assignment wins
        assert ba[0.5,] == 2.0
        assert ba.at_centres()[0] == 2.0  # Value of first bin
    
    def test_local_binned_array_operations(self):
        """Test arithmetic operations on local BinnedArray"""
        bins = NDBins((LinearBins(0, 10, 5),))
        ba1 = BinnedArray(bins)
        ba2 = BinnedArray(bins)
        
        # Set some values
        ba1[2.5,] = 5.0
        ba2[2.5,] = 3.0
        
        # Test addition
        ba3 = ba1 + ba2
        assert ba3[2.5,] == 8.0
        
        # Test in-place addition
        ba1 += ba2
        assert ba1[2.5,] == 8.0
    
    def test_local_binned_array_methods(self):
        """Test various methods of local BinnedArray"""
        bins = NDBins((LinearBins(-0.5, 1.5, 2), LinearBins(-0.5, 1.5, 2)))
        ba = BinnedArray(bins)
        
        # Set values
        ba[0, 0] = 0
        ba[0, 1] = 1
        ba[1, 0] = 2
        ba[1, 1] = 4
        
        # Test argmin and argmax
        assert ba.argmin() == (0.0, 0.0)
        assert ba.argmax() == (1.0, 1.0)
        
        # Test centres
        centres = ba.centres()
        assert len(centres) == 2
        np.testing.assert_array_equal(centres[0], [0.0, 1.0])
        np.testing.assert_array_equal(centres[1], [0.0, 1.0])
    
    def test_binned_array_with_existing_array(self):
        """Test creating BinnedArray with existing numpy array"""
        bins = NDBins((LinearBins(0, 10, 5),))
        existing_array = np.array([1, 2, 3, 4, 5], dtype=float)
        
        ba = BinnedArray(bins, array=existing_array)
        np.testing.assert_array_equal(ba.array, existing_array)
        
        # Test shape mismatch
        with pytest.raises(ValueError):
            wrong_shape = np.zeros((5, 1))
            BinnedArray(bins, array=wrong_shape)
    
    def test_lal_vs_local_binned_array(self):
        """
        Compare LAL and local BinnedArray implementations.
        """
        # Create identical binnings for both implementations
        local_bins = NDBins((LinearBins(0, 10, 5),))
        lal_bins = LALNDBins((LALLinearBins(0, 10, 5),))
        
        # Create both implementations
        local_ba = BinnedArray(local_bins)
        lal_ba = LALBinnedArray(lal_bins)
        
        # Set same values in both
        for i in range(5):
            coord = (i * 2.0,)
            local_ba[coord] = float(i)
            lal_ba[coord] = float(i)
        
        # Compare array contents
        np.testing.assert_array_equal(local_ba.at_centres(), lal_ba.at_centres())
        
        # Compare argmax and argmin
        assert local_ba.argmax() == lal_ba.argmax()
        assert local_ba.argmin() == lal_ba.argmin()
        
        # Test arithmetic operations
        local_ba2 = BinnedArray(local_bins)
        lal_ba2 = LALBinnedArray(lal_bins)
        
        for i in range(5):
            coord = (i * 2.0,)
            local_ba2[coord] = float(i * 2)
            lal_ba2[coord] = float(i * 2)
        
        # Test addition
        local_sum = local_ba + local_ba2
        lal_sum = lal_ba + lal_ba2
        np.testing.assert_array_equal(local_sum.at_centres(), lal_sum.at_centres())
    
    def test_lal_vs_local_2d_binned_array(self):
        """Compare LAL and local BinnedArray implementations for 2D arrays"""
        # Create identical 2D binnings
        local_bins = NDBins((LinearBins(-0.5, 1.5, 2), LinearBins(-0.5, 1.5, 2)))
        lal_bins = LALNDBins((LALLinearBins(-0.5, 1.5, 2), LALLinearBins(-0.5, 1.5, 2)))
        
        # Create both implementations
        local_ba = BinnedArray(local_bins)
        lal_ba = LALBinnedArray(lal_bins)
        
        # Set same values
        test_values = [(0, 0, 1.0), (0, 1, 2.0), (1, 0, 3.0), (1, 1, 4.0)]
        for x, y, val in test_values:
            local_ba[x, y] = val
            lal_ba[x, y] = val
        
        # Compare array contents
        np.testing.assert_array_equal(local_ba.at_centres(), lal_ba.at_centres())
        
        # Compare methods
        assert local_ba.argmax() == lal_ba.argmax()
        assert local_ba.argmin() == lal_ba.argmin()
        
        # Compare centres
        local_centres = local_ba.centres()
        lal_centres = lal_ba.centres()
        for i in range(len(local_centres)):
            np.testing.assert_array_equal(local_centres[i], lal_centres[i])
    
    def test_lal_vs_local_edge_cases(self):
        """Test edge cases in both implementations"""
        # Test with very small bins
        local_bins = NDBins((LinearBins(0, 1, 100),))
        lal_bins = LALNDBins((LALLinearBins(0, 1, 100),))
        
        local_ba = BinnedArray(local_bins)
        lal_ba = LALBinnedArray(lal_bins)
        
        # Test boundary values
        test_coords = [0.0, 0.01, 0.5, 0.99, 1.0]
        for coord in test_coords:
            val = coord * 100
            local_ba[coord,] = val
            lal_ba[coord,] = val
        
        # Both should handle boundaries the same way
        for coord in test_coords:
            assert abs(local_ba[coord,] - lal_ba[coord,]) < 1e-10
    
    def test_binned_array_copy(self):
        """Test copying BinnedArray"""
        bins = NDBins((LinearBins(0, 10, 5),))
        ba1 = BinnedArray(bins)
        ba1[2.5,] = 10.0
        
        # Test copy
        ba2 = ba1.copy()
        assert ba2[2.5,] == 10.0
        
        # Modify copy shouldn't affect original
        ba2[2.5,] = 20.0
        assert ba1[2.5,] == 10.0
        assert ba2[2.5,] == 20.0
        
        # But bins should be shared
        assert ba1.bins is ba2.bins


if __name__ == "__main__":
    pytest.main([__file__, "-v"])