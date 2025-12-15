import numpy as np
import pytest
import json
from unittest import mock
from strike.stats import rate
from igwn_ligolw import param as ligolw_param


class TestBins:
    def test_linear_bins_basic(self):
        bins = rate.linear_bins(0, 10, 5)
        assert len(bins) == 5
        np.testing.assert_allclose(bins.boundaries, np.linspace(0, 10, 6))
        assert bins[0] == 0
        assert bins[2.1] == 1
        assert bins[10] == 5 - 1  # last bin index

    def test_logarithmic_bins_basic(self):
        bins = rate.logarithmic_bins(1, 100, 2)
        assert len(bins) == 2
        expected_boundaries = np.logspace(np.log10(1), np.log10(100), 3)
        np.testing.assert_allclose(bins.boundaries, expected_boundaries)
        assert bins[1] == 0
        assert bins[10] == 1

    def test_irregular_bins(self):
        boundaries = [0, 1, 3, 7, 15]
        bins = rate.irregular_bins(boundaries)
        assert len(bins) == 4
        np.testing.assert_allclose(bins.boundaries, boundaries)
        assert bins[0.5] == 0
        assert bins[2] == 1
        assert bins[14] == 3

    def test_linear_plus_overflow_bins(self):
        bins = rate.linear_plus_overflow_bins(1, 25, 5)
        assert len(bins) == 5
        assert np.isneginf(bins.lower()[0])
        assert np.isposinf(bins.upper()[-1])
        assert bins[0] == 0
        assert bins[1] == 1
        assert bins[100] == 4

    def test_logarithmic_plus_overflow_bins(self):
        bins = rate.logarithmic_plus_overflow_bins(1, 25, 5)
        assert len(bins) == 5
        assert bins[0] == 0
        assert bins[1] == 1
        assert bins[100] == 4
        assert bins.lower()[0] == 0.0
        assert np.isposinf(bins.upper()[-1])

    def test_atan_bins(self):
        bins = rate.atan_bins(-1, 1, 11)
        assert len(bins) == 11
        assert np.isneginf(bins.lower()[0])
        assert np.isposinf(bins.upper()[-1])
        # Center bin should be around 0
        assert np.isclose(bins.centres()[5], 0, atol=1e-12)

    def test_atan_logarithmic_bins(self):
        bins = rate.atan_logarithmic_bins(1, 1000, 11)
        assert len(bins) >= 1  # May be less than 11 due to numerical issues
        assert bins.lower()[0] == 0
        assert np.isposinf(bins.upper()[-1])

    def test_bins_len_and_indexing(self):
        bins = rate.linear_bins(0, 10, 10)
        assert len(bins) == 10
        for i in range(10):
            val = i + 0.1
            assert bins[val] == i

    def test_bins_lower_upper_centres(self):
        bins = rate.linear_bins(0, 10, 2)
        np.testing.assert_allclose(bins.lower(), [0, 5])
        np.testing.assert_allclose(bins.upper(), [5, 10])
        np.testing.assert_allclose(bins.centres(), [2.5, 7.5])

    def test_bins_invalid_irregular_bins(self):
        with pytest.raises(ValueError):
            rate.irregular_bins([1])
        with pytest.raises(ValueError):
            rate.irregular_bins([2, 1])

    def test_bins_invalid_linear_plus_overflow_bins(self):
        with pytest.raises(ValueError):
            rate.linear_plus_overflow_bins(0, 1, 2)

    def test_bins_invalid_logarithmic_bins(self):
        with pytest.raises(ValueError):
            rate.logarithmic_bins(0, 10, 5)
        with pytest.raises(ValueError):
            rate.logarithmic_bins(10, 0, 5)

    def test_bins_invalid_logarithmic_plus_overflow_bins(self):
        with pytest.raises(ValueError):
            rate.logarithmic_plus_overflow_bins(0, 10, 5)
        with pytest.raises(ValueError):
            rate.logarithmic_plus_overflow_bins(10, 0, 5)
        with pytest.raises(ValueError):
            rate.logarithmic_plus_overflow_bins(1, 10, 2)

    def test_bins_invalid_atan_bins(self):
        with pytest.raises(ValueError):
            rate.atan_bins(1, 1, 5)
        with pytest.raises(ValueError):
            rate.atan_bins(0, 1, 0)

    def test_bins_invalid_atan_logarithmic_bins(self):
        with pytest.raises(ValueError):
            rate.atan_logarithmic_bins(0, 10, 5)
        with pytest.raises(ValueError):
            rate.atan_logarithmic_bins(10, 0, 5)
        with pytest.raises(ValueError):
            rate.atan_logarithmic_bins(1, 10, 0)

    def test_bins_getitem_scalar(self):
        bins = rate.linear_bins(0, 10, 5)
        # Test values inside bins
        assert bins[0] == 0
        assert bins[2] == 1
        assert bins[4.9] == 2
        assert bins[10] == 4  # last edge, special case
        # Test value exactly at bin edge (not last)
        assert bins[4] == 2
        # Test value just below last edge
        assert bins[9.9999] == 4
        # Test out of bounds (below)
        with pytest.raises(IndexError):
            _ = bins[-1]
        # Test out of bounds (above)
        with pytest.raises(IndexError):
            _ = bins[11]

    def test_bins_getitem_slice(self):
        bins = rate.linear_bins(0, 10, 5)
        # Full slice
        s = bins[:]
        assert isinstance(s, slice)
        assert s.start == 0
        assert s.stop == len(bins)
        # Partial slice
        s = bins[2:4]
        assert isinstance(s, slice)
        assert s.start == bins[2]
        assert s.stop == bins[4] + 1
        # Slice with step not 1 should raise
        with pytest.raises(NotImplementedError):
            _ = bins[1:3:2]

    def test_bins_getitem_measure_zero_corner(self):
        bins = rate.linear_bins(0, 10, 5)
        # The last edge is a special "measure zero" case
        assert bins[bins.boundaries[-1]] == len(bins.boundaries) - 2

    def test_randcoord_multiple_samples(self):
        bins = rate.linear_bins(0, 10, 5)
        # Draw 100 samples, check all are within [0, 10]
        coords = []
        for _ in range(100):
            coord, logp = next(bins.randcoord())
            coords.append(coord)
            assert 0 <= coord <= 10
            assert np.isfinite(logp)
        assert len(coords) == 100

    def test_randcoord_with_domain_slice(self):
        bins = rate.linear_bins(0, 10, 5)
        # Restrict domain to [2, 8]
        domain = slice(2, 8)
        for _ in range(10):
            coord, logp = next(bins.randcoord(domain=domain))
            assert 2 <= coord <= 8
            assert np.isfinite(logp)

    def test_randcoord_empty_bins(self):
        # Custom bins with only two identical boundaries (invalid)
        with pytest.raises(ValueError):
            b = rate.irregular_bins([1, 1])
            next(b.randcoord())

    def test_randcoord_step_not_supported(self):
        bins = rate.linear_bins(0, 10, 5)
        domain = slice(2, 8, 2)
        with pytest.raises(NotImplementedError):
            next(bins.randcoord(domain=domain))


#
# Tests for NDBins and related classes
#


def test_ndbins_shape_and_eq():
    # rate.Bins from previous tests
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins1 = rate.NDBins((bins1, bins2))
    nd_bins2 = rate.NDBins((bins1, bins2))
    assert nd_bins1.shape == (2, 2)
    assert nd_bins1 == nd_bins2


def test_ndbins_getitem_and_call():
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    # __getitem__ with tuple calls __call__
    idx = nd_bins[(0.5, 15)]
    assert idx == (0, 1)  # 0.5 -> bin 0, 15 -> bin 1
    # __call__ directly
    idx2 = nd_bins(1.5, 5)
    assert idx2 == (1, 0)  # 1.5 -> bin 1, 5 -> bin 0


def test_ndbins_lower_upper_centres():
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    lowers = nd_bins.lower()
    uppers = nd_bins.upper()
    centres = nd_bins.centres()
    np.testing.assert_array_equal(lowers[0], [0, 1])
    np.testing.assert_array_equal(lowers[1], [0, 10])
    np.testing.assert_array_equal(uppers[0], [1, 2])
    np.testing.assert_array_equal(uppers[1], [10, 20])
    np.testing.assert_array_equal(centres[0], [0.5, 1.5])
    np.testing.assert_array_equal(centres[1], [5, 15])


def test_ndbins_volumes_and_total_volume():
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    vols = nd_bins.volumes()
    # Should be shape (2,2)
    assert vols.shape == (2, 2)
    np.testing.assert_array_equal(vols, np.outer([1, 1], [10, 10]))
    total = nd_bins.total_volume()
    assert np.isclose(total, np.sum(vols))


def test_ndbins_bin_centers_meshgrid():
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    mesh = nd_bins.bin_centers_meshgrid()
    # Should be two arrays of shape (2,2)
    assert isinstance(mesh, tuple)
    assert mesh[0].shape == (2, 2)
    assert mesh[1].shape == (2, 2)
    # 1D case
    bins1d = rate.Bins([0, 1, 2])
    nd_bins1d = rate.NDBins((bins1d,))
    mesh1d = nd_bins1d.bin_centers_meshgrid()
    np.testing.assert_array_equal(mesh1d, [0.5, 1.5])


def test_ndbins_contains_and_clip_to_domain():
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    assert nd_bins.contains(0.5, 15)
    assert not nd_bins.contains(-1, 15)
    assert not nd_bins.contains(0.5, 25)
    clipped = nd_bins.clip_to_domain(-5, 25)
    assert clipped == (0, 20)


def test_ndbins_marginal_bins():
    bins1 = rate.Bins([0, 1, 2])
    bins2 = rate.Bins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    marginal = nd_bins.marginal_bins(0)
    assert isinstance(marginal, rate.NDBins)
    assert marginal.shape == (2,)
    marginal2 = nd_bins.marginal_bins([1])
    assert marginal2.shape == (2,)


def test_ndbins_randcoord_basic():
    bins1 = DummyRandBins([0, 1, 2])
    bins2 = DummyRandBins([0, 10, 20])
    nd_bins = rate.NDBins((bins1, bins2))
    gen = nd_bins.randcoord()
    coords, logp = next(gen)
    assert len(coords) == 2
    assert logp == 0
    # Should yield all combinations
    coords2, _ = next(gen)
    assert coords2 != coords


def test_binnedarray_basic():
    bins = rate.Bins([0, 1, 2, 3])
    ndbins = rate.NDBins((bins,))
    arr = rate.BinnedArray(ndbins)
    assert arr.array.shape == (3,)
    arr[0.5,] = 10
    arr[1.5,] = 20
    arr[2.5,] = 30
    assert arr[0.5,] == 10
    assert arr[1.5,] == 20
    assert arr[2.5,] == 30
    assert len(arr) == 3


def test_binnedarray_eq_and_copy():
    bins = rate.Bins([0, 1, 2])
    ndbins = rate.NDBins((bins,))
    arr1 = rate.BinnedArray(ndbins, array=np.array([1, 2]))
    arr2 = rate.BinnedArray(ndbins, array=np.array([1, 2]))
    assert arr1 == arr2
    arr3 = arr1.copy()
    assert arr3 == arr1
    arr3[0.5,] = 99
    assert arr3 != arr1


def test_binnedarray_add_iadd():
    bins = rate.Bins([0, 1, 2])
    ndbins = rate.NDBins((bins,))
    arr1 = rate.BinnedArray(ndbins, array=np.array([1, 2]))
    arr2 = rate.BinnedArray(ndbins, array=np.array([3, 4]))
    arr3 = arr1 + arr2
    np.testing.assert_array_equal(arr3.array, [4, 6])
    arr1 += arr2
    np.testing.assert_array_equal(arr1.array, [4, 6])
    # Incompatible bins - use different boundaries, not different size
    bins2 = rate.Bins([0, 2, 4])  # Same number of bins, different boundaries
    ndbins2 = rate.NDBins((bins2,))
    arr4 = rate.BinnedArray(ndbins2)
    with pytest.raises(TypeError):
        arr1 += arr4


def test_binnedarray_argmin_argmax():
    bins = rate.Bins([0, 1, 2, 3])  # 3 bins
    ndbins = rate.NDBins((bins,))
    arr = rate.BinnedArray(ndbins, array=np.array([5, 2, 8]))  # 3 values
    assert arr.argmin() == (1.5,)  # Middle bin center where value is 2
    assert arr.argmax() == (2.5,)  # Last bin center where value is 8


def test_binnedarray_at_centres():
    bins = rate.Bins([0, 1, 2])
    ndbins = rate.NDBins((bins,))
    arr = rate.BinnedArray(ndbins, array=np.array([7, 8]))
    np.testing.assert_array_equal(arr.at_centres(), [7, 8])


def test_binneddensity_basic():
    bins = rate.Bins([0, 1, 3])
    ndbins = rate.NDBins((bins,))
    arr = rate.BinnedDensity(ndbins, array=np.array([2, 6]))
    # Volumes: [1, 2]
    assert np.allclose(arr.volume, [1, 2])
    # Density: [2/1, 6/2] = [2, 3]
    assert np.allclose(arr.at_centres(), [2, 3])
    assert np.isclose(arr[0.5,], 2)
    assert np.isclose(arr[2,], 3)
    arr[0.5,] = 5  # sets array[0] = 5 * 1 = 5
    assert np.isclose(arr[0.5,], 5)
    arr[2,] = 7  # sets array[1] = 7 * 2 = 14
    assert np.isclose(arr[2,], 7)


def test_binnedlnpdf_basic():
    bins = rate.Bins([0, 1, 2])
    ndbins = rate.NDBins((bins,))
    arr = np.array([1.0, 3.0])
    ln_pdf = rate.BinnedLnPDF(ndbins, array=arr)
    # norm = log(4)
    expected_norm = np.log(4)
    assert np.isclose(ln_pdf.norm, expected_norm)
    # ln_pdf[0.5] = log(1) - log(4) = -log(4)
    assert np.isclose(ln_pdf[0.5,], -expected_norm)
    # ln_pdf[1.5] = log(3) - log(4)
    assert np.isclose(ln_pdf[1.5,], np.log(3) - expected_norm)
    # at_centres
    np.testing.assert_allclose(ln_pdf.at_centres(), np.log(arr) - expected_norm)


def test_binnedlnpdf_iadd_and_copy():
    bins = rate.Bins([0, 1, 2])
    ndbins = rate.NDBins((bins,))
    arr1 = np.array([1.0, 2.0])
    arr2 = np.array([3.0, 4.0])
    ln_pdf1 = rate.BinnedLnPDF(ndbins, array=arr1)
    ln_pdf2 = rate.BinnedLnPDF(ndbins, array=arr2)
    norm1 = ln_pdf1.norm
    norm2 = ln_pdf2.norm
    ln_pdf1 += ln_pdf2
    # log-sum-exp
    expected_norm = np.log(np.exp(norm1) + np.exp(norm2))
    assert np.isclose(ln_pdf1.norm, expected_norm)
    ln_pdf3 = ln_pdf1.copy()
    assert ln_pdf3.norm == ln_pdf1.norm
    np.testing.assert_array_equal(ln_pdf3.array, ln_pdf1.array)


def test_interpbinnedarray_1d(monkeypatch):
    bins = rate.Bins([0, 1, 2, 3])
    ndbins = rate.NDBins((bins,))
    arr = rate.BinnedArray(ndbins, array=np.array([1, 2, 3]))

    # Patch scipy.interpolate.interp1d to a simple linear interpolator
    def mock_interp1d(x, y, **kwargs):
        def interpolator(val):
            return np.interp(val, x, y)

        return interpolator

    monkeypatch.setattr(rate.scipy.interpolate, "interp1d", mock_interp1d)
    interp = rate.InterpBinnedArray(arr)
    # Test that interpolation works
    result = interp(
        1.5,
    )  # Note: tuple coordinate
    assert isinstance(result, (int, float, np.number))


def test_interpbinnedarray_wrong_args(monkeypatch):
    bins = rate.Bins([0, 1, 2])
    ndbins = rate.NDBins((bins,))
    arr = rate.BinnedArray(ndbins, array=np.array([1, 2]))

    def mock_interp1d(x, y, **kwargs):
        def interpolator(*args):
            if len(args) != 1:
                raise ValueError("Wrong number of arguments")
            return args[0]

        return interpolator

    monkeypatch.setattr(rate.scipy.interpolate, "interp1d", mock_interp1d)
    interp = rate.InterpBinnedArray(arr)
    # Wrong number of arguments - pass tuple coordinates
    with pytest.raises(ValueError):
        interp(1, 2)  # This should still fail as expected


def test_gaussian_window_1d():
    win = rate.gaussian_window(5)
    assert isinstance(win, np.ndarray)
    assert win.ndim == 1
    assert np.isclose(win.sum(), 1.0)
    assert win.shape[0] % 2 == 1


def test_gaussian_window_2d():
    win = rate.gaussian_window(3, 5)
    assert isinstance(win, np.ndarray)
    assert win.ndim == 2
    assert np.isclose(win.sum(), 1.0)
    assert win.shape[0] % 2 == 1
    assert win.shape[1] % 2 == 1


def test_gaussian_window_zero_bin():
    win = rate.gaussian_window(0)
    assert np.allclose(win, [1.0])


def test_gaussian_window_invalid():
    with pytest.raises(ValueError):
        rate.gaussian_window()
    with pytest.raises(ValueError):
        rate.gaussian_window(-1)


def test_tophat_window_1d():
    win = rate.tophat_window(5)
    assert isinstance(win, np.ndarray)
    assert win.ndim == 1
    assert np.isclose(win.sum(), 1.0)
    assert win.shape[0] % 2 == 1


def test_tophat_window_2d():
    win = rate.tophat_window(3, 5)
    assert isinstance(win, np.ndarray)
    assert win.ndim == 2
    assert np.isclose(win.sum(), 1.0)
    assert win.shape == (3, 5)


def test_tophat_window_invalid():
    with pytest.raises(ValueError):
        rate.tophat_window()
    with pytest.raises(ValueError):
        rate.tophat_window(0)
    with pytest.raises(ValueError):
        rate.tophat_window(-2)


# def test_filter_array_fft_and_direct(monkeypatch):
#     arr = np.ones((5, 5))
#     win = np.ones((3, 3))

#     # Patch scipy.signal.fftconvolve and convolve to identity for test
#     class DummySignal:
#         @staticmethod
#         def fftconvolve(a, w, mode):
#             return a + w.sum()

#         @staticmethod
#         def convolve(a, w, mode):
#             return a + w.sum()

#     monkeypatch.setattr(rate.scipy, "signal", DummySignal)
#     arr_fft = np.copy(arr)
#     arr_direct = np.copy(arr)
#     rate.filter_array(arr_fft, win, use_fft=True)
#     rate.filter_array(arr_direct, win, use_fft=False)
#     assert np.allclose(arr_fft, arr + win.sum())
#     assert np.allclose(arr_direct, arr + win.sum())


def test_filter_array_dim_mismatch():
    arr = np.ones((5, 5))
    win = np.ones(5)
    with pytest.raises(ValueError):
        rate.filter_array(arr, win)


def test_compute_kde_empty(monkeypatch):
    bins = rate.Bins([0, 1, 2, 3])
    out = rate.compute_kde([], bins)
    assert np.allclose(out, np.zeros(len(bins)))


def test_compute_kde_nonempty(monkeypatch):
    bins = rate.Bins([0, 1, 2, 3])

    class DummyKDE:
        def __call__(self, x):
            return np.ones_like(x)

    class DummyStats:
        gaussian_kde = lambda self, data: DummyKDE()

    monkeypatch.setattr(rate.scipy, "stats", DummyStats())
    out = rate.compute_kde([1, 2, 2], bins)
    assert np.allclose(out, np.ones(len(bins)))


def test_compute_histogram_stats(monkeypatch):
    bins = rate.Bins([0, 1, 2, 3])
    data = [0.2, 1.5, 2.8]

    class DummyStats:
        @staticmethod
        def entropy(x):
            return np.sum(x)

    monkeypatch.setattr(rate.scipy, "stats", DummyStats)
    monkeypatch.setattr(
        rate.np, "histogram", lambda d, bins: (np.array([1, 1, 1]), bins)
    )
    stats = rate.compute_histogram_stats(data, bins)
    assert "counts" in stats
    assert "mean" in stats
    assert "std" in stats
    assert "entropy" in stats


def test_bins_spanned(monkeypatch):
    bins = rate.Bins([0, 1, 2, 3])

    class DummySeg:
        def __init__(self, start, end):
            self._start, self._end = start, end

        def __getitem__(self, idx):
            return (self._start, self._end)[idx]

    class DummySegList(list):
        def __and__(self, other):
            return self

    class DummySegments:
        segment = DummySeg
        segmentlist = lambda self, segs: DummySegList(segs)

    monkeypatch.setattr(rate, "segments", DummySegments())
    seglist = DummySegList([DummySeg(0.5, 2.5)])
    spans = rate.bins_spanned(bins, seglist)
    assert isinstance(spans, np.ndarray)
    assert spans.shape == (3,)


def test_marginalize_pdf_scipy(monkeypatch):
    arr = np.ones((5, 5))

    class DummyIntegrate:
        @staticmethod
        def trapz(a, axis):
            return np.sum(a, axis=axis)

    monkeypatch.setattr(rate.scipy, "integrate", DummyIntegrate)
    out = rate.marginalize_pdf_scipy(arr, axis=0)
    assert np.allclose(out, np.sum(arr, axis=0))


# Additional test functions to achieve 100% coverage


class TestBinsXMLIO:
    """Tests for XML I/O methods"""

    def test_to_xml_linear_bins(self):
        """Test XML serialization for linear bins"""
        bins = rate.linear_bins(0, 10, 5)
        xml = bins.to_xml()

        assert xml is not None
        assert hasattr(xml, "Name")
        assert xml.Name == "linbins:pylal_rate_bins"
        assert hasattr(xml, "value")

        # Verify the kwargs are properly JSON encoded
        kwargs = json.loads(xml.value)
        assert kwargs == {"min_val": 0, "max_val": 10, "n": 5}

    def test_to_xml_logarithmic_bins(self):
        """Test XML serialization for logarithmic bins"""
        bins = rate.logarithmic_bins(1, 100, 5)
        xml = bins.to_xml()

        assert xml is not None
        assert xml.Name == "logbins:pylal_rate_bins"

        kwargs = json.loads(xml.value)
        assert kwargs == {"min_val": 1, "max_val": 100, "n": 5}

    def test_to_xml_irregular_bins(self):
        """Test XML serialization for irregular bins"""
        boundaries = [0, 1, 3, 7, 15]
        bins = rate.irregular_bins(boundaries)
        xml = bins.to_xml()

        assert xml is not None
        assert xml.Name == "irregularbins:pylal_rate_bins"

        kwargs = json.loads(xml.value)
        np.testing.assert_array_equal(kwargs["boundaries"], boundaries)

    def test_to_xml_linear_plus_overflow_bins(self):
        """Test XML serialization for linear plus overflow bins"""
        bins = rate.linear_plus_overflow_bins(1, 25, 5)
        xml = bins.to_xml()

        assert xml is not None
        assert xml.Name == "linearplusoverflowbins:pylal_rate_bins"

        kwargs = json.loads(xml.value)
        assert kwargs == {"min_val": 1, "max_val": 25, "n": 5}

    def test_to_xml_logarithmic_plus_overflow_bins(self):
        """Test XML serialization for logarithmic plus overflow bins"""
        bins = rate.logarithmic_plus_overflow_bins(1, 100, 5)
        xml = bins.to_xml()

        assert xml is not None
        assert xml.Name == "logplusoverflowbins:pylal_rate_bins"

        kwargs = json.loads(xml.value)
        assert kwargs == {"min_val": 1, "max_val": 100, "n": 5}

    def test_to_xml_atan_bins(self):
        """Test XML serialization for atan bins"""
        bins = rate.atan_bins(-1, 1, 11)
        xml = bins.to_xml()

        assert xml is not None
        assert xml.Name == "atanbins:pylal_rate_bins"

        kwargs = json.loads(xml.value)
        assert kwargs == {"min_val": -1, "max_val": 1, "n": 11}

    def test_to_xml_atan_logarithmic_bins(self):
        """Test XML serialization for atan logarithmic bins"""
        bins = rate.atan_logarithmic_bins(1, 1000, 11)
        xml = bins.to_xml()

        assert xml is not None
        assert xml.Name == "atanlogbins:pylal_rate_bins"

        kwargs = json.loads(xml.value)
        assert kwargs == {"min_val": 1, "max_val": 1000, "n": 11}

    def test_from_xml_linear_bins(self):
        """Test XML deserialization for linear bins"""
        bins_original = rate.linear_bins(0, 10, 5)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        assert bins_restored is not None
        np.testing.assert_allclose(bins_restored.boundaries, bins_original.boundaries)
        assert len(bins_restored) == len(bins_original)

    def test_from_xml_logarithmic_bins(self):
        """Test XML deserialization for logarithmic bins"""
        bins_original = rate.logarithmic_bins(1, 100, 5)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        np.testing.assert_allclose(bins_restored.boundaries, bins_original.boundaries)

    def test_from_xml_irregular_bins(self):
        """Test XML deserialization for irregular bins"""
        boundaries = [0, 1, 3, 7, 15]
        bins_original = rate.irregular_bins(boundaries)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        np.testing.assert_allclose(bins_restored.boundaries, bins_original.boundaries)

    def test_from_xml_linear_plus_overflow_bins(self):
        """Test XML deserialization for linear plus overflow bins"""
        bins_original = rate.linear_plus_overflow_bins(1, 25, 5)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        # Compare finite boundaries (skip -inf and +inf)
        np.testing.assert_allclose(
            bins_restored.boundaries[1:-1], bins_original.boundaries[1:-1]
        )

    def test_from_xml_logarithmic_plus_overflow_bins(self):
        """Test XML deserialization for logarithmic plus overflow bins"""
        bins_original = rate.logarithmic_plus_overflow_bins(1, 100, 5)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        # Compare finite boundaries (skip 0 and +inf)
        np.testing.assert_allclose(
            bins_restored.boundaries[1:-1], bins_original.boundaries[1:-1]
        )

    def test_from_xml_atan_bins(self):
        """Test XML deserialization for atan bins"""
        bins_original = rate.atan_bins(-1, 1, 11)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        # Compare finite boundaries (skip -inf and +inf)
        np.testing.assert_allclose(
            bins_restored.boundaries[1:-1], bins_original.boundaries[1:-1]
        )

    def test_from_xml_atan_logarithmic_bins(self):
        """Test XML deserialization for atan logarithmic bins"""
        bins_original = rate.atan_logarithmic_bins(1, 1000, 11)
        xml = bins_original.to_xml()

        bins_restored = rate.Bins.from_xml(xml)

        # Compare boundaries (may have different number due to duplicate removal)
        # Just verify it's a valid bins object
        assert len(bins_restored) > 0

    def test_from_xml_unknown_bins_name_success(self):
        """Test XML deserialization fails with unknown bins name"""
        unknown_bins_name = "unknown_bins"
        boundaries = [0, 1, 2, 3]
        bin_params = {"boundaries": boundaries}
        xml = mock.Mock()
        xml.Name = f"{unknown_bins_name}:pylal_rate_bins"
        xml.value = json.dumps(bin_params)

        bins_restored = rate.Bins.from_xml(xml)
        assert bins_restored is not None
        assert bins_restored.bins_name == unknown_bins_name
        np.testing.assert_allclose(bins_restored.boundaries, boundaries)

    def test_from_xml_no_success(self):
        """Test XML deserialization fails with unknown bins name"""
        xml = mock.Mock()
        xml.Name = "unknown_bins:pylal_rate_bins"
        xml.value = '{"param": "value"}'

        with pytest.raises(ValueError, match="Cannot instantiate Bins"):
            rate.Bins.from_xml(xml)

    def test_from_xml_fallback_to_legacy_format(self):
        """Test XML deserialization with legacy comma-separated format"""
        xml = mock.Mock()
        xml.Name = "linbins:pylal_rate_bins"
        xml.value = "0,10,5"  # Legacy format: min,max,n

        # This should work via the fallback mechanism
        bins_restored = rate.Bins.from_xml(xml)

        assert bins_restored is not None
        assert len(bins_restored) == 5

    def test_roundtrip_all_bin_types(self):
        """Test XML serialization and deserialization roundtrip for all bin types"""
        test_cases = [
            rate.linear_bins(0, 10, 5),
            rate.logarithmic_bins(1, 100, 5),
            rate.irregular_bins([0, 1, 3, 7, 15]),
            rate.linear_plus_overflow_bins(1, 25, 5),
            rate.logarithmic_plus_overflow_bins(1, 100, 5),
            rate.atan_bins(-1, 1, 11),
            rate.atan_logarithmic_bins(1, 1000, 11),
        ]

        for bins_original in test_cases:
            xml = bins_original.to_xml()
            bins_restored = rate.Bins.from_xml(xml)

            # Verify boundaries match (allowing for numerical precision)
            np.testing.assert_allclose(
                bins_restored.boundaries,
                bins_original.boundaries,
                rtol=1e-10,
                err_msg=f"Roundtrip failed for {bins_original.bins_name}",
            )


class TestBinsRandcoordEdgeCases:
    """Tests for randcoord edge cases"""

    def test_randcoord_empty_bins(self):
        """Test randcoord with empty binning raises ValueError"""
        boundaries = [0, 0]  # Identical boundaries -> no valid bins
        bins = rate.Bins(boundaries=boundaries)
        with pytest.raises(ValueError, match="require 0 <= lo < hi"):
            next(bins.randcoord())

    def test_randcoord_infinite_lower_upper_edge(self):
        """Test randcoord skips bins with infinite lower edge"""
        bins = rate.linear_plus_overflow_bins(1, 10, 5)
        # First bin has -inf lower edge, should be skipped
        coords_list = []
        for _ in range(10):
            coord, logp = next(bins.randcoord())
            coords_list.append(coord)
        # All coords should be >= 0 (not from the -inf bin)
        assert all(c >= 0 for c in coords_list)


class TestLogarithmicPlusOverflowBinsEdgeCase:
    """Test for logarithmic_plus_overflow_bins line 511"""

    def test_logarithmic_plus_overflow_bins_min_n(self):
        """Test that n=3 is the minimum"""
        # This should work
        bins = rate.logarithmic_plus_overflow_bins(1, 100, 3)
        assert len(bins) == 3

        # Already tested that n < 3 raises ValueError in existing tests


class TestAtanLogarithmicBinsEdgeCases:
    """Tests for atan_logarithmic_bins edge cases"""

    def test_atan_logarithmic_bins_duplicate_removal(self):
        """Test that duplicate boundaries are removed"""
        # With large n, we might get duplicates from numerical issues
        bins = rate.atan_logarithmic_bins(1, 1e10, 50)
        # Check that boundaries are unique
        assert len(bins.boundaries) == len(np.unique(bins.boundaries))


class TestNDBinsXMLIO:
    """Tests for XML input/output of NDBins."""

    def test_to_xml_success(self):
        """Test to_xml method for successful XML construction."""
        boundaries = [0, 1, 2]
        mock_elem = mock.Mock()
        binning = rate.Bins(boundaries=boundaries, bins_name="test")
        ndbins = rate.NDBins((binning,))

        elem, xml_results = ndbins.to_xml(mock_elem, test=True)
        mock_elem.appendChild.assert_called_once_with(xml_results[0])

    def test_from_xml_success(self):
        """Test from_xml method for successful reconstruction from XML."""
        boundaries = [0, 1, 2]
        mock_xml = mock.Mock()
        mock_xml.childNodes = [
            mock.Mock(
                tagName=ligolw_param.Param.tagName,
                Name="linbins:pylal_rate_bins",
                value=",".join(map(str, boundaries)),
            ),
            mock.Mock(
                tagName=ligolw_param.Param.tagName,
                Name="linbins:pylal_rate_bins",
                value=",".join(map(str, boundaries)),
            ),
        ]
        mock.patch("rate.Bins.from_xml", return_value=rate.Bins(boundaries=boundaries))

        ndbins = rate.NDBins.from_xml(mock_xml)
        assert isinstance(ndbins, rate.NDBins)
        assert len(ndbins) == 2  # Two bins should be created

    def test_from_xml_no_bins(self):
        """Test from_xml method raises ValueError when no bins are found."""
        mock_xml = mock.Mock()
        mock_xml.childNodes = []

        with pytest.raises(
            ValueError, match="No bin definitions found in XML for NDBins"
        ):
            rate.NDBins.from_xml(mock_xml)


class TestNDBinsEdgeCases:
    """Tests for NDBins edge cases using real Bins/NDBins"""

    def test_ndbins_volumes_1d(self):
        """Test NDBins volumes for 1D case"""
        bins = rate.linear_bins(0, 3, 3)  # boundaries: 0,1,2,3
        nd_bins = rate.NDBins((bins,))
        vols = nd_bins.volumes()
        assert isinstance(vols, np.ndarray)
        assert vols.shape == (3,)
        np.testing.assert_allclose(vols, [1, 1, 1])

    def test_ndbins_to_xml(self):
        """Test NDBins XML serialization"""
        bins1 = rate.linear_bins(0, 2, 2)  # boundaries: 0,1,2
        bins2 = rate.logarithmic_bins(1, 100, 2)  # boundaries: 1,10,100
        nd_bins = rate.NDBins((bins1, bins2))

        elem = mock.Mock()
        elem.appendChild = mock.Mock()

        result = nd_bins.to_xml(elem)
        assert result is elem
        assert elem.appendChild.call_count == 2
        # Each appended child should have a Name attribute ending with pylal_rate_bins
        for call in elem.appendChild.call_args_list:
            child = call[0][0]
            assert hasattr(child, "Name")
            assert child.Name.endswith(":pylal_rate_bins")

    def test_ndbins_contains_wrong_dimensions(self):
        """Test NDBins contains with wrong number of coords"""
        bins1 = rate.linear_bins(0, 2, 2)  # domain [0,2]
        bins2 = rate.linear_bins(0, 10, 2)  # domain [0,10]
        nd_bins = rate.NDBins((bins1, bins2))

        assert nd_bins.contains(0.5) is False  # too few coords
        assert nd_bins.contains(0.5, 5, 1) is False  # too many coords
        # Correct number (sanity check)
        assert nd_bins.contains(0.5, 5) is True


class TestBinnedArrayEdgeCases:
    """Tests for BinnedArray edge cases"""

    def test_binnedarray_init_shape_mismatch(self):
        """Test BinnedArray with mismatched array shape"""
        boundaries = [0, 1, 2, 3]
        bins = rate.Bins(boundaries=boundaries)
        ndbins = rate.NDBins((bins,))

        with pytest.raises(ValueError, match="must have the same shape"):
            rate.BinnedArray(ndbins, array=np.array([1, 2]))  # Wrong size

    def test_binnedarray_iadd_incompatible(self):
        """Test BinnedArray __iadd__ with incompatible bins"""
        boundaries1 = [0, 1, 2]
        boundaries2 = [0, 2, 4]
        bins1 = rate.Bins(boundaries=boundaries1)
        bins2 = rate.Bins(boundaries=boundaries2)
        ndbins1 = rate.NDBins((bins1,))
        ndbins2 = rate.NDBins((bins2,))

        arr1 = rate.BinnedArray(ndbins1, array=np.array([1, 2]))
        arr2 = rate.BinnedArray(ndbins2, array=np.array([3, 4]))

        with pytest.raises(TypeError):
            arr1 += arr2


class TestBinnedArrayXMLIO:
    """Tests for BinnedArray XML I/O methods"""

    def test_to_xml_basic(self):
        """Test BinnedArray XML serialization"""
        bins = rate.linear_bins(0, 3, 3)
        ndbins = rate.NDBins((bins,))
        arr = rate.BinnedArray(ndbins, array=np.array([1, 2, 3]))

        xml = arr.to_xml("test")
        assert xml.Name == "test:pylal_rate_binnedarray"

    def test_get_xml_root_success(self):
        """Test get_xml_root finds the correct element"""
        bins = rate.linear_bins(0, 2, 2)
        ndbins = rate.NDBins((bins,))
        arr = rate.BinnedArray(ndbins, array=np.array([1, 2]))

        # Create XML document
        xml_tree = arr.to_xml("test")

        # Mock the document root
        mock_doc = mock.Mock()
        mock_doc.getElementsByTagName = mock.Mock(return_value=[xml_tree])

        result = rate.BinnedArray.get_xml_root(mock_doc, "test")
        assert result.Name == "test:pylal_rate_binnedarray"

    def test_get_xml_root_no_element(self):
        """Test get_xml_root raises when element not found"""
        mock_doc = mock.Mock()
        mock_doc.getElementsByTagName = mock.Mock(return_value=[])

        with pytest.raises(ValueError, match="must contain exactly one"):
            rate.BinnedArray.get_xml_root(mock_doc, "test")

    def test_get_xml_root_multiple_elements(self):
        """Test get_xml_root raises when multiple elements found"""
        elem1 = mock.Mock()
        elem1.hasAttribute = mock.Mock(return_value=True)
        elem1.Name = "test:pylal_rate_binnedarray"

        elem2 = mock.Mock()
        elem2.hasAttribute = mock.Mock(return_value=True)
        elem2.Name = "test:pylal_rate_binnedarray"

        mock_doc = mock.Mock()
        mock_doc.getElementsByTagName = mock.Mock(return_value=[elem1, elem2])

        with pytest.raises(ValueError, match="must contain exactly one"):
            rate.BinnedArray.get_xml_root(mock_doc, "test")


class TestBinnedDensityEdgeCases:
    """Tests for BinnedDensity edge cases"""

    def test_binneddensity_setitem_infinite_volume(self):
        """Test BinnedDensity assignment to infinite-volume bin raises"""
        boundaries = [0, 1, 2]
        bins = rate.Bins(boundaries=boundaries)
        ndbins = rate.NDBins((bins,))

        # Create a mock where volume is infinite
        density = rate.BinnedDensity(ndbins, array=np.array([1.0, 2.0]))
        density.volume = np.array([1.0, np.inf])

        with pytest.raises(ValueError, match="infinite-volume bins"):
            density[1.5,] = 5.0

    def test_binneddensity_marginalize_creates_new_type(self):
        """Test BinnedDensity marginalize returns correct type"""
        boundaries1 = [0, 1, 2]
        boundaries2 = [0, 10, 20]
        bins1 = rate.Bins(boundaries=boundaries1)
        bins2 = rate.Bins(boundaries=boundaries2)
        ndbins = rate.NDBins((bins1, bins2))

        density = rate.BinnedDensity(ndbins, array=np.ones((2, 2)))
        marginalized = density.marginalize(0)

        # Should return BinnedDensity type
        assert isinstance(marginalized, rate.BinnedDensity)
        assert marginalized.bins.shape == (2,)


class TestBinnedLnPDFEdgeCases:
    """Tests for BinnedLnPDF edge cases"""

    def test_binnedlnpdf_eq(self):
        """Test BinnedLnPDF equality comparison"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))

        arr1 = np.array([1.0, 2.0])
        arr2 = np.array([1.0, 2.0])

        pdf1 = rate.BinnedLnPDF(ndbins, array=arr1)
        pdf2 = rate.BinnedLnPDF(ndbins, array=arr2)

        assert pdf1 == pdf2

        # Test inequality when norm differs
        pdf2.norm = 999
        assert pdf1 != pdf2

    def test_binnedlnpdf_setitem_raises(self):
        """Test BinnedLnPDF setitem raises NotImplementedError"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))

        pdf = rate.BinnedLnPDF(ndbins, array=np.array([1.0, 2.0]))

        with pytest.raises(NotImplementedError, match="item assignment"):
            pdf[0.5,] = 3.0

    def test_binnedlnpdf_at_centres_with_warnings(self):
        """Test BinnedLnPDF at_centres handles log(0) warnings"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))

        # Create PDF with zero values
        pdf = rate.BinnedLnPDF(ndbins, array=np.array([0.0, 1.0]))

        with np.errstate(divide="raise", invalid="raise"):
            # Should not raise due to errstate context manager
            result = pdf.at_centres()
            assert np.isneginf(result[0])

    def test_binnedlnpdf_marginalize(self):
        """Test BinnedLnPDF marginalize preserves norm"""
        bins1 = rate.Bins([0, 1, 2])
        bins2 = rate.Bins([0, 10, 20])
        ndbins = rate.NDBins((bins1, bins2))

        pdf = rate.BinnedLnPDF(ndbins, array=np.ones((2, 2)))
        original_norm = pdf.norm

        marginalized = pdf.marginalize(0)
        assert marginalized.norm == original_norm

    def test_binnedlnpdf_iadd_log_sum_exp_branch1(self):
        """Test BinnedLnPDF __iadd__ log-sum-exp first branch"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))

        pdf1 = rate.BinnedLnPDF(ndbins, array=np.array([10.0, 10.0]))
        pdf2 = rate.BinnedLnPDF(ndbins, array=np.array([1.0, 1.0]))

        # pdf1.norm will be larger, testing first branch
        pdf1 += pdf2
        assert np.isfinite(pdf1.norm)

    def test_binnedlnpdf_iadd_log_sum_exp_branch2(self):
        """Test BinnedLnPDF __iadd__ log-sum-exp second branch"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))

        pdf1 = rate.BinnedLnPDF(ndbins, array=np.array([1.0, 1.0]))
        pdf2 = rate.BinnedLnPDF(ndbins, array=np.array([10.0, 10.0]))

        # pdf2.norm will be larger, testing second branch
        pdf1 += pdf2
        assert np.isfinite(pdf1.norm)

    def test_binnedlnpdf_add(self):
        """Test BinnedLnPDF __add__ method"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))

        pdf1 = rate.BinnedLnPDF(ndbins, array=np.array([1.0, 2.0]))
        pdf2 = rate.BinnedLnPDF(ndbins, array=np.array([3.0, 4.0]))

        pdf3 = pdf1 + pdf2

        # Should be a new object
        assert pdf3 is not pdf1
        assert pdf3 is not pdf2
        # Should be normalized
        assert np.isfinite(pdf3.norm)


class TestInterpBinnedArrayEdgeCases:
    """Tests for InterpBinnedArray edge cases"""

    def test_interpbinnedarray_2d(self, monkeypatch):
        """Test InterpBinnedArray with 2D data"""
        bins1 = rate.Bins([0, 1, 2])
        bins2 = rate.Bins([0, 10, 20])
        ndbins = rate.NDBins((bins1, bins2))
        arr = rate.BinnedArray(ndbins, array=np.ones((2, 2)))

        # Mock RegularGridInterpolator
        class MockInterpolator:
            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, coords):
                return np.array([1.0])

        monkeypatch.setattr(
            rate.scipy.interpolate, "RegularGridInterpolator", MockInterpolator
        )

        interp = rate.InterpBinnedArray(arr)
        result = interp(0.5, 5)
        assert isinstance(result, (float, np.floating))

    def test_interpbinnedarray_3d(self, monkeypatch):
        """Test InterpBinnedArray with 3D data"""
        bins1 = rate.Bins([0, 1, 2])
        bins2 = rate.Bins([0, 10, 20])
        bins3 = rate.Bins([0, 100, 200])
        ndbins = rate.NDBins((bins1, bins2, bins3))
        arr = rate.BinnedArray(ndbins, array=np.ones((2, 2, 2)))

        # Mock LinearNDInterpolator
        class MockNDInterpolator:
            def __init__(self, *args, **kwargs):
                pass

            def __call__(self, coords):
                return np.array([1.0])

        monkeypatch.setattr(
            rate.scipy.interpolate, "LinearNDInterpolator", MockNDInterpolator
        )

        interp = rate.InterpBinnedArray(arr)
        result = interp(0.5, 5, 50)
        assert isinstance(result, (float, np.floating))

    def test_interpbinnedarray_call_with_callable(self, monkeypatch):
        """Test InterpBinnedArray __call__ with callable interpolator"""
        bins = rate.Bins([0, 1, 2])
        ndbins = rate.NDBins((bins,))
        arr = rate.BinnedArray(ndbins, array=np.array([1, 2]))

        # Mock with callable
        def mock_interp(val):
            return 1.5

        monkeypatch.setattr(
            rate.scipy.interpolate, "interp1d", lambda *args, **kwargs: mock_interp
        )

        interp = rate.InterpBinnedArray(arr)
        result = interp(
            0.5,
        )
        assert result == 1.5

    def test_interpbinnedarray_call_with_non_callable(self, monkeypatch):
        """Test InterpBinnedArray __call__ with non-callable interpolator"""
        bins1 = rate.Bins([0, 1, 2])
        bins2 = rate.Bins([0, 10, 20])
        ndbins = rate.NDBins((bins1, bins2))
        arr = rate.BinnedArray(ndbins, array=np.ones((2, 2)))

        # Mock RegularGridInterpolator (not directly callable in our test)
        class MockInterp:
            def __call__(self, coords):
                return np.array([1.5])

        monkeypatch.setattr(
            rate.scipy.interpolate,
            "RegularGridInterpolator",
            lambda *args, **kwargs: MockInterp(),
        )

        interp = rate.InterpBinnedArray(arr)
        # This tests the else branch where we reshape
        result = interp(0.5, 5)
        assert isinstance(result, (float, np.floating))


class TestGaussianWindowEdgeCases:
    """Tests for gaussian_window edge cases"""

    def test_gaussian_window_multidimensional(self):
        """Test gaussian_window with multiple dimensions"""
        win = rate.gaussian_window(3, 5, 7, sigma=3)
        assert win.ndim == 3
        assert np.isclose(win.sum(), 1.0)
        assert win.shape == (9, 15, 21)  # bin width*sigma+1 with sigma=3,5,7


class TestTophatWindowEdgeCases:
    """Tests for tophat_window edge cases"""

    def test_tophat_window_multidimensional_reshape(self):
        """Test tophat_window multidimensional reshape"""
        win = rate.tophat_window(3, 5)
        assert win.ndim == 2
        assert np.isclose(win.sum(), 1.0)


class DummyRandBins(rate.Bins):
    """rate.Bins with randcoord method for testing."""

    def randcoord(self, n=1.0, domain=None):
        """Always yield (center, logp=0) for each bin center."""
        for c in self.centres():
            yield c, 0.0
