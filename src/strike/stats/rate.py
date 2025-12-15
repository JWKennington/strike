"""
Modern rate analysis module using SciPy and NumPy for binning and density analysis.
Rewritten to leverage SciPy's statistical and signal processing capabilities.
"""

# Copyright (C) 2006--2021  Kipp Cannon
# Copyright (C) 2025  Leo Tsukada

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import reduce
from types import MethodType
from typing import Any, Dict, List, Optional, Union

import igwn_segments as segments
import numpy as np
import scipy.integrate
import scipy.interpolate
import scipy.signal
import scipy.stats
from igwn_ligolw import array as ligolw_array
from igwn_ligolw import ligolw
from igwn_ligolw import param as ligolw_param
from lal import iterutils
from scipy.signal import signaltools

# from igwn_ligolw import types as ligolw_types

try:
    from fpconst import NegInf
except ImportError:
    PosInf = float("+inf")
    NegInf = float("-inf")


# =============================================================================
#                                     Bins
# =============================================================================


@dataclass
class Bins:
    """Simplified bins using NumPy backend with XML I/O support.

    This class provides a flexible binning system that stores bin boundaries directly
    as a NumPy array. It supports different bin types (linear, logarithmic, irregular)
    created via factory functions, with XML serialization capabilities for persistence.

    Parameters
    ----------
    boundaries : array_like
        Bin edge values. Must be a 1D array-like with at least 2 elements.
    bin_params : dict, optional
        Parameters used to create the bins, stored for serialization purposes.
        Defaults to {"boundaries": list(boundaries)} if not provided.
    bins_name : str, optional
        Name identifier for the bin type (e.g., "linbins", "logbins", "irregularbins").
        Used for XML serialization to determine which factory function created the bins.

    Attributes
    ----------
    boundaries : np.ndarray
        1D array of bin boundaries
    bin_params : dict
        Dictionary storing bin creation parameters for reconstruction
    bins_name : str or None
        Identifier for the binning type used in XML serialization

    Methods
    -------
    __len__()
        Returns the number of bins (len(boundaries) - 1)
    __getitem__(x)
        Returns bin index for given value x using binary search
    lower()
        Returns array of lower bin boundaries
    upper()
        Returns array of upper bin boundaries
    centres()
        Returns array of bin center values
    randcoord(n=1.0, domain=None)
        Generator yielding random coordinates from binned distribution with
        power-law sampling
    to_xml()
        Serialize bins to XML format
    from_xml(xml)
        Deserialize bins from XML format

    Examples
    --------
    >>> # Direct construction with boundaries
    >>> bins = Bins(boundaries=[0, 2, 4, 6, 8, 10])
    >>> len(bins)
    5
    >>> bins[5.5]  # Get bin index for value 5.5
    2

    >>> # Typically created via factory functions
    >>> bins = linear_bins(0, 10, 5)
    >>> bins.bins_name
    'linbins'
    >>> bins.bin_params
    {'min_val': 0, 'max_val': 10, 'n': 5}
    """

    boundaries: Union[List, np.ndarray]  # Store a list of bin boundaries
    bin_params: Optional[Dict[str, Any]] = (
        None  # Store arguments passed to factory functions
    )
    bins_name: Optional[str] = None  # e.g., "linbins", "logbins", etc.

    def __post_init__(self):
        self.boundaries = np.asarray(self.boundaries)
        if self.boundaries.ndim != 1:
            raise ValueError("boundaries must be a 1D array-like")
        elif self.boundaries.size < 2:
            raise ValueError("boundaries must have at least two elements")
        if self.bin_params is None:
            self.bin_params = {"boundaries": list(map(float, self.boundaries))}

    def __len__(self):
        return len(self.boundaries) - 1

    def __eq__(self, other):
        return (
            isinstance(other, Bins)
            and np.array_equal(self.boundaries, other.boundaries)
            and self.bins_name == other.bins_name
            and self.bin_params == other.bin_params
        )

    def __getitem__(self, x):
        if isinstance(x, slice):
            if x.step is not None and x.step != 1:
                raise NotImplementedError("step not supported: %s" % repr(x))
            return slice(
                self[x.start] if x.start is not None else 0,
                self[x.stop] + 1 if x.stop is not None else len(self),
            )
        elif self.boundaries[0] <= x < self.boundaries[-1]:
            return np.searchsorted(self.boundaries, x, side="right") - 1
        elif x == self.boundaries[-1]:
            # special "measure zero" corner case
            return len(self.boundaries) - 2
        raise IndexError(
            f"Value {x} is out of bounds for binning with boundaries {self.boundaries}"
        )

    def lower(self):
        return self.boundaries[:-1]

    def upper(self):
        return self.boundaries[1:]

    def centres(self):
        return (self.boundaries[:-1] + self.boundaries[1:]) / 2

    def randcoord(self, n=1.0, domain=None):
        """Generate random coordinates from binned distribution with power-law sampling.
        This method samples random coordinates from the binned distribution using
        SciPy's uniform distribution with correct power-law bin selection. For each
        sample, it returns both the coordinate value and the adjusted log probability.
        Parameters
        ----------
        n : float, optional
            power-law index used for weight of the bin sampling.
        domain : slice, optional
            Domain slice to constrain sampling range, by default slice(None, None).
            Only start and stop are supported; step raises NotImplementedError.
        Yields
        ------
        tuple of (float, float)
            Each yielded tuple contains:
            - coordinate: Random coordinate value within the selected bin
            - log_probability: Adjusted log probability (ln_Pi - ln_dx)
        Raises
        ------
        ValueError
            If the binning is empty (length < 1)
        NotImplementedError
            If domain.step is not None
        Notes
        -----
        The method applies domain constraints to bin boundaries and uses uniform
        sampling within each selected bin. The log probability is adjusted by
        subtracting the log bin width (ln_dx) as per the original implementation.
        """
        if len(self) < 1:
            raise ValueError("empty binning")
        # Handle None default
        if domain is None:
            domain = slice(None, None)
        if domain.step is not None:
            raise NotImplementedError("step not supported")
        # Apply domain constraints
        if domain.start is None:
            low_cut = NegInf
        else:
            low_cut = domain.start
        if domain.stop is None:
            high_cut = PosInf
        else:
            high_cut = domain.stop

        # Get valid bins
        lower, upper = self.lower(), self.upper()
        lo, hi, _ = self[domain].indices(len(lower))

        lower_slice = np.maximum(lower[lo:hi], low_cut)
        upper_slice = np.minimum(upper[lo:hi], high_cut)

        # Adjust lo and hi to skip bins with infinite width
        ln_dx_slice = np.log(upper_slice - lower_slice)
        if np.isinf(ln_dx_slice[0]):
            lo += 1
        if np.isinf(ln_dx_slice[-1]):
            hi -= 1

        # Calculate slices with the indices adjusted for a corner cas
        lower_slice = tuple(np.maximum(lower[lo:hi], low_cut))
        upper_slice = tuple(np.minimum(upper[lo:hi], high_cut))
        ln_dx_slice = tuple(
            np.log(up - low) for up, low in zip(upper_slice, lower_slice)
        )

        # Sample uniform coordinate within the selected bin
        uniform_draw = scipy.stats.uniform.rvs

        # generate samples
        for selected_idx, ln_Pi in iterutils.randindex(lo, hi, n=n):
            yield uniform_draw(
                loc=lower_slice[selected_idx - lo],
                scale=upper_slice[selected_idx - lo] - lower_slice[selected_idx - lo],
            ), ln_Pi - ln_dx_slice[selected_idx - lo]

    #
    # XML I/O related methods and data
    # FIXME : this is temporary and should be removed once we fully switch to
    # hdf5 I/O
    #

    @staticmethod
    def xml_bins_name_enc(name, suffix="pylal_rate_bins"):
        """
        For internal use by XML I/O code.  Subclasses should not
        override this method.
        """
        return "%s:%s" % (name, suffix)

    @staticmethod
    def xml_bins_name_dec(name, suffix="pylal_rate_bins"):
        """
        For internal use by XML I/O code.  Subclasses should not
        override this method.
        """
        name = name.rsplit(":", 1)
        if name[-1] != suffix:
            raise ValueError(name)
        return name[0]

    @classmethod
    def xml_bins_check(cls, elem, name):
        """
        For internal use by XML I/O code.  Subclasses should not
        override this method.
        """
        return (
            elem.tagName == ligolw.Param.tagName
            and elem.hasAttribute("Name")
            and name == cls.xml_bins_name_dec(elem.Name)
        )

    def to_xml(self):
        """Construct XML representation of the Bins instance."""

        # Create parameter string based on bin type
        param_str = json.dumps(self.bin_params)
        # Create XML parameter element
        name = self.xml_bins_name_enc(f"{self.bins_name}")
        return ligolw_param.Param.from_pyvalue(name, param_str)

    @classmethod
    def from_xml(cls, xml):
        """Reconstruct Bins from XML parameter element."""
        bins_name = cls.xml_bins_name_dec(xml.Name)
        param_str = xml.value.replace("\\", "").replace('\\"', '"')
        try:
            bin_params = json.loads(param_str)
            if bins_name in bins_name_map:
                return bins_name_map[bins_name](**bin_params)
            elif "boundaries" in bin_params:
                return Bins(
                    boundaries=bin_params["boundaries"],
                    bins_name=bins_name,
                    bin_params=bin_params,
                )
            else:
                raise ValueError(
                    f"Cannot instantiate Bins: bins_name ({bins_name}) not\
                    registered in bins_name_map dictionary nor 'boundaries' in\
                    bin_params ({bin_params})"
                )
        except json.JSONDecodeError:
            # Fallback for older format: comma-separated values
            args = map(float, param_str.split(","))
            return bins_name_map[bins_name](*args)

    #
    # HDF5 I/O related methods
    #

    # def to_hdf5(self, group, name="bins"):
    #     """Save bins to HDF5 group."""
    #     bins_group = group.create_group(name)

    #     # Save metadata as attributes
    #     if self.bin_type:
    #         bins_group.attrs["bin_type"] = self.bin_type
    #     if self.bin_params:
    #         bins_group.attrs["bin_params"] = json.dumps(self.bin_params)

    #     return bins_group

    # @classmethod
    # def from_hdf5(cls, group):
    #     """Load bins from HDF5 group."""
    #     bin_type = group.attrs.get("bin_type", None)
    #     if isinstance(bin_type, bytes):
    #         bin_type = bin_type.decode("utf-8")

    #     bin_params = group.attrs.get("bin_params", "{}")
    #     if isinstance(bin_params, bytes):
    #         bin_params = bin_params.decode("utf-8")
    #     bin_params = json.loads(bin_params)

    #     return cls(bin_type=bin_type, bin_params=bin_params)


# =============================================================================
#                        Factory functions using NumPy/SciPy
# =============================================================================


def irregular_bins(boundaries):
    """
    Create bins with irregular spacing from provided boundaries.

    Parameters
    ----------
    boundaries : array_like
        The bin boundaries. Must be monotonically increasing and contain
        at least 2 values.

    Returns
    -------
    Bins
        A Bins object containing the irregular bin boundaries.

    Raises
    ------
    ValueError
        If boundaries has fewer than 2 elements or is not monotonic.

    Example
    -------
    >>> bins = irregular_bins([0, 1, 3, 7, 15])
    >>> # Creates 4 bins: [0,1], [1,3], [3,7], [7,15]
    """
    boundaries = np.asarray(boundaries)
    if len(boundaries) < 2:
        raise ValueError("Need at least 2 boundaries")
    if not np.all(boundaries[:-1] <= boundaries[1:]):
        raise ValueError("Boundaries must be monotonic")

    bins = Bins(
        boundaries=list(boundaries),
        bins_name=bins_name_map_rev["irregular_bins"],
        bin_params={"boundaries": list(map(float, boundaries))},
    )
    return bins


def linear_bins(min_val, max_val, n):
    """
    Create linearly spaced bins between minimum and maximum values.

    Args:
        min_val (float): The minimum value for the bin range.
        max_val (float): The maximum value for the bin range.
        n (int): The number of bins to create.

    Returns:
        Bins: A Bins object containing n+1 boundaries that define n linearly spaced bins
              from min_val to max_val.

    Example:
        >>> bins = linear_bins(0, 10, 5)
        >>> # Creates 5 bins with boundaries at [0, 2, 4, 6, 8, 10]
    """
    boundaries = np.linspace(min_val, max_val, int(n + 1))
    bins = Bins(
        boundaries,
        bins_name=bins_name_map_rev["linear_bins"],
        bin_params={"min_val": min_val, "max_val": max_val, "n": int(n)},
    )
    return bins


def linear_plus_overflow_bins(min_val, max_val, n):
    """
    Create linearly-spaced bins with overflow bins at the boundaries.

    There are n-2 bins of equal size between min_val and max_val.
    Bin 1 starts on the lower bound and bin n-2 ends on the upper bound.
    Bins 0 and n-1 are overflow bins extending from -infinity to the lower
    bound and from the upper bound to +infinity respectively.

    Parameters
    ----------
    min_val : float
        The lower bound for the finite bins
    max_val : float
        The upper bound for the finite bins
    n : int
        Total number of bins (must be >= 3)

    Returns
    -------
    Bins
        A Bins object with overflow bins at the boundaries

    Raises
    ------
    ValueError
        If n < 3

    Example
    -------
    >>> bins = linear_plus_overflow_bins(1.0, 25.0, 5)
    >>> bins.centres()  # [-inf, 5., 13., 21., inf]
    >>> bins.lower()    # [-inf, 1., 9., 17., 25.]
    >>> bins.upper()    # [1., 9., 17., 25., inf]
    >>> bins[0]         # 0 (underflow bin)
    >>> bins[1]         # 1 (first finite bin)
    >>> bins[100]       # 4 (overflow bin)
    """
    if n < 3:
        raise ValueError("n must be >= 3")

    # Create boundaries: [-inf, min_val, ..., max_val, +inf]
    finite_boundaries = np.linspace(
        min_val, max_val, int(n - 1)
    )  # n-1 boundaries for n-2 finite bins
    boundaries = np.concatenate(
        [
            [NegInf],  # Start with -infinity
            finite_boundaries,  # Finite bin boundaries
            [PosInf],  # End with +infinity
        ]
    )

    bins = Bins(
        boundaries,
        bins_name=bins_name_map_rev["linear_plus_overflow_bins"],
        bin_params={"min_val": min_val, "max_val": max_val, "n": int(n)},
    )
    return bins


def logarithmic_bins(min_val, max_val, n):
    """
    Create logarithmically spaced bins.

    Parameters
    ----------
    min_val : float
        The minimum value for the bin boundaries.
    max_val : float
        The maximum value for the bin boundaries.
    n : int
        The number of bins to create.

    Returns
    -------
    Bins
        A Bins object containing logarithmically spaced bin boundaries.

    Notes
    -----
    This function creates n+1 boundaries that are logarithmically spaced between
    min_val and max_val, resulting in n bins of equal width in log space.
    """
    if min_val <= 0 or max_val <= 0:
        raise ValueError("min_val and max_val must be positive for logarithmic bins")
    if max_val <= min_val:
        raise ValueError("max_val must be greater than min_val")
    boundaries = np.logspace(np.log10(min_val), np.log10(max_val), int(n + 1))
    bins = Bins(
        boundaries,
        bins_name=bins_name_map_rev["logarithmic_bins"],
        bin_params={"min_val": min_val, "max_val": max_val, "n": int(n)},
    )

    # Override centres() to return geometric means (midpoints in log domain)
    def _log_midpoint_centres(self):
        lower = self.lower()
        upper = self.upper()
        return np.sqrt(lower * upper)  # equivalent to exp((ln l + ln u)/2)

    bins.centres = MethodType(_log_midpoint_centres, bins)
    return bins


def logarithmic_plus_overflow_bins(min_val, max_val, n):
    """
    Create logarithmically-spaced bins with overflow bins at the boundaries.

    There are n-2 bins each of whose upper and lower bounds differ by the same
    factor. Bin 1 starts on the lower bound, and bin n-2 ends on the upper bound
    inclusively. Bins 0 and n-1 are overflow bins extending from 0 to the lower
    bound and from the upper bound to +infinity respectively.

    Parameters
    ----------
    min_val : float
        The lower bound for the finite logarithmic bins (must be > 0)
    max_val : float
        The upper bound for the finite logarithmic bins (must be > min_val)
    n : int
        Total number of bins (must be >= 3)

    Returns
    -------
    Bins
        A Bins object with logarithmic overflow bins at the boundaries

    Raises
    ------
    ValueError
        If n < 3 or if min_val/max_val <= 0

    Example
    -------
    >>> bins = logarithmic_plus_overflow_bins(1.0, 25.0, 5)
    >>> bins.lower()    # [0., 1., 2.92401774, 8.54987973, 25.]
    >>> bins.upper()    # [1., 2.92401774, 8.54987973, 25., inf]
    >>> bins.centres()  # [0., 1.70997595, 5., 14.62008869, inf]
    >>> bins[0]         # 0 (underflow bin from 0 to 1)
    >>> bins[1]         # 1 (first logarithmic bin)
    >>> bins[100]       # 4 (overflow bin)
    """
    if n < 3:
        raise ValueError("n must be >= 3")

    # Reuse logarithmic_bins to generate the finite (n-2) logarithmic bins
    finite_log_bins = logarithmic_bins(min_val, max_val, n - 2)

    # Prepend underflow (0) and append overflow (+inf)
    boundaries = np.concatenate(
        [
            [0.0],
            finite_log_bins.boundaries,
            [PosInf],
        ]
    )

    bins = Bins(
        boundaries,
        bins_name=bins_name_map_rev["logarithmic_plus_overflow_bins"],
        bin_params={"min_val": min_val, "max_val": max_val, "n": int(n)},
    )

    # Override centres() to return geometric means (midpoints in log domain)
    def _log_midpoint_centres(self):
        lower = self.lower()
        upper = self.upper()
        return np.sqrt(lower * upper)  # equivalent to exp((ln l + ln u)/2)

    bins.centres = MethodType(_log_midpoint_centres, bins)
    return bins


def atan_bins(min_val, max_val, n):
    """
    Create bins spaced uniformly in tan^-1(x).

    Provides approximately linear binning in the middle portion, with the bin
    density dropping asymptotically to 0 as x goes to +/- infinity. The min_val
    and max_val parameters set the bounds of the region of approximately
    uniformly-spaced bins. In a sense, these are where the roll-over from
    uniformly-spaced bins to asymptotically diminishing bin density occurs.

    Parameters
    ----------
    min_val : float
        Lower bound of the region of approximately uniformly-spaced bins
    max_val : float
        Upper bound of the region of approximately uniformly-spaced bins
    n : int
        Total number of bins

    Returns
    -------
    Bins
        A Bins object with arctangent-spaced bins

    Raises
    ------
    ValueError
        If max_val <= min_val or n < 1

    Example
    -------
    >>> bins = atan_bins(-1.0, 1.0, 11)
    >>> bins[float("-inf")]  # 0 (leftmost bin)
    >>> bins[0]              # 5 (middle bin)
    >>> bins[float("+inf")]  # 10 (rightmost bin)
    >>> bins.centres()       # Approximately symmetric around 0
    """
    if max_val <= min_val:
        raise ValueError("max_val must be greater than min_val")
    if n < 1:
        raise ValueError("n must be at least 1")

    # Calculate transformation parameters
    mid = (min_val + max_val) / 2.0
    scale = np.pi / float(max_val - min_val)

    # Create bin boundaries using arctangent transformation
    # Map from uniform spacing in [0, 1] to arctangent spacing
    uniform_boundaries = np.linspace(0, 1, int(n + 1))

    # Transform to arctangent domain [-π/2, +π/2] then to original coordinates
    atan_boundaries = (uniform_boundaries - 0.5) * np.pi
    boundaries = np.tan(atan_boundaries) / scale + mid

    # Handle infinite boundaries at the boundaries
    boundaries[0] = NegInf
    boundaries[-1] = PosInf

    bins = Bins(
        boundaries,
        bins_name=bins_name_map_rev["atan_bins"],
        bin_params={"min_val": min_val, "max_val": max_val, "n": int(n)},
    )

    # Override centres() to use midpoints in arctan domain

    def _atan_midpoint_centres(self, _mid=mid, _scale=scale):
        lower = self.lower()
        upper = self.upper()
        theta_lower = np.arctan((lower - _mid) * _scale)
        theta_upper = np.arctan((upper - _mid) * _scale)
        theta_mid = 0.5 * (theta_lower + theta_upper)
        return np.tan(theta_mid) / _scale + _mid

    bins.centres = MethodType(_atan_midpoint_centres, bins)
    return bins


def atan_logarithmic_bins(min_val, max_val, n):
    """
    Create bins spaced uniformly in tan^-1(ln(x)).

    Provides the same binning as ATanBins but in the logarithm of the variable.
    The min_val and max_val parameters set the bounds of the interval of
    approximately logarithmically-spaced bins. In a sense, these are where the
    roll-over from logarithmically-spaced bins to asymptotically diminishing
    bin density occurs.

    Parameters
    ----------
    min_val : float
        Lower bound for the approximately logarithmically-spaced bins (must be > 0)
    max_val : float
        Upper bound for the approximately logarithmically-spaced bins (must be >
        min_val)
    n : int
        Number of bins to create

    Returns
    -------
    Bins
        A Bins object with arctangent-logarithmic spacing

    Raises
    ------
    ValueError
        If min_val or max_val <= 0, or max_val <= min_val, or n < 1

    Notes
    -----
    It is relatively easy to choose limits and a count of bins that result in
    numerical overflows and underflows when computing bin boundaries. When this
    happens, one or more bins at the ends of the binning ends up with identical
    upper and lower boundaries (either 0, or +inf), and this function behaves
    as though those bins simply don't exist. The actual number of bins can be
    less than the number requested.

    Example
    -------
    >>> bins = atan_logarithmic_bins(1.0, 1000.0, 11)
    >>> bins[0]         # 0 (leftmost bin)
    >>> bins[30]        # 5 (middle bin, approximately)
    >>> bins[float("+inf")]  # rightmost bin
    >>> # Centers span many orders of magnitude with arctangent distribution
    """
    if min_val <= 0 or max_val <= 0:
        raise ValueError("min_val and max_val must be positive")
    if max_val <= min_val:
        raise ValueError("max_val must be greater than min_val")
    if n < 1:
        raise ValueError("n must be at least 1")
    if not isinstance(n, int):
        if np.allclose(n, int(n)):
            n = int(n)
        else:
            raise ValueError("n must be an integer")

    # Calculate transformation parameters (same as original)
    mid = (np.log(min_val) + np.log(max_val)) / 2.0
    scale = np.pi / (np.log(max_val) - np.log(min_val))
    delta = 1.0 / n

    # Create boundaries in arctangent-log space
    # Map from uniform angles to arctangent domain, then to log domain, then to
    # linear domain
    angles = -np.pi / 2 + np.pi * delta * np.arange(n)
    log_boundaries = np.tan(angles) / scale + mid

    # Transform from log space to linear space, handling overflow/underflow
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        boundaries = np.exp(log_boundaries)

    # Add final boundaries: the original algorithm appends [+inf, 0] then
    # removes duplicates
    boundaries = np.concatenate([boundaries, [PosInf, 0.0]])

    # Remove consecutive duplicate boundaries (this handles numerical
    # overflow/underflow)
    # Keep only boundaries where consecutive elements differ
    keepers = boundaries[:-1] != boundaries[1:]
    clean_boundaries = boundaries[:-1][keepers]

    bins = Bins(
        clean_boundaries,
        bins_name=bins_name_map_rev["atan_logarithmic_bins"],
        bin_params={"min_val": min_val, "max_val": max_val, "n": int(n)},
    )

    # Override centres() to return midpoints in arctan-log domain
    def _atanlog_midpoint_centres(self, _mid=mid, _scale=scale):
        lower = self.lower()
        upper = self.upper()
        # Transform to log domain (handle 0 and inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_lower = np.log(lower)
            log_upper = np.log(upper)
        # Transform to arctan domain
        theta_lower = np.arctan((log_lower - _mid) * _scale)
        theta_upper = np.arctan((log_upper - _mid) * _scale)
        # Compute midpoint in arctan domain
        theta_mid = 0.5 * (theta_lower + theta_upper)
        # Transform back to log domain, then to linear domain
        log_mid = np.tan(theta_mid) / _scale + _mid
        return np.exp(log_mid)

    bins.centres = MethodType(_atanlog_midpoint_centres, bins)
    return bins


#
# Mapping of bin names to factory functions for XML I/O
# NOTE: Make sure to update bins_name_map if adding new factory functions
#

bins_name_map = {
    "linbins": linear_bins,
    "logbins": logarithmic_bins,
    "irregularbins": irregular_bins,
    "linearplusoverflowbins": linear_plus_overflow_bins,
    "logplusoverflowbins": logarithmic_plus_overflow_bins,
    "atanbins": atan_bins,
    "atanlogbins": atan_logarithmic_bins,
}

bins_name_map_rev = {
    func.__name__: xml_name for xml_name, func in bins_name_map.items()
}


class NDBins(tuple):
    """Multi-dimensional binning using NumPy meshgrid for efficiency."""

    def __init__(self, binnings):
        super().__init__()
        self._getitems = tuple(b.__getitem__ for b in binnings)
        # Pre-compute shape for efficiency
        self._shape = tuple(len(b) for b in binnings)

    def __getitem__(self, coords):
        if isinstance(coords, tuple):
            return self(*coords)
        return super().__getitem__(coords)

    def __call__(self, *coords):
        return tuple(getitem(c) for getitem, c in zip(self._getitems, coords))

    def __eq__(self, other):
        """Check equality with another NDBins object."""
        return (
            isinstance(other, NDBins)
            and len(self) == len(other)
            and all(b1 == b2 for b1, b2 in zip(self, other))
        )

    def __ne__(self, other):
        return not self.__eq__(other)

    @property
    def shape(self):
        return self._shape

    def lower(self):
        return tuple(b.lower() for b in self)

    def centres(self):
        return tuple(b.centres() for b in self)

    def upper(self):
        return tuple(b.upper() for b in self)

    def volumes(self):
        """Compute bin volumes using NumPy broadcasting."""
        ranges = tuple(u - l for u, l in zip(self.upper(), self.lower()))

        if len(ranges) == 1:
            return ranges[0]

        # Use NumPy's meshgrid for efficient volume calculation
        grids = np.meshgrid(*ranges, indexing="ij")
        return reduce(np.multiply, grids)

    def randcoord(self, ns=None, domain=None):
        """
        Generator yielding random N-dimensional coordinates using SciPy.

        Parameters
        ----------
        ns : sequence of floats, optional
            Power-law exponents for each dimension. Defaults to 1.0 for all.
        domain : sequence of slices, optional
            Domain constraints for each dimension.

        Yields
        ------
        tuple
            (coordinates, log_probability) where coordinates is a tuple of
            random values and log_probability is the combined log probability.
        """
        if ns is None:
            ns = (1.0,) * len(self)
        if domain is None:
            domain = (slice(None, None),) * len(self)

        # Create generators for each dimension
        coordgens = tuple(
            iter(binning.randcoord(n, domain=d))
            for binning, n, d in zip(self, ns, domain)
        )

        while True:
            # Get next sample from each dimension
            samples = [next(coordgen) for coordgen in coordgens]

            # Separate coordinates and log probabilities
            coords = tuple(sample[0] for sample in samples)
            log_probs = tuple(sample[1] for sample in samples)

            yield coords, sum(log_probs)

    def to_xml(self, elem, test=False):
        """
        Construct XML representation using Bins.to_xml method.
        """
        to_xml_list = []
        for binning in self:
            xml_result = binning.to_xml()
            elem.appendChild(xml_result)
            to_xml_list += [xml_result]
        if test:
            return elem, to_xml_list
        else:
            return elem

    @classmethod
    def from_xml(cls, xml):
        """
        Reconstruct NDBins from XML using Bins.from_xml().
        Collects all Param elements whose Name ends with the bins suffix.
        """
        bins_suffix = ":pylal_rate_bins"
        bin_params = [
            elem
            for elem in getattr(xml, "childNodes", [])
            if getattr(elem, "tagName", None) == ligolw_param.Param.tagName
            and elem.hasAttribute("Name")
            and elem.Name.endswith(bins_suffix)
        ]
        if not bin_params:
            raise ValueError("No bin definitions found in XML for NDBins")
        return cls(tuple(Bins.from_xml(p) for p in bin_params))

    # Additional utility methods
    def bin_centers_meshgrid(self):
        """
        Return meshgrid of bin centers using NumPy.

        Returns
        -------
        tuple of arrays
            Meshgrid arrays for each dimension's bin centers.
        """
        centers = self.centres()
        if len(centers) == 1:
            return centers[0]
        return tuple(np.meshgrid(*centers, indexing="ij"))

    def contains(self, *coords):
        """
        Check if coordinates are within the binning domain.

        Parameters
        ----------
        *coords : float
            Coordinates to check

        Returns
        -------
        bool
            True if all coordinates are within bounds
        """
        if len(coords) != len(self):
            return False

        for coord, binning in zip(coords, self):
            lower, upper = binning.lower(), binning.upper()
            if not (lower[0] <= coord <= upper[-1]):
                return False
        return True

    def clip_to_domain(self, *coords):
        """
        Clip coordinates to binning domain using NumPy.

        Parameters
        ----------
        *coords : float
            Coordinates to clip

        Returns
        -------
        tuple
            Clipped coordinates
        """
        clipped = []
        for coord, binning in zip(coords, self):
            lower, upper = binning.lower(), binning.upper()
            clipped.append(np.clip(coord, lower[0], upper[-1]))
        return tuple(clipped)

    def total_volume(self):
        """
        Compute total volume of all bins using NumPy.

        Returns
        -------
        float
            Total volume across all bins
        """
        volumes = self.volumes()
        return np.sum(volumes)

    def marginal_bins(self, keep_dims):
        """
        Create marginal binning by keeping only specified dimensions.

        Parameters
        ----------
        keep_dims : sequence of int
            Dimension indices to keep

        Returns
        -------
        NDBins
            New NDBins object with only the specified dimensions
        """
        if isinstance(keep_dims, int):
            keep_dims = [keep_dims]

        marginal_binnings = tuple(self[i] for i in keep_dims)
        return NDBins(marginal_binnings)


# =============================================================================
#                                Binned Arrays
# =============================================================================


class BinnedArray:
    """
    A multi-dimensional array with associated binning information.
    This class provides a container for numerical data organized into bins, allowing
    efficient storage and retrieval of values based on coordinate positions. The array
    values are accessed using continuous coordinates that are automatically mapped to
    the appropriate bins.
    Parameters
    ----------
    bins : Bins object
        The binning specification that defines how coordinates map to array indices.
        This determines the dimensionality and resolution of the array.
    array : array-like, optional
        Initial values for the binned array. Must have the same shape as the bins.
        If not provided, the array is initialized with zeros.
    dtype : data-type, optional
        The desired data type for the array. Default is np.float64.
    Attributes
    ----------
    bins : Bins object
        The binning specification for coordinate-to-index mapping.
    array : np.ndarray
        The underlying array storing the binned values.
    Raises
    ------
    ValueError
        If the provided array shape does not match the bins shape.
    Examples
    --------
    >>> bins = NDBins((linear_bins(-0.5, 1.5, 2), linear_bins(-0.5, 1.5, 2)))
    >>> x = BinnedArray(bins)
    >>> x[0, 0] = 1.0
    >>> x[0.5, 0.5]
    1.0
    array([[1., 0.],
           [0., 0.]])
    Notes
    -----
    - Indexing uses continuous coordinates that are mapped to bins internally.
    - The class supports standard arithmetic operations like addition.
    - The bins attribute is shared between copies for efficiency.
    """

    def __init__(self, bins, array=None, dtype=np.float64):
        self.bins = bins
        if array is None:
            self.array = np.zeros(bins.shape, dtype=dtype)
        elif array.shape != bins.shape:
            raise ValueError(
                (
                    f"bins (shape = {bins.shape}) and array (shape = {array.shape}), "
                    "if supplied, must have the same shape"
                )
            )
        else:
            self.array = np.asarray(array)

    def __getitem__(self, coords):
        return self.array[self.bins(*coords)]

    def __setitem__(self, coords, val):
        self.array[self.bins(*coords)] = val

    def __len__(self):
        return len(self.array)

    def __eq__(self, other):
        return (
            isinstance(other, BinnedArray)
            and self.bins == other.bins
            and np.array_equal(self.array, other.array)
        )

    def __iadd__(self, other):
        if self.bins != other.bins:
            raise TypeError(f"incompatible binning: {repr(other)}")
        self.array += other.array
        return self

    def __add__(self, other):
        """
        Add two BinnedArray objects together.

        Example:

        >>> x = BinnedArray(NDBins((LinearBins(-0.5, 1.5, 2), LinearBins(-0.5,
        1.5, 2))))
        >>> x[0, 0] = 0
        >>> x[0, 1] = 1
        >>> x[1, 0] = 2
        >>> x[1, 1] = 4
        >>> x.at_centres()
        array([[ 0.,  1.],
               [ 2.,  4.]])
        >>> (x + x).at_centres()
        array([[ 0.,  2.],
               [ 4.,  8.]])
        """
        result = self.copy()
        result += other
        return result

    def copy(self):
        """
        Return a copy of the BinnedArray.  The .bins attribute is
        shared with the original.
        """
        return type(self)(self.bins, self.array.copy())

    def centres(self):
        """
        Return a tuple of arrays containing the bin centres for
        each dimension.
        """
        return self.bins.centres()

    def at_centres(self):
        """
        Return an array of the BinnedArray's value evaluated at the
        bin centres.  In many cases this is simply a reference to
        the internal array object, but for subclasses that override
        item retrieval and assignment some additional work might be
        required to obtain this array.  In those cases, this method
        is a convenience wrapper to avoid coding the evaluation
        logic in the calling code.

        Because subclasses expect to be able to override this, in
        almost all cases calling code that wishes to access the
        values stored in the internal array directly should
        probably use this method to do so.

        NOTE:

        - The return value might be a newly-constructed object or a
          reference to an internal object.
        """
        return self.array

    def argmin(self):
        """
        Return the co-ordinates of the bin centre containing the
        minimum value.  Same as np.argmin(), converting the
        indexes to bin co-ordinates.
        """
        idx = np.unravel_index(self.array.argmin(), self.array.shape)
        centres = self.bins.centres()
        return tuple(c[i] for c, i in zip(centres, idx))

    def argmax(self):
        """
        Return the co-ordinates of the bin centre containing the
        maximum value.  Same as np.argmax(), converting the
        indexes to bin co-ordinates.
        """
        idx = np.unravel_index(self.array.argmax(), self.array.shape)
        centres = self.bins.centres()
        return tuple(c[i] for c, i in zip(centres, idx))

    def to_xml(self, name):
        """
        Retrun an XML document tree describing a rate.BinnedArray
        object.
        """
        elem = ligolw.LIGO_LW()
        elem.Name = "%s:pylal_rate_binnedarray" % name
        self.bins.to_xml(elem)
        elem.appendChild(ligolw_array.Array.build("array", self.array))
        return elem

    @classmethod
    def get_xml_root(cls, xml, name):
        name = "%s:pylal_rate_binnedarray" % name
        elem = [
            elem
            for elem in xml.getElementsByTagName(ligolw.LIGO_LW.tagName)
            if elem.hasAttribute("Name") and elem.Name == name
        ]
        try:
            (elem,) = elem
        except ValueError:
            raise ValueError(
                "XML tree at '%s' must contain exactly one '%s' LIGO_LW element"
                % (repr(xml), name)
            )
        return elem

    @classmethod
    def from_xml(cls, xml, name):
        """
        Search for the description of a rate.BinnedArray object
        named "name" in the XML document tree rooted at xml, and
        construct and return a new rate.BinnedArray object from the
        data contained therein.

        NOTE:  the .array attribute is a reference to the .array
        attribute of the XML element.  Changes to the contents of
        the BinnedArray object affect the XML document tree.
        """
        elem = cls.get_xml_root(xml, name)
        self = cls(
            NDBins.from_xml(elem),
            array=ligolw_array.Array.get_array(elem, "array").array,
        )
        # done
        return self


class BinnedDensity(BinnedArray):
    """
    Variant of the BinnedArray type that interprets its contents as a
    density.  When initialized, the volumes of the NDBins used to
    create the BinnedDensity are computed and stored in the .volume
    attribute.  When a value is retrieved from a bin, the value
    reported is the value stored in the bin divided by the bin's
    volume.  When a value is assigned to a bin, the value recorded is
    the assigned value multiplied by the bin's volume.  The true values
    recorded in the bins can be accessed via the .count attribute,
    which is a BinnedArray object wrapping the same array and binning.

    Because the internal array stores counts, not the densities, when
    the data in an instance of this class is processed with the
    filter_array() function the result is the density of smoothed
    counts, not the smoothed density.  This is best illustrated with an
    example.

    Example:  linear bins

    >>> # bins are 2 units, each
    >>> x = BinnedDensity(NDBins((linear_bins(0, 10, 5),)))
    >>> x.volume
    array([ 2.,  2.,  2.,  2.,  2.])
    >>> # set count at 5 to 1
    >>> x.count[5.0,] = 1
    >>> # internal array set to 1 in that bin
    >>> x.array
    array([ 0.,  0.,  1.,  0.,  0.])
    >>> # density reported is 0.5
    >>> print x[5.0,]
    0.5
    >>> # convolve counts with 3-bin top hat window
    >>> filter_array(x.array, tophat_window(3))
    array([ 0.        ,  0.33333333,  0.33333333,  0.33333333,  0.        ])
    >>> # density at 5 is now 1/6 counts / unit interval
    >>> print x[5.0,]
    0.166666666667
    >>> # total count has been preserved
    >>> print x.array.sum()
    1.0

    Example:  logarithmic bins

    >>> # bins increase in size by a factor of 2, each
    >>> x = BinnedDensity(NDBins((logarithmic_bins(1, 32, 5),)))
    >>> x.volume
    array([  1.,   2.,   4.,   8.,  16.])
    >>> # set count at 5 to 1
    >>> x.count[5.0,] = 1
    >>> # internal array set to 1 in that bin
    >>> x.array
    array([ 0.,  0.,  1.,  0.,  0.])
    >>> # density reported is 0.25
    >>> print x[5.0,]
    0.25
    >>> # convolve counts with 3-bin top hat window
    >>> filter_array(x.array, tophat_window(3))
    array([ 0.        ,  0.33333333,  0.33333333,  0.33333333,  0.        ])
    >>> # density at 5 is now 1/12 counts / unit interval
    >>> print x[5.0,]
    0.0833333333333
    >>> # density is 1/6 in bin below
    >>> print x[3,]
    0.166666666667
    >>> # and 1/24 in bin above
    >>> print x[10,]
    0.0416666666667
    >>> # total count has been preserved
    >>> print x.array.sum()
    1.0

    Explanation.  In the linear case there are five bins spanning the
    interval [0, 10], making each bin 2 "units" in size.  A single
    count is placed at 5.0, which is bin number 2.  The averaging
    filter is a top-hat window 3 bins wide.  The single count in bin
    #2, when averaged over the three bins around it, becomes an average
    of 1/3 count per bin, each of which is 2 units in size, so the
    average density is 1/6 events / unit.  The count has been spread
    out over several bins but the integral of the density, the total
    count, is unchanged.  The logarithmic case is identical but because
    the bin sizes are non-uniform, when the single count is spread
    across the three bins the density is non-uniform.  The integral is
    still preserved.

    Some binnings have infinite-sized bins.  For such bins, the counts
    may be manipulated directly, as usual, but for all finite counts a
    density of 0 will be reported for those bins (and NaN for infinite
    counts), and ValueError will be raised if an attempt is made to
    assign a density to those bins.

    NOTES:

    - While it is technically possible to modify the binning parameters
      after creating an instance of this class, the steps required to
      bring all internal data back into consistency following such a
      change are undocumented.  One should consider the metadata
      carried by these objects to be immutable.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.count = BinnedArray(self.bins, array=self.array)
        self.volume = self.bins.volumes()

    def __eq__(self, other):
        return (
            isinstance(other, BinnedDensity)
            and super().__eq__(other)
            and np.array_equal(self.volume, other.volume)
            and self.count == other.count
        )

    def __getitem__(self, coords):
        coords_idx = self.bins(*coords)
        return self.array[coords_idx] / self.volume[coords_idx]

    def __setitem__(self, coords, val):
        coords_idx = self.bins(*coords)
        vol = self.volume[coords_idx]
        if np.any(np.isinf(vol)):
            raise ValueError(
                "cannot assign density values to infinite-volume bins, "
                "try assigning a count instead"
            )
        self.array[coords_idx] = val * vol

    def at_centres(self):
        return self.array / self.volume

    def marginalize(self, dim):
        """
        Return a new BinnedDensity object containing the density
        integrated over dimension dim.

        Example:

        >>> # 5x5 mesh of bins, each with volume = 4
        >>> x = BinnedDensity(NDBins((LinearBins(0, 10, 5), LinearBins(0, 10, 5))))
        >>> # set count at 5,5 to 1
        >>> x.count[5.0, 5.0] = 1
        >>> # density in central bin is 1/4
        >>> x.at_centres()
        array([[ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ],
               [ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ],
               [ 0.  ,  0.  ,  0.25,  0.  ,  0.  ],
               [ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ],
               [ 0.  ,  0.  ,  0.  ,  0.  ,  0.  ]])
        >>> # convolve counts with 3-bin top-hat window
        >>> filter_array(x.array, tophat_window(3, 3))
        array([[ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ],
               [ 0.        ,  0.11111111,  0.11111111,  0.11111111,  0.        ],
               [ 0.        ,  0.11111111,  0.11111111,  0.11111111,  0.        ],
               [ 0.        ,  0.11111111,  0.11111111,  0.11111111,  0.        ],
               [ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ]])
        >>> # density is now 1/(4 * 9) = 1/36 in 9 central bins
        >>> x.at_centres()
        array([[ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ],
               [ 0.        ,  0.02777778,  0.02777778,  0.02777778,  0.        ],
               [ 0.        ,  0.02777778,  0.02777778,  0.02777778,  0.        ],
               [ 0.        ,  0.02777778,  0.02777778,  0.02777778,  0.        ],
               [ 0.        ,  0.        ,  0.        ,  0.        ,  0.        ]])
        >>> # densities still sum (not integrate) to 1/4
        >>> x.at_centres().sum()
        0.25
        >>> # integrate over dimension 1
        >>> x = x.marginalize(1)
        >>> # bin volumes are now 2
        >>> # densities in 3 central bins are = 1/(2 * 3) = 1/6
        >>> x.at_centres()
        array([ 0.        ,  0.16666667,  0.16666667,  0.16666667,  0.        ])
        >>> # densities sum (not integrate) to 1/2
        >>> x.at_centres().sum()
        0.5
        """
        new_bins = NDBins(self.bins[:dim] + self.bins[dim + 1 :])
        new_array = np.sum(self.array, axis=dim)
        return type(self)(new_bins, new_array)


class BinnedLnPDF(BinnedDensity):
    """
    Variant of the BinnedDensity class that (i) tracks a normalization
    which it uses to rescale the reported density so that its integral
    is one, and (ii) reports the natural logarithm of that normalized
    density.

    The .normalize() method needs to be invoked after any manipulation
    of the contents of the array before the results of .__getitem__()
    are meaningful.

    How the normalization is tracked should be assumed to be
    undocumented.  In this class the .norm attribute contains the
    natural log of the sum of the counts in all bins and this value is
    subtracted from the natural log of the (unnormalized) density in
    the .__getitem__() method, but subclasses are free to implement
    whatever unique mechanism is appropriate for themselves.

    As with the BinnedDensity class, the internal array contains counts
    (not densities, nor natural logarithms of densities), and the
    .count attribute continues to be a BinnedArray interface to those
    counts.  The intention is for the counts themselves to provide an
    additional degree of freedom apart from the normalized density.
    For example, see the .__iadd__() method where it is assumed that
    the total count encodes a relative weight to be used when
    marginalizing over two PDFs.

    Example:

    >>> # 5x5 mesh of bins each with volume = 4
    >>> x = BinnedLnPDF(NDBins((LinearBins(0, 10, 5), LinearBins(0, 10, 5))))
    >>> # set count at 5,5 to 36 and normalize
    >>> x.count[5.0, 5.0] = 36
    >>> x.normalize()
    >>> # log probability density = ln 1/4 = -1.3862943611198906
    >>> x.at_centres()
    array([[       -inf,        -inf,        -inf,        -inf,        -inf],
           [       -inf,        -inf,        -inf,        -inf,        -inf],
           [       -inf,        -inf, -1.38629436,        -inf,        -inf],
           [       -inf,        -inf,        -inf,        -inf,        -inf],
           [       -inf,        -inf,        -inf,        -inf,        -inf]])
    >>> # convolve with 3x3 top-hat window.  in general one must renormalize
    after this, but we'll skip that here because the demo is constructed so as
    to not need it
    >>> filter_array(x.array, tophat_window(3, 3))
    array([[ 0.,  0.,  0.,  0.,  0.],
           [ 0.,  4.,  4.,  4.,  0.],
           [ 0.,  4.,  4.,  4.,  0.],
           [ 0.,  4.,  4.,  4.,  0.],
           [ 0.,  0.,  0.,  0.,  0.]])
    >>> # ln probability density = ln 1/(4 * 9) = -3.58351893845611
    >>> x.at_centres()
    array([[       -inf,        -inf,        -inf,        -inf,        -inf],
           [       -inf, -3.58351894, -3.58351894, -3.58351894,        -inf],
           [       -inf, -3.58351894, -3.58351894, -3.58351894,        -inf],
           [       -inf, -3.58351894, -3.58351894, -3.58351894,        -inf],
           [       -inf,        -inf,        -inf,        -inf,        -inf]])
    >>> # .marginzlize() preserves normalization
    >>> y = x.marginalize(1)
    >>> y.count.at_centres()
    array([  0.,  12.,  12.,  12.,   0.])
    >>> # ln probability density = ln 1/(2 * 3) = -1.791759469228055
    >>> y.at_centres()
    array([       -inf, -1.79175947, -1.79175947, -1.79175947,        -inf])
    >>> # assuming \\sqrt{N} counting fluctuations, compute the fractional uncertainty
    >>> import numpy
    >>> d = BinnedArray(x.bins, 1. / np.sqrt(x.count.at_centres()))
    >>> d.at_centres()
    array([[ inf,  inf,  inf,  inf,  inf],
           [ inf,  0.5,  0.5,  0.5,  inf],
           [ inf,  0.5,  0.5,  0.5,  inf],
           [ inf,  0.5,  0.5,  0.5,  inf],
           [ inf,  inf,  inf,  inf,  inf]])
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.normalize()

    def __eq__(self, other):
        return (
            isinstance(other, BinnedLnPDF)
            and super().__eq__(other)
            and self.norm == other.norm
        )

    def __getitem__(self, coords):
        return np.log(super(BinnedDensity, self).__getitem__(coords)) - self.norm

    def __setitem__(self, coords, val):
        #
        # the relationship between the density, p, the
        # volume, Delta, the count, x, and the overall
        # normalization, N, for a bin i is
        #
        # p_i = x_i / (Delta_i * N)
        #
        # where N = sum_j x_j, and 0 <= p_i * Delta_i <= 1.
        #
        # to maintain the requirement that the density integrate to
        # 1, it is not possible to change the density in one bin
        # without changing the densities in all other bins.
        # because there is no unique way to assign new densities to
        # all other bins that preserves the normalization invariant
        # there is an ambiguity in how to implement the assignment
        # operation.  instead of choosing one, we elect to forbid
        # this operation.
        #
        # one interpretation could be to require the counts in all
        # other bins to be preserved, and solve for the new count
        # for the bin in question (and new total count).  because
        # the counts in other bins are held constant the likelihood
        # ratios among them are preserved.
        #
        # solving for x_i,
        #
        #         p_i * Delta_i
        # x_i = ----------------- sum_(j != i) x_j.
        #       1 - p_i * Delta_i
        #
        # the normalization would then need to be recomputed given
        # the new count for bin i.  forbidden cases include:
        # infinite bin size, total count is initially 0,
        # p_i*Delta_i = 1 unless bin i is the only non-zero bin to
        # begin with.
        #
        # another interpretation could be to require the total
        # count to be preserved and also the likelihood ratios
        # among all other bins.  because the total count is being
        # preserved, the new x_i can be obtained immediately as
        #
        # x_i' = N * p_i * Delta_i
        #
        # the counts in all other bins are obtained by rescaling by
        # the after-to-before ratio of the non-bin-i count.
        #
        # x_(j != i) = x_(j != i) * (N - x_i') / (N - x_i)
        #
        # because they are scaled by a common factor, the ratios
        # between them are preserved.  forbidden cases include:
        # infinite bin size, total count is initially 0.
        #
        raise NotImplementedError(
            "item assignment operation not defined.  assign to .count then "
            "invoke .normalize()"
        )

    def mkinterp(self):
        """
        Return an interpolator to evaluate the density as a smooth
        function of co-ordinates.  If the density has not been
        normalized the interpolator's behaviour is undefined.

        NOTE:  the interpolator is the InterpBinnedArray object
        which might have limitations in 3 or more dimensions.  See
        its documentation for more information.

        NOTE:  in the future this is likely to be replaced with
        some sort of internal mechanism.

        Example:

        >>> # 5-bin linear mesh of bins each with volume = 2
        >>> x = BinnedLnPDF(NDBins((LinearBins(0, 10, 5), )))
        >>> # set some counts and normalize
        >>> x.count[3,] = x.count[7,] = 1
        >>> x.count[5,] = 2
        >>> x.normalize()
        >>> x.count.at_centres()
        array([ 0.,  1.,  2.,  1.,  0.])
        >>> x.at_centres()
        array([       -inf, -2.07944154, -1.38629436, -2.07944154,        -inf])
        >>> # construct interpolator object
        >>> x = x.mkinterp()
        >>> # log(P) is interpolated linearly, so it can be counter-intuitive
        where the density drops to 0 in neighbouring bins
        >>> x(3)
        -inf
        >>> # otherwise behaviour is as expected
        >>> x(4)
        -1.732867951399863
        >>> x(4.5)
        -1.5595811562598769
        >>> x(5)
        -1.3862943611198906
        """
        return InterpBinnedArray(self)

    def at_centres(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(super().at_centres()) - self.norm

    def marginalize(self, dim):
        new = super().marginalize(dim)
        new.norm = self.norm
        return new

    def __iadd__(self, other):
        """
        Adds the counts array and normalization of other to self.
        If the original two PDFs were normalized then the result is
        also normalized, otherwise .normalize() needs to be invoked
        to normalize the result.  Once normalized, the result is
        the PDF marginalized over the two original PDFs (the sum of
        the two PDFs weighted by the relative total frequency of
        events in each).

        Example:

        >>> # 5-bin linear mesh of bins each with volume = 2
        >>> x = BinnedLnPDF(NDBins((LinearBins(0, 10, 5), )))
        >>> y = BinnedLnPDF(NDBins((LinearBins(0, 10, 5), )))
        >>> x.count[5,] = 2
        >>> y.count[3,] = 2
        >>> x.normalize()
        >>> y.normalize()
        >>> x.at_centres()
        array([       -inf,        -inf, -0.69314718,        -inf,        -inf])
        >>> x += y
        >>> x.at_centres()
        array([       -inf, -1.38629436, -1.38629436,        -inf,        -inf])
        """
        super().__iadd__(other)

        # Use log-sum-exp trick for numerical stability
        if self.norm >= other.norm:
            self.norm += np.log1p(np.exp(other.norm - self.norm))
        else:
            self.norm = other.norm + np.log1p(np.exp(self.norm - other.norm))
        return self

    def __add__(self, other):
        self = super().__add__(other)
        self.normalize()
        return self

    def copy(self):
        new = super().copy()
        new.norm = self.norm
        return new

    def normalize(self):
        """
        Updates the internal normalization.  Subclasses override
        this with custom normalization mechanisms if required.

        Note that counts contained in infinite-sized bins are
        included in the normalization.  In this way the relative
        frequency with which counts occur in those bins is
        accounted for in the normalization although the density
        reported for those bins will be 0.
        """
        total = np.sum(self.array)
        self.norm = np.log(total) if total > 0 else NegInf

    def to_xml(self, *args, **kwargs):
        elem = super().to_xml(*args, **kwargs)
        elem.appendChild(ligolw_param.Param.from_pyvalue("norm", self.norm))
        return elem

    @classmethod
    def from_xml(cls, xml, name):
        elem = cls.get_xml_root(xml, name)
        self = super().from_xml(elem, name)
        self.norm = ligolw_param.Param.get_param(elem, "norm").value
        return self


# =============================================================================
#                              Interpolation
# =============================================================================


class InterpBinnedArray:
    """Interpolator using SciPy's interpolation functions."""

    def __init__(self, binnedarray, fill_value=0.0):
        self.binnedarray = binnedarray
        self.fill_value = fill_value
        self._setup_interpolator()

    def _setup_interpolator(self):
        """Setup SciPy interpolator based on dimensionality."""
        centres = self.binnedarray.bins.centres()
        values = self.binnedarray.at_centres()

        if len(centres) == 1:
            # Use SciPy's interp1d
            self._interp = scipy.interpolate.interp1d(
                centres[0],
                values,
                bounds_error=False,
                fill_value=self.fill_value,
                kind="linear",
            )
        elif len(centres) == 2:
            # Use SciPy's RegularGridInterpolator
            self._interp = scipy.interpolate.RegularGridInterpolator(
                centres,
                values,
                bounds_error=False,
                fill_value=self.fill_value,
                method="linear",
            )
        else:
            # Use SciPy's LinearNDInterpolator for higher dimensions
            points = np.array(np.meshgrid(*centres, indexing="ij")).T.reshape(
                -1, len(centres)
            )
            self._interp = scipy.interpolate.LinearNDInterpolator(
                points, values.ravel(), fill_value=self.fill_value
            )

    def __call__(self, *args):
        if len(args) == 1 and len(self.binnedarray.bins.centres()) == 1:
            return float(self._interp(args[0]))
        elif len(args) == len(self.binnedarray.bins.centres()):
            if callable(self._interp):
                return float(self._interp(args))
            else:
                return float(self._interp(np.array(args).reshape(1, -1))[0])
        else:
            raise ValueError("Wrong number of arguments")


# =============================================================================
#                                Windows
# =============================================================================


def gaussian_window(*bins, sigma=10):
    """Generate Gaussian window using SciPy's signal processing."""
    if not bins:
        raise ValueError("Need at least one bin width")
    if min(bins) < 0:
        raise ValueError("Bin widths must be non-negative")

    windows = []
    for b in bins:
        if b == 0:
            windows.append(np.array([1.0]))
            continue

        # Calculate window size
        size = int(np.floor(sigma * b / 2.0)) * 2 + 1

        # Use SciPy's gaussian window
        window = scipy.signal.windows.gaussian(size, std=(float(b) / 2 if b else 0))
        window /= window.sum()  # Normalize
        windows.append(window)

    if len(windows) == 1:
        return windows[0]

    # Use NumPy's outer product for multi-dimensional windows
    result = windows[0]
    for w in windows[1:]:
        result = np.outer(result, w)

    # Reshape to proper dimensions
    result = result.reshape(tuple(len(w) for w in windows))
    return result / result.sum()


def tophat_window(*bins):
    """Generate rectangular window using NumPy."""
    if not bins:
        raise ValueError("Need at least one bin width")
    if min(bins) <= 0:
        raise ValueError("Bin widths must be positive")

    windows = []
    for b in bins:
        size = int(b)
        if size % 2 == 0:
            size += 1
        window = np.ones(size) / size
        windows.append(window)

    if len(windows) == 1:
        return windows[0]

    result = windows[0]
    for w in windows[1:]:
        result = np.outer(result, w)

    result = result.reshape(tuple(len(w) for w in windows))
    return result


# =============================================================================
#                                Filtering
# =============================================================================


def filter_array(array, window, use_fft=True):
    """
    Multi-pass convolution that processes array by magnitude bands to maintain
    numerical precision across wide dynamic ranges.
    """
    if array.ndim != window.ndim:
        raise ValueError("Array and window must have same dimensions")

    # determine how much of the window function can be used
    window_slices = []
    for d in range(array.ndim):
        if window.shape[d] > array.shape[d]:
            # largest odd integer <= size of a
            n = ((array.shape[d] + 1) // 2) * 2 - 1
            first = (window.shape[d] - n) // 2
            window_slices.append(slice(first, first + n))
        else:
            window_slices.append(slice(0, window.shape[d]))
    window = window[tuple(window_slices)]

    # FIXME : for some reason, the following rewrite doesn't produce the consistent results with rate_old.py. Revisit later.
    # if not use_fft:
    #     result = scipy.signal.convolve(array, window, mode="same")
    # else:
    #     result = np.zeros_like(array)
    #     abs_a = np.abs(array).copy()

    #     while abs_a.any():
    #         # Get current band: [min_nonzero, min_nonzero * 1e4]
    #         min_nonzero = abs_a[abs_a > 0].min()
    #         mask = abs_a <= min_nonzero * 1e4

    #         # Convolve current band
    #         workspace = np.where(mask, array, 0.0)
    #         conv = scipy.signal.fftconvolve(workspace, window, mode="same")

    #         # Drop numerical noise below precision threshold
    #         abs_conv = np.abs(conv)
    #         conv[abs_conv < abs_conv.max() * 1e-14] = 0.0

    #         # Accumulate and zero processed elements
    #         result += conv
    #         abs_a[mask] = 0.0
    # np.copyto(array, result, casting="no")

    # NOTE : copied from rate_old.py to maintain consistency
    if use_fft:
        # this loop works around dynamic range limits in the FFT
        # convolution code.  we move data 4 orders of magnitude at
        # a time from the original array into a work space,
        # convolve the work space with the filter, zero the
        # workspace in any elements that are more than 14 orders of
        # magnitude below the maximum value in the result, and add
        # the result to the total.
        result = np.zeros_like(array)
        while array.any():
            # copy contents of input array to work space
            workspace = np.copy(array)

            # mask = indexes of elements of work space not more
            # than 4 orders of magnitude larger than the
            # smallest non-zero element.  these are the
            # elements to be processed in this iteration
            abs_workspace = abs(workspace)
            mask = abs_workspace <= abs_workspace[abs_workspace > 0].min() * 1e4
            del abs_workspace

            # zero the masked elements in the input array, zero
            # everything except the masked elements in the work
            # space
            array[mask] = 0.0
            workspace[~mask] = 0.0
            del mask

            # convolve the work space with the kernel
            workspace = signaltools.fftconvolve(workspace, window, mode="same")

            # determine the largest value in the work space,
            # and set to zero anything more than 14 orders of
            # magnitude smaller
            abs_workspace = abs(workspace)
            workspace[abs_workspace < abs_workspace.max() * 1e-14] = 0.0
            del abs_workspace

            # sum what remains into the result
            result += workspace
            del workspace
    else:
        result = signaltools.convolve(array, window, mode="same")
    # overwrite the input with the result
    np.copyto(array, result, casting="no")


# =============================================================================
#                           Statistical Functions
# =============================================================================


def compute_kde(data, bins):
    """Compute KDE using SciPy's gaussian_kde."""
    if len(data) == 0:
        return np.zeros(len(bins))

    kde = scipy.stats.gaussian_kde(data)
    return kde(bins.centres())


def compute_histogram_stats(data, bins):
    """Compute histogram statistics using SciPy."""
    boundaries = np.concatenate([bins.lower(), [bins.upper()[-1]]])
    counts, _ = np.histogram(data, bins=boundaries)

    # Use SciPy for statistical measures
    return {
        "counts": counts,
        "mean": np.mean(data) if len(data) > 0 else 0,
        "std": np.std(data) if len(data) > 0 else 0,
        "entropy": scipy.stats.entropy(
            counts + 1e-10
        ),  # Add small value to avoid log(0)
    }


# =============================================================================
#                              Utility Functions
# =============================================================================


def bins_spanned(bins, seglist):
    """Compute bins spanned by segment list using NumPy operations."""
    lower = bins.lower()
    upper = bins.upper()

    # Pre-clip segments using LIGO segments
    domain = segments.segmentlist([segments.segment(lower[0], upper[-1])])
    clipped_seglist = seglist & domain

    # Vectorized computation using NumPy
    spans = np.zeros(len(bins))
    for seg in clipped_seglist:
        # Find overlapping bins efficiently
        start_idx = np.searchsorted(upper, seg[0], side="right")
        end_idx = np.searchsorted(lower, seg[1], side="left")

        for i in range(start_idx, min(end_idx, len(bins))):
            overlap = min(upper[i], seg[1]) - max(lower[i], seg[0])
            spans[i] += max(0, overlap)

    return spans


def marginalize_pdf_scipy(pdf_array, axis):
    """Marginalize PDF using SciPy's integration functions."""
    return scipy.integrate.trapz(pdf_array, axis=axis)
