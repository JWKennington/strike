"""A module to calculate P(instrument combo | signal) and P(dt, dphi, dDeff | signal)"""

# Copyright (C) 2011--2014  Kipp Cannon, Chad Hanna, Drew Keppel
# Copyright (C) 2013  Jacob Peoples
# Copyright (C) 2016,2017  Kipp Cannon
# Copyright (C) 2024  Leo Tsukada

import warnings

from strike.utilities import data
from strike.utilities.data import IfoCombo

#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#


try:
    from fpconst import NaN, NegInf, PosInf
except ImportError:
    # fpconst is not part of the standard library and might not be
    # available
    NaN = float("nan")
    NegInf = float("-inf")
    PosInf = float("+inf")
import itertools
import math
import os
import random
import sys

import h5py
import lal
import lalsimulation
import numpy
import scipy
from strike.stats import rate
from strike.stats import snglcoinc
from ligo.lw import array as ligolw_array
from ligo.lw import ligolw, lsctables
from ligo.lw import param as ligolw_param
from ligo.lw import utils as ligolw_utils
from scipy import spatial, stats
from tqdm import tqdm

# FIXME:  caution, this information might get organized differently later.
# for now we just need to figure out where the gstlal-inspiral directory in
# share/ is.  don't write anything that assumes that this module will
# continue to define any of these symbols
from strike import stats as strikestats

__all__ = [
    "TimePhaseSNR",
    "p_of_instruments_given_horizons",
    "margprob",
    "chunker",
]


__doc__ = r"""

The goal of this module is to implement the probability of getting a given set
of extrinsic parameters for a set of detectors parameterized by n-tuples of
trigger parameters: (snr, horizon distance, end time and phase) assuming that
the event is a gravitational wave signal, *s*, coming from an isotropic
distribution in location, orientation and the volume of space.  The
implementation of this in the calling code can be found in
:py:mod:`stats.likelihood_ratio`.

The probabilities are factored in the following way:

.. math::

    P(\vec{\rho}, \vec{t}, \vec{\phi}, \vec{O} | \vec{D_H}, s)
    =
    \underbrace{P(\vec{\rho}, \vec{t}, \vec{\phi} | \vec{O}, \vec{D_H}, s)}_{\mathrm{1:\,TimePhaseSNR()}}
    \times
    \underbrace{P(\vec{O} | \vec{D_H}, s)}_{\mathrm{2:\,p\_of\_instruments\_given\_horizons()}}

where:

* :math:`\vec{\rho}` denotes the vector of SNRs with one component from each detector
* :math:`\vec{t}`     denotes the vector of end time with one component from each detector
* :math:`\vec{\phi}`  denotes the vector of measured phases with one component from each detector
* :math:`\vec{O}`     denotes the vector of observing IFOs with one component from each detector.  Strictly speaking this is just a label that describes what detectors the components of the other vectors correspond to
* :math:`\vec{D_H}`   denotes the vector of horizon distances with one component from each detector
* :math:`s`            denotes the signal hypothesis

See the following for details:

* :py:class:`TimePhaseSNR` -- implementation of term 1 above
* :py:class:`p_of_instruments_given_horizons` -- implementation of term 2 above
"""


#
# =============================================================================
#
#                               SNR, \chi^2 PDF
#
# =============================================================================
#


class NumeratorSNRCHIPDF(rate.BinnedLnPDF):
    """
    Reports ln P(chi^2/rho^2 | rho, signal)
    """

    # NOTE:  by happy coincidence numpy's broadcasting rules allow the
    # inherited .at_centres() method to be used as-is
    def __init__(self, *args, **kwargs):
        super(rate.BinnedLnPDF, self).__init__(*args, **kwargs)
        self.volume = self.bins[1].upper() - self.bins[1].lower()
        # FIXME: instead of .shape and repeat() use .broadcast_to()
        # when we can rely on numpy >= 1.8
        # self.volume = numpy.broadcast_to(self.volume, self.bins.shape)
        self.volume.shape = (1, len(self.volume))
        self.volume = numpy.repeat(self.volume, len(self.bins[0]), 0)
        self.norm = numpy.zeros((len(self.bins[0]), 1))

    def __getitem__(self, coords):
        return (
            numpy.log(super(rate.BinnedLnPDF, self).__getitem__(coords))
            - self.norm[self.bins(*coords)[0]]
        )

    def marginalize(self, *args, **kwargs):
        raise NotImplementedError

    def __iadd__(self, other):
        # the total count is meaningless, it serves only to set the
        # scale by which the density estimation kernel chooses its
        # size, so we preserve the count across this operation.  if
        # the two arguments have different counts, use the
        # geometric mean unless one of the two is 0 in which case
        # don't screw with the total count
        self_count, other_count = self.array.sum(), other.array.sum()
        super(rate.BinnedLnPDF, self).__iadd__(other)
        if self_count and other_count:
            self.array *= (
                numpy.exp((numpy.log(self_count) + numpy.log(other_count)) / 2.0)
                / self.array.sum()
            )
        self.norm = numpy.log(numpy.exp(self.norm) + numpy.exp(other.norm))
        return self

    def normalize(self):
        # replace the vector with a new one so that we don't
        # interfere with any copies that might have been made
        with numpy.errstate(divide="ignore"):
            self.norm = numpy.log(self.array.sum(axis=1))
        self.norm.shape = (len(self.norm), 1)

    @staticmethod
    def add_signal_model_analytic(
        lnpdf,
        lambda_sum,
        lambdasq_sum,
        lambda_etasq_sum,
        lambdasq_etasq_sum,
        mismatch_range,
        snr_slice,
        chi2_slice,
        verbose=False,
    ):
        mismatches = numpy.linspace(mismatch_range[0], mismatch_range[1], 100)

        # FIXME:  except for the low-SNR cut, the slicing is done
        # to work around various overflow and loss-of-precision
        # issues in the extreme parts of the domain of definition.
        # it would be nice to identify the causes of these and
        # either fix them or ignore them one-by-one with a comment
        # explaining why it's OK to ignore the ones being ignored.
        # for example, computing snrchi2 by exponentiating the sum
        # of the logs of the terms might permit its evaluation
        # everywhere on the domain.  can ncx2pdf() be made to work
        # everywhere?
        snrindices, rcossindices = lnpdf.bins[snr_slice, chi2_slice]
        # add one extra bin to either side of SNR boundaries to the mask to make
        # sure the sampling job won't get Nan with the interpolator class.
        snrindices = slice(snrindices.start - 1, snrindices.stop + 1, snrindices.step)
        snr, dsnr = (
            lnpdf.bins[0].centres()[snrindices],
            lnpdf.bins[0].upper()[snrindices] - lnpdf.bins[0].lower()[snrindices],
        )
        rcoss, drcoss = (
            lnpdf.bins[1].centres()[rcossindices],
            lnpdf.bins[1].upper()[rcossindices] - lnpdf.bins[1].lower()[rcossindices],
        )

        snr2 = snr**2.0
        norm = lambda_sum
        lambda_etasq_sum = lambda_etasq_sum * snr2
        lambdasq_etasq_sum = lambdasq_etasq_sum * snr2
        # takes into account the mean depending on noncentrality parameter

        logarr = numpy.zeros_like(lnpdf.array[snrindices, rcossindices]) - numpy.inf
        for mismatch in tqdm(mismatches, disable=not verbose):
            lambda_etasq_sum_mismatch = lambda_etasq_sum * mismatch**2
            lambdasq_etasq_sum_mismatch = lambdasq_etasq_sum * mismatch**2
            df = (lambda_sum + lambda_etasq_sum_mismatch) ** 2 / (
                lambdasq_sum + 2 * lambdasq_etasq_sum_mismatch
            )
            bias_correction = (
                (lambda_sum + lambda_etasq_sum_mismatch) / df / norm / snr2
            )
            chi2_grid = numpy.outer(1.0 / bias_correction, rcoss)
            # arr[snrindices, rcossindices] += strikestats.ncx2pdf(chi2_grid, df[:, numpy.newaxis], 1e-20) / bias_correction[:, numpy.newaxis]
            logarr = numpy.logaddexp(
                logarr,
                stats.chi2.logpdf(chi2_grid, df[:, numpy.newaxis])
                - numpy.log(bias_correction[:, numpy.newaxis]),
            )

        # convert to counts by multiplying by bin volume, and also
        # multiply by an SNR powr law
        logarr += numpy.log(numpy.outer(dsnr, drcoss))

        # normalize by sum of logarr for each SNR column
        logarr -= scipy.special.logsumexp(logarr, axis=1)[:, numpy.newaxis]

        # add to lnpdf
        lnpdf.array[snrindices, rcossindices] += numpy.exp(logarr)

    @staticmethod
    def add_signal_model(
        lnpdf,
        n,
        prefactors_range,
        df,
        snr_slice,
        chi2_slice,
        inv_snr_pow=4.0,
        verbose=False,
    ):
        if df <= 0.0:
            raise ValueError(f"require df >= 0: {repr(df)}")
        pfs = numpy.linspace(prefactors_range[0], prefactors_range[1], 100)

        # FIXME:  except for the low-SNR cut, the slicing is done
        # to work around various overflow and loss-of-precision
        # issues in the extreme parts of the domain of definition.
        # it would be nice to identify the causes of these and
        # either fix them or ignore them one-by-one with a comment
        # explaining why it's OK to ignore the ones being ignored.
        # for example, computing snrchi2 by exponentiating the sum
        # of the logs of the terms might permit its evaluation
        # everywhere on the domain.  can ncx2pdf() be made to work
        # everywhere?
        snrindices, rcossindices = lnpdf.bins[snr_slice, chi2_slice]
        snr, dsnr = (
            lnpdf.bins[0].centres()[snrindices],
            lnpdf.bins[0].upper()[snrindices] - lnpdf.bins[0].lower()[snrindices],
        )
        rcoss, drcoss = (
            lnpdf.bins[1].centres()[rcossindices],
            lnpdf.bins[1].upper()[rcossindices] - lnpdf.bins[1].lower()[rcossindices],
        )

        snr2 = snr**2.0
        ncparam_per_pf = snr2
        # takes into account the mean depending on noncentrality parameter
        snrchi2 = numpy.outer(snr2 * df * (1.0 + max(pfs)), rcoss)

        arr = numpy.zeros_like(lnpdf.array)
        for pf in tqdm(pfs, disable=not verbose):
            arr[snrindices, rcossindices] += strikestats.ncx2pdf(
                snrchi2, df, numpy.array([pf * ncparam_per_pf]).T
            )

        # convert to counts by multiplying by bin volume, and also
        # multiply by an SNR powr law
        arr[snrindices, rcossindices] *= numpy.outer(dsnr / snr**inv_snr_pow, drcoss)

        # normalize to a total count of n
        arr *= n / arr.sum()

        # add to lnpdf
        lnpdf.array += arr

    @staticmethod
    def add_glitch_model(
        lnpdf, n, prefactors_range, df, inv_snr_pow=4.0, snr_min=3.5, verbose=False
    ):
        if df <= 0.0:
            raise ValueError(f"require df >= 0: {repr(df)}")
        pfs = numpy.linspace(prefactors_range[0], prefactors_range[1], 100)

        # FIXME:  except for the low-SNR cut, the slicing is done
        # to work around various overflow and loss-of-precision
        # issues in the extreme parts of the domain of definition.
        # it would be nice to identify the causes of these and
        # either fix them or ignore them one-by-one with a comment
        # explaining why it's OK to ignore the ones being ignored.
        # for example, computing snrchi2 by exponentiating the sum
        # of the logs of the terms might permit its evaluation
        # everywhere on the domain.  can ncx2pdf() be made to work
        # everywhere?
        snrindices, rcossindices = lnpdf.bins[snr_min:1e10, 1e-10:1e10]
        snr, dsnr = (
            lnpdf.bins[0].centres()[snrindices],
            lnpdf.bins[0].upper()[snrindices] - lnpdf.bins[0].lower()[snrindices],
        )
        rcoss, drcoss = (
            lnpdf.bins[1].centres()[rcossindices],
            lnpdf.bins[1].upper()[rcossindices] - lnpdf.bins[1].lower()[rcossindices],
        )

        snr2 = snr**2.0
        snrchi2 = numpy.outer(snr2, rcoss) * df

        arr = numpy.zeros_like(lnpdf.array)
        for pf in tqdm(pfs, disable=not verbose):
            arr[snrindices, rcossindices] += strikestats.ncx2pdf(
                snrchi2, df, numpy.array([pf * snr2]).T
            )

        # convert to counts by multiplying by bin volume, and also
        # multiply by an SNR powr law
        arr[snrindices, rcossindices] *= numpy.outer(dsnr / snr**inv_snr_pow, drcoss)

        # normalize to a total count of n
        arr *= n / arr.sum()

        # add to lnpdf
        lnpdf.array += arr

    def to_xml(self, *args, **kwargs):
        elem = super(rate.BinnedLnPDF, self).to_xml(*args, **kwargs)
        elem.appendChild(ligolw_array.Array.build("norm", self.norm))
        return elem

    @classmethod
    def from_xml(cls, xml, name):
        xml = cls.get_xml_root(xml, name)
        self = super(rate.BinnedLnPDF, cls).from_xml(xml, name)
        self.norm = ligolw_array.get_array(xml, "norm").array
        return self


#
# =============================================================================
#
#                               dt, dphi, deff ratio PDF
#
# =============================================================================
#


def chunker(seq, size, start=None, stop=None):
    """
    A generator to break up a sequence into chunks of length size, plus the
    remainder, e.g.,

    >>> for x in chunker([1, 2, 3, 4, 5, 6, 7], 3):
    ...     print x
    ...
    [1, 2, 3]
    [4, 5, 6]
    [7]
    """
    if start is None:
        start = 0
    if stop is None:
        stop = len(seq)
    return (seq[pos : pos + size] for pos in range(start, stop, size))


def normsq_along_one(x):
    """
    Compute the dot product squared along the first dimension in a fast
    way.  Only works for real floats and numpy arrays.  Not really for
    general use.

    >>> normsq_along_one(numpy.array([[1., 2., 3.], [2., 4., 6.]]))
    array([ 14.,  56.])

    """
    return numpy.add.reduce(x * x, axis=(1,))


def margprob(Dmat):
    """
    Compute the marginalized probability along the second dimension of a
    matrix Dmat.  Assumes the probability is the form exp(-x_i^2/2.)

    >>> margprob(numpy.array([[1.,2.,3.,4.], [2.,3.,4.,5.]]))
    [0.41150885406464954, 0.068789418217400547]
    """

    out = []
    for D in Dmat:
        D = D[numpy.isfinite(D)]
        step = max(int(len(D) / 65536.0), 1)
        D = D[::step]
        if len(D) == 65537:
            out.append(step * scipy.integrate.romb(numpy.exp(-(D**2) / 2.0)))
        else:
            out.append(step * scipy.integrate.simps(numpy.exp(-(D**2) / 2.0)))
    return out


def instrument_combos(instruments, min_instruments=2):
    """
    Given a list of instrument produce all the possible combinations of min_instruents or greater, e.g.,

    >>> instrument_combos(("H1","V1","L1"), min_instruments = 3)
    (('H1', 'L1', 'V1'),)
    >>> instrument_combos(("H1","V1","L1"), min_instruments = 2)
    (('H1', 'L1'), ('H1', 'L1', 'V1'), ('H1', 'V1'), ('L1', 'V1'))
    >>> instrument_combos(("H1","V1","L1"), min_instruments = 1)
    (('H1',), ('H1', 'L1'), ('H1', 'L1', 'V1'), ('H1', 'V1'), ('L1',), ('L1', 'V1'), ('V1',))

    **NOTE**: these combos are always returned in alphabetical order

    """

    combos = set()
    # FIXME this probably should be exposed, but 1 doesn't really make sense anyway
    for i in range(
        min_instruments,
        len(
            instruments,
        )
        + 1,
    ):
        for choice in itertools.combinations(instruments, i):
            # NOTE the reference IFO is always the first in
            # alphabetical order for any given combination,
            # hence the sort here
            combos.add(tuple(sorted(choice)))
    return tuple(sorted(list(combos)))


class TimePhaseSNR(object):
    """
    The goal of this is to compute:

    .. math::

            P(\\vec{\\rho}, \\vec{t}, \\vec{\phi} | \\vec{O}, \\vec{D_H}, s)

    Instead of evaluating the above probability we will parameterize it by
    pulling out an overall term that scales as the network SNR to the negative
    fourth power.

    .. math::

            P(\\vec{\\rho}, \\vec{t}, \\vec{\phi} | \\vec{O}, \\vec{D_H}, s)
            \\approx
            P(\\vec{\\rho_{\mathrm{1\,Mpc}}}, \\vec{t}, \\vec{\phi} | \\vec{O}, \\vec{D_H}, s) \\times |\\vec{\\rho}|^{-4}


    We reduce the dimensionality by computing things relative to the first
    instrument in alphabetical order and use effective distance instead of SNR,
    e.g.,

    .. math::
                    P(\\vec{D_{\mathrm{eff}}} / D_{\mathrm{eff}\,0}, \\vec{t} - t_0, \\vec{\phi} - \phi_0 | \\vec{O}, s)
            \\times
                    |\\vec{\\rho}|^{-4}
            \equiv
                    P(\\vec\lambda|\\vec{O}, s)
            \\times
                    |\\vec{\\rho}|^{-4}

    where now the absolute geocenter end time or coalescence phase does not
    matter since our new variables are relative to the first instrument in
    alphabetical order (denoted with 0 subscript).  Since the first component of
    each of the new vectors is one by construction we don't track it and have
    reduced the dimensionality by three.

    We won't necessarily evaluate exactly this distribution, but something
    that should be proportional to it.  In order to evaluate this distribution. We
    assert that physical signals have a uniform distribution in earth based
    coordinates, :math:`\mathrm{RA}, \cos(\mathrm{DEC}), \cos(\iota), \psi`.  We
    lay down a uniform densely sampled grid in these coordinates and assert that any
    signal should ``exactly" land on one of the grid points. We transform that
    regularly spaced grid into a grid of (irregularly spaced) points in
    :math:`\\vec{\lambda}`, which we denote as :math:`\\vec{\lambda_{\mathrm{m}i}}`
    for the *i*\ th model lambda vector.  We consider that the **only** mechanism
    to push a signal away from one of these exact *i*\ th grid points is Gaussian
    noise.  Furthermore we assume the probability distribution is of the form:

    .. math::

            P(\\vec{\lambda} | \\vec{O}, \\vec{\lambda_{mi}})
            =
                    \\frac{1}{\sqrt{(2\pi)^k |\pmb{\Sigma}|}}
                    \exp{ \left[ -\\frac{1}{2} \\vec{\Delta\lambda}^T \, \pmb{\Sigma}^{-1} \, \\vec{\Delta\lambda} \\right] }

    where :math:`\\vec{\Delta\lambda_i} = \\vec{\lambda} -
    \\vec{\lambda_{\mathrm{m}i}}` and :math:`\pmb{\Sigma}` is diagonal.
    For simplicity here forward we will set :math:`\pmb{\Sigma} = 1` and will drop the normalization, i.e.,

    .. math::

            P(\\vec{\lambda} | \\vec{O}, \\vec{\lambda_{mi}})
            \propto
                    \exp{ \left[ -\\frac{1}{2} \\vec{\Delta\lambda_i}^2 \\right] }

    Then we assert that:

    .. math::

            P(\\vec\lambda|\\vec{O}, \\vec{D_H}, s) \propto \sum_i P(\\vec{\lambda} | \\vec{O}, \\vec{\lambda_{mi}}) \, p(\\vec{\lambda_{mi}})

    Where by construction :math:`p(\\vec{\lambda_{mi}})` doesn't depend on
    *i* since they were chosen uniform in prior signal probabality. Computing this
    probability on the fly is tough since the grid might have millions of points.
    Therefore we make another simplifying assumption that the noise only adds a
    contribution which is orthogonal to the hypersurface defined by the signal.  In
    other words, we assume that noise cannot push a signal from one grid point
    towards another along the signal manifold.  In this case we can simplify the
    marginalization step with a precomputation since

    .. math::

            \sum_i P(\\vec{\lambda} |\\vec{O}, \\vec{\lambda_{mi}}) \\approx P(\\vec{\lambda} |\\vec{O}, \\vec{\lambda_{m0}}) \\times \sum_{i > 0} \exp{ \left[ -\\frac{1}{2} \\vec{\Delta x_i}^2 \\right] }


    Where :math:`\\vec{\lambda_{m0}}` is the **nearest neighbor** to the
    measured :math:`\\vec{\lambda}`.  The :math:`\\vec{\Delta x_i}^2` term is the
    distance squared for the *i*\ th grid point and the nearest neighbor point 0.
    This entire sum can be precomputed and stored.

    The geometric interpretation is shown in the following figure:

    .. image:: ../images/TimePhaseSNR01.png
       :width: 400px

    In order for this endeavor to be successful, we still need a fast way
    to find the nearest neighbor. We use scipy KDTree to accomplish this.


    """

    responses = {
        "H1": lal.CachedDetectors[lal.LHO_4K_DETECTOR].response,
        "L1": lal.CachedDetectors[lal.LLO_4K_DETECTOR].response,
        "V1": lal.CachedDetectors[lal.VIRGO_DETECTOR].response,
        "K1": lal.CachedDetectors[lal.KAGRA_DETECTOR].response,
    }
    locations = {
        "H1": lal.CachedDetectors[lal.LHO_4K_DETECTOR].location,
        "L1": lal.CachedDetectors[lal.LLO_4K_DETECTOR].location,
        "V1": lal.CachedDetectors[lal.VIRGO_DETECTOR].location,
        "K1": lal.CachedDetectors[lal.KAGRA_DETECTOR].location,
    }
    numchunks = 20

    def __init__(
        self,
        instruments=("H1", "L1", "V1", "K1"),
        transtt=None,
        transtp=None,
        transpt=None,
        transpp=None,
        transdd=None,
        norm=None,
        tree_data=None,
        margsky=None,
        verbose=False,
        margstart=0,
        margstop=None,
        SNR=None,
        psd_fname=None,
        NSIDE=16,
        n_inc_angle=33,
        n_pol_angle=33,
    ):
        """
        Initialize a new class from scratch via explicit computation
        of the tree data and marginalized probability distributions or by providing
        these.  **NOTE** generally speaking a user will not initialize
        one of these from scratch, but instead will read the data from disk using the
        from_hdf() method below.

        transtt, transtp, transpt, transpp, transdd are required.  They
        can be produced by running strike_compute_dtdphideff_cov_matrix.  An
        example is here

        strike_compute_dtdphideff_cov_matrix --psd-xml share/O3/2019-05-09-H1L1V1psd_new.xml.gz --H-snr 5 --L-snr 7.0 --V-snr 2.25

        transtt = {frozenset(['V1', 'H1']): 1721.2939671945821, frozenset(['H1', 'L1']): 4264.931381497161, frozenset(['V1', 'L1']): 1768.5971596859304}
        transtp = {frozenset(['V1', 'H1']): -1.620591401760186, frozenset(['H1', 'L1']): -3.07346071253937, frozenset(['V1', 'L1']): -1.7020167980031902}
        transpt = {frozenset(['V1', 'H1']): 0.0, frozenset(['H1', 'L1']): 0.0, frozenset(['V1', 'L1']): 0.0}
        transpp = {frozenset(['V1', 'H1']): 1.2422379329336048, frozenset(['H1', 'L1']): 2.6540061786001834, frozenset(['V1', 'L1']): 1.2984050700516363}
        transdd = {frozenset(['V1', 'H1']): 2.0518233866439894, frozenset(['H1', 'L1']): 4.068667356033675, frozenset(['V1', 'L1']): 2.1420642628918447}

        norm is required. An example is:

        norm = {('H1', 'V1'):332.96168414700816, ('H1', 'L1', 'V1'):7.729877009864116, ('L1', 'V1'):313.34679951193306, ('L1',):0.0358423687136922, ('H1', 'L1'):409.06489455239137, ('H1',):0.0358423687136922, ('V1',):0.0358423687136922}

        typically a user would make a new inspiral_dt_dphi_pdf.h5 file
        which contains all of these by running:

        sgnl_dt_dphi_snr_ratio_pdfs_dag

        """

        # This is such that the integral over the sky and over all
        # orientations is 1 for each combo. NOTE!!! the actual
        # probability of getting sources from these combos is not the
        # same. However, that is calculated as part of the
        # p_of_instruments_given_horizon() normalization.
        self.instruments = instruments
        self.NSIDE = NSIDE
        self.n_inc_angle = n_inc_angle
        self.n_pol_angle = n_pol_angle

        if any(
            [x is None for x in (norm, transtt, transtp, transpt, transpp, transdd)]
        ):
            raise ValueError(
                "transtt, transtp, transpt, transpp, transdd and norm are required and cannot be None"
            )

        self.norm = norm
        self.transtt = transtt
        self.transtp = transtp
        self.transpt = transpt
        self.transpp = transpp
        self.transdd = transdd

        self.tree_data = tree_data
        self.margsky = margsky

        self.snr = SNR
        self.psd_fname = psd_fname

        if self.tree_data is None:
            time, phase, deff = TimePhaseSNR.tile(
                NSIDE=NSIDE,
                n_inc_angle=n_inc_angle,
                n_pol_angle=n_pol_angle,
                verbose=verbose,
            )
            self.tree_data = self.dtdphideffpoints(time, phase, deff, self.slices)

        # produce KD trees for all the combinations.  NOTE we slice
        # into the same array for memory considerations.  the KDTree
        # does *not* make copies of the data so be careful to not
        # modify it afterward
        self.KDTree = {}
        for combo in self.combos:
            if verbose:
                print("initializing tree for: ", combo, file=sys.stderr)
            slcs = sorted(
                sum(
                    self.instrument_pair_slices(self.instrument_pairs(combo)).values(),
                    [],
                )
            )
            self.KDTree[combo] = spatial.cKDTree(self.tree_data[:, slcs], leafsize=64)

        # NOTE: This is super slow we have a premarginalized h5 file in
        # the tree.
        if self.margsky is None:
            self.margsky = {}
            for combo in self.combos:
                if verbose:
                    print("marginalizing tree for: ", combo, file=sys.stderr)
                slcs = sorted(
                    sum(
                        self.instrument_pair_slices(
                            self.instrument_pairs(combo)
                        ).values(),
                        [],
                    )
                )
                num_points = self.tree_data.shape[0]

                marg = numpy.zeros(num_points)
                for cnt, points in enumerate(
                    chunker(
                        self.tree_data[:, slcs], self.numchunks, margstart, margstop
                    )
                ):
                    if verbose:
                        print(
                            "%d/%d" % (cnt * self.numchunks, num_points),
                            file=sys.stderr,
                        )
                    Dmat = self.KDTree[combo].query(
                        points, k=num_points, distance_upper_bound=15.0
                    )[0]
                    marg[
                        margstart
                        + self.numchunks * cnt : margstart
                        + self.numchunks * (cnt + 1)
                    ] = margprob(Dmat)
                self.margsky[combo] = numpy.array(marg, dtype="float32")

    def to_hdf5(self, fname):
        """
        If you have initialized one of these from scratch and want to
        save it to disk, do so.
        """
        with h5py.File(fname, "w") as f:
            dgrp = f.create_group("gstlal_extparams")
            dgrp.create_dataset("treedata", data=self.tree_data, compression="gzip")
            mgrp = dgrp.create_group("marg")
            for combo in self.combos:
                mgrp.create_dataset(
                    ",".join(combo), data=self.margsky[combo], compression="gzip"
                )

            h5_transtt = f.create_group("transtt")
            h5_transtp = f.create_group("transtp")
            h5_transpt = f.create_group("transpt")
            h5_transpp = f.create_group("transpp")
            h5_transdd = f.create_group("transdd")
            h5_norm = f.create_group("norm")
            for group, mat in zip(
                (h5_transtt, h5_transtp, h5_transpt, h5_transpp, h5_transdd, h5_norm),
                (
                    self.transtt,
                    self.transtp,
                    self.transpt,
                    self.transpp,
                    self.transdd,
                    self.norm,
                ),
            ):
                for k, v in mat.items():
                    group.create_dataset(",".join(sorted(k)), data=float(v))

            f.create_dataset("psd", data=self.psd_fname)
            h5_snr = f.create_group("SNR")
            for ifo in self.snr:
                h5_snr.create_dataset(ifo, data=self.snr[ifo][()])
            f.create_dataset("NSIDE", data=self.NSIDE)
            f.create_dataset("n-inc-angle", data=self.n_inc_angle)
            f.create_dataset("n-pol-angle", data=self.n_pol_angle)

    @classmethod
    def from_hdf5(
        cls, fname, other_fnames=[], instruments=("H1", "K1", "L1", "V1"), **kwargs
    ):
        """
        Initialize one of these from a file instead of computing it from scratch
        """
        with h5py.File(fname, "r") as f:
            # These *have* to be here
            transtt = dict(
                (frozenset(k.split(",")), numpy.array(f["transtt"][k]))
                for k in f["transtt"]
            )
            transtp = dict(
                (frozenset(k.split(",")), numpy.array(f["transtp"][k]))
                for k in f["transtp"]
            )
            transpt = dict(
                (frozenset(k.split(",")), numpy.array(f["transpt"][k]))
                for k in f["transpt"]
            )
            transpp = dict(
                (frozenset(k.split(",")), numpy.array(f["transpp"][k]))
                for k in f["transpp"]
            )
            transdd = dict(
                (frozenset(k.split(",")), numpy.array(f["transdd"][k]))
                for k in f["transdd"]
            )
            norm = dict(
                (frozenset(k.split(",")), numpy.array(f["norm"][k])) for k in f["norm"]
            )
            SNR = dict((k, numpy.array(f["SNR"][k][()])) for k in f["SNR"])
            psd_fname = f["psd"][()]

            # FIXME: Remove back-compatibility once file format is settled to the new one
            # To enable back-compatibility
            if "NSIDE" in f:
                NSIDE = f["NSIDE"][()]
                n_inc_angle = f["n-inc-angle"][()]
                n_pol_angle = f["n-pol-angle"][()]
            else:
                NSIDE = 16
                n_inc_angle = 33
                n_pol_angle = 33

            try:
                dgrp = f["gstlal_extparams"]
                tree_data = numpy.array(dgrp["treedata"])
                margsky = {}
                for combo in instrument_combos(instruments):
                    key = ",".join(combo)
                    margsky[combo] = numpy.array(dgrp["marg"][key])
            except KeyError:
                tree_data = None
                margsky = None

        # FIXME add sanity checking on this - also make it a += ? In
        # general this is kinda crappy.
        for fn in other_fnames:
            with h5py.File(fn, "r") as f:
                dgrp = f["gstlal_extparams"]
                for combo in instrument_combos(instruments):
                    key = ",".join(combo)
                    margsky[combo] += numpy.array(dgrp["marg"][key])

        return cls(
            instruments=instruments,
            transtt=transtt,
            transtp=transtp,
            transpt=transpt,
            transpp=transpp,
            transdd=transdd,
            norm=norm,
            tree_data=tree_data,
            margsky=margsky,
            SNR=SNR,
            psd_fname=psd_fname,
            NSIDE=NSIDE,
            n_inc_angle=n_inc_angle,
            n_pol_angle=n_pol_angle,
            **kwargs,
        )

    @property
    def combos(self):
        """
        return instrument combos for all the instruments internally stored in self.responses

        >>> TimePhaseSNR.combos
        (('H1', 'L1'), ('H1', 'L1', 'V1'), ('H1', 'V1'), ('L1', 'V1'))
        """
        return instrument_combos(self.instruments)

    @property
    def pairs(self):
        """
        Return all possible pairs of instruments for the
        instruments internally stored in self.responses
        >>> TimePhaseSNR.pairs
        (('H1', 'L1'), ('H1', 'V1'), ('L1', 'V1'))
        """

        out = []
        for combo in instrument_combos(self.responses.keys()):
            out.extend(self.instrument_pairs(combo))
        return tuple(sorted(list(set(out))))

    @property
    def slices(self):
        """
        This provides a way to index into the internal tree data for
        the delta T, delta phi, and deff ratios for each instrument pair.

        >>> TimePhaseSNR.slices
        {('H1', 'L1'): [0, 1, 2], ('H1', 'V1'): [3, 4, 5], ('L1', 'V1'): [6, 7, 8]}
        """
        # we will define indexes for slicing into a subset of instrument data
        return dict(
            (pair, [3 * n, 3 * n + 1, 3 * n + 2]) for n, pair in enumerate(self.pairs)
        )

    def instrument_pair_slices(self, pairs):
        """
        define slices into tree data for a given set of instrument
        pairs (which is possibly a subset of the full available pairs)
        """
        s = self.slices
        return dict((pair, s[pair]) for pair in pairs)

    def instrument_pairs(self, instruments):
        """
        Given a list of instruments, construct all possible pairs

        >>> TimePhaseSNR.instrument_pairs(("H1","K1","V1","L1"))
        (('H1', 'K1'), ('H1', 'L1'), ('H1', 'V1'))

        **NOTE**: These are always in alphabetical order
        """
        out = []
        instruments = tuple(sorted(instruments))
        for i in instruments[1:]:
            out.append((instruments[0], i))
        return tuple(out)

    def dtdphideffpoints(self, time, phase, deff, slices):
        """
        Given a dictionary of time, phase and deff, which could be
        lists of values, pack the delta t delta phi and eff distance
        ratios transformed by the covariance matrix according to
        the rules provided by slices.

        >>> TimePhaseSNR.dtdphideffpoints({"H1":0, "L1":-.001, "V1":.001}, {"H1":0, "L1":0, "V1":1}, {"H1":1, "L1":3, "V1":4}, TimePhaseSNR.slices)
        array([[ 1.        ,  0.        , -5.        , -1.        , -2.54647899,
                -5.        , -2.        , -2.54647899, -5.        ]], dtype=float32)

        **NOTE** You must have the same ifos in slices as in the time,
        phase, deff dictionaries.  The result of self.slices gives slices for all the
        instruments stored in self.responses
        """
        # order is dt, dphi and effective distance ratio for each combination
        # NOTE the instruments argument here really needs to come from calling instrument_pairs()
        if hasattr(list(time.values())[0], "__iter__"):
            outlen = len(list(time.values())[0])
        else:
            outlen = 1
        out = numpy.zeros((outlen, 1 + max(sum(slices.values(), []))), dtype="float32")

        for ifos, slc in slices.items():
            ifo1, ifo2 = ifos
            dt = time[ifo1] - time[ifo2]
            dphi = phase[ifo1] - phase[ifo2]
            # FIXME precompute?
            dtdphivec = numpy.array([dt, dphi])
            coordtransmat = numpy.array(
                [
                    [
                        self.transtt[frozenset((ifo1, ifo2))],
                        self.transtp[frozenset((ifo1, ifo2))],
                    ],
                    [
                        self.transpt[frozenset((ifo1, ifo2))],
                        self.transpp[frozenset((ifo1, ifo2))],
                    ],
                ]
            )
            out[:, slc[0]], out[:, slc[1]] = numpy.dot(coordtransmat, dtdphivec)
            # FIXME should this be the ratio - 1 or without the -1 ???
            out[:, slc[2]] = (
                numpy.log(deff[ifo1] / deff[ifo2])
                * self.transdd[frozenset((ifo1, ifo2))]
            )

        return out

    @classmethod
    def tile(cls, NSIDE=16, n_inc_angle=33, n_pol_angle=33, verbose=False):
        """
        Tile the sky with equal area tiles defined by the healpix NSIDE
        parameter for sky pixels. Also tile polarization uniformly and inclination
        uniform in cosine with n_inc_angle and n_pol_angle.  Convert these sky
        coordinates to time, phase and deff for each instrument in self.responses.
        Return the sky tiles in the detector coordinates as dictionaries.  The default
        values have millions of points in the 4D grid
        """
        # FIXME should be put at top, but do we require healpy?  It
        # isn't necessary for running at the moment since cached
        # versions of this will be used.
        import healpy

        healpix_idxs = numpy.arange(healpy.nside2npix(NSIDE))
        # We are concerned with a shell on the sky at some fiducial
        # time (which simply fixes Earth as a natural coordinate
        # system)
        T = lal.LIGOTimeGPS(0)
        GMST = lal.GreenwichMeanSiderealTime(T)
        D = 1.0
        phase = dict(
            (
                ifo,
                numpy.zeros(
                    len(healpix_idxs) * n_inc_angle * n_pol_angle, dtype="float32"
                ),
            )
            for ifo in cls.responses
        )
        deff = dict(
            (
                ifo,
                numpy.zeros(
                    len(healpix_idxs) * n_inc_angle * n_pol_angle, dtype="float32"
                ),
            )
            for ifo in cls.responses
        )
        time = dict(
            (
                ifo,
                numpy.zeros(
                    len(healpix_idxs) * n_inc_angle * n_pol_angle, dtype="float32"
                ),
            )
            for ifo in cls.responses
        )

        if verbose:
            print("tiling sky: \n", file=sys.stderr)
        cnt = 0
        for i in healpix_idxs:
            if verbose:
                print("sky %04d of %04d\r" % (i, len(healpix_idxs)), file=sys.stderr)
            DEC, RA = healpy.pix2ang(NSIDE, i)
            DEC -= numpy.pi / 2
            for COSIOTA in numpy.linspace(-1, 1, n_inc_angle):
                hplus = 0.5 * (1.0 + COSIOTA**2)
                hcross = COSIOTA
                for PSI in numpy.linspace(0, numpy.pi * 2, n_pol_angle):
                    for ifo in cls.responses:
                        Fplus, Fcross = lal.ComputeDetAMResponse(
                            cls.responses[ifo], RA, DEC, PSI, GMST
                        )
                        phase[ifo][cnt] = -numpy.arctan2(Fcross * hcross, Fplus * hplus)
                        deff[ifo][cnt] = (
                            D / ((Fplus * hplus) ** 2 + (Fcross * hcross) ** 2) ** 0.5
                        )
                        time[ifo][cnt] = lal.TimeDelayFromEarthCenter(
                            cls.locations[ifo], RA, DEC, T
                        )
                    cnt += 1

        if verbose:
            print("\n...done", file=sys.stderr)
        return time, phase, deff

    def __call__(self, time, phase, snr, horizon):
        """
        Compute the probability of obtaining time, phase and SNR values
        for the instruments specified by the input dictionaries.  We also need the
        horizon distance because we convert to effective distance internally.

        >>> TimePhaseSNR({"H1":0, "L1":0.001, "V1":0.001}, {"H1":0., "L1":1., "V1":1.}, {"H1":5., "L1":7., "V1":7.}, {"H1":1., "L1":1., "V1":1.})
        array([  9.51668418e-14], dtype=float32)

        """
        combo = tuple(sorted(time))
        #
        # NOTE shortcut for single IFO
        #
        if len(snr) == 1:
            return (
                1.0
                / self.norm[frozenset(combo)]
                * 5.66
                / (sum(s**2 for s in snr.values()) ** 0.5) ** 4
            )

        deff = dict((k, horizon[k] / snr[k] * 8.0) for k in snr)
        # FIXME can this be a function call??
        slices = dict(
            (pair, [3 * n, 3 * n + 1, 3 * n + 2])
            for n, pair in enumerate(self.instrument_pairs(time))
        )
        point = self.dtdphideffpoints(time, phase, deff, slices)
        treedataslices = sorted(
            sum(self.instrument_pair_slices(self.instrument_pairs(combo)).values(), [])
        )
        nearestix = self.KDTree[combo].query(point)[1]
        nearestpoint = self.tree_data[nearestix, treedataslices]
        D = (point - nearestpoint)[0]
        D2 = numpy.dot(D, D)
        jacobian_det = sum(s**2 for s in snr.values()) ** 0.5 / numpy.prod(
            [s for s in snr.values()]
        )
        # FIXME 4. / (sum(s**2 for s in S.values())**.5)**4 is the term
        # that goes like rho^-4 with a somewhat arbitrary normilization
        # which comes form 5.66 ~ (4**2 + 4**2)**.5, so that the factor
        # is 1 for a double right at threshold.
        return (
            numpy.exp(-D2 / 2.0)
            * self.margsky[combo][nearestix]
            / self.norm[frozenset(combo)]
            * 5.66
            / (sum(s**2 for s in snr.values()) ** 0.5) ** 4
            * jacobian_det
        )


#
# =============================================================================
#
#                               P(Ifos | Horizons)
#
# =============================================================================
#


class p_of_instruments_given_horizons(object):
    """
    The goal of this class is to compute :math:`P(\\vec{O} | \\vec{D_H},
    s)`.  In order to compute it, the SNR is calculated for an ideal signal as a
    function of given sky location and distance and then integrated over the
    extrinsic parameters to figure out the probability that a signal produces an
    above SNR event in each of the :math:`\\vec{O}` detectors.  This
    probability is computed for many possible horizon distance combinations. In
    other words the probability of having H and L participate in a coinc when H, L,
    and V are operating is,

    .. math::

        P(H, L | D_H, D_L, D_V, s) = \int_\Sigma P(\\rho_{H}, \\rho_{L}, \\rho_{V} | D_H, D_L, D_V, s)

    where

    .. math::

        \Sigma \equiv
        \\begin{cases}
            \\rho_H \geq \\rho_m \\\\
            \\rho_H \geq \\rho_m \\\\
            \\rho_V \leq \\rho_m
        \end{cases}

    with :math:`\\rho_m` as the SNR threshold of the pipeline.  We
    construct :math:`P(\\rho_{H},\ldots | \dots)` from random sampling of uniform
    location and orientation sources and according to distance squared.  The
    location / orientation sampling is identical to the one used in
    :py:class:`TimePhaseSNR`.  We add a random jitter to each SNR according to a
    chi-squared distribution with two degrees of freedom.

    The result of this is stored in a histogram, which means we choose quanta of horizon distances to do the calculation. Since we only care about
    the ratios of horizon distances in this calculation, the horizon distance for
    the first detector in alphabetical order are by convention 1.  The ratios of horizon distances for the other detectors are logarithmically spaced between 0.05 and 20.  Below are a couple of example histograms.

    **Example: 1D histogram for** :math:`p(H1,L1 | D_H, D_L)`:

    This is a 1x41 array representing the following probabilities:

    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+
    | :math:`p(H1,L1| D_H = 1, D_L = 0.05)`               | ...        | ...      | :math:`p(H1,L1| D_H = 1, D_L = 19)`                 |
    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+

    Note, linear interpolation is used over the bins

    **Example 2D histogram for** :math:`p(H1,L1,V1 | D_H, D_L, D_V)`:

    This is a 41x41 array representing the following probabilities:

    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+
    | :math:`p(H1,L1,V1| D_H = 1, D_L = 0.05, D_V= 0.05)` | ...        | ...      | :math:`p(H1,L1,V1| D_H = 1, D_L = 19, D_V= 0.05)`   |
    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+
    | :math:`p(H1,L1,V1| D_H = 1, D_L = 0.05, D_V= 0.06)` | ...        | ...      | :math:`p(H1,L1,V1| D_H = 1, D_L = 19, D_V= 0.06)`   |
    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+
    | ...                                                 | ...        | ...      | ...                                                 |
    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+
    | :math:`p(H1,L1,V1| D_H = 1, D_L = 0.05, D_V= 19)`   | ...        | ...      | :math:`p(H1,L1,V1| D_H = 1, D_L = 19, D_V= 19)`     |
    +-----------------------------------------------------+------------+----------+-----------------------------------------------------+

    Note, linear interpolation is used over the bins
    """

    def __init__(
        self,
        instruments=("H1", "L1", "V1"),
        snr_thresh=4.0,
        nbins=41,
        hmin=0.05,
        hmax=20.0,
        histograms=None,
        bin_start=0,
        bin_stop=None,
    ):
        """
        for each sub-combintation of the "on" instruments, e.g.,
        "H1","L1" out of "H1","L1","V1", the probability of getting a trigger above the
        snr_thresh in each of e.g., "H1", "L1" is computed for different horizon
        distance ratios bracketed from hmin to hmax in nbins per dimension.  Horizon
        distance ratios form an N-1 dimensional function where N is the number of
        instruments in the sub combination.  Thus computing the probability of a triple
        coincidence detection requires a two dimensional histogram with nbins^2 number
        of points.  The probability is interpolated over the bins with linear
        interpolation.

        NOTE! This is a very slow class to initialize from scratch in
        normal circumstances you would use the from_hdf5() method to load precomputed
        values.
        """
        # The instruments that are being considered for this calculation
        self.instruments = tuple(sorted(list(instruments)))

        # The SNR threshold above which one declares a *found* trigger.
        self.snr_thresh = snr_thresh

        # The number of bins in the histogram of horizond distance ratios.
        self.nbins = nbins

        # Set the stop bin number and make sure that start/stop bin numbers are the multiple of nbins
        if bin_stop is not None and bin_stop % self.nbins:
            raise ValueError(
                "stop bin indexd must be multiple of nbins=%d" % self.nbins
            )
        elif bin_start % self.nbins:
            raise ValueError(
                "start bin index must be multiple of nbins=%d" % self.nbins
            )

        # The minimum and maximum horizon distance ratio to consider
        # for the binning.  Anything outside this range will be
        # clipped.
        self.hmin = hmin
        self.hmax = hmax

        # If the user has provided the histograms already, we just use
        # them.  This would be the case if the from_hdf5() method is
        # called
        if histograms is not None:
            self.histograms = histograms
            # NOTE we end up pushing any value outside of our
            # histogram to just be the value in the last(first)
            # bin, so we track those center values here in order to
            # decide if something should be clipped.
            self.first_center = list(self.histograms.values())[0].centres()[0][0]
            self.last_center = list(self.histograms.values())[0].centres()[0][-1]
        # Otherwise we need to initialize these ourselves, which can be pretty slow.
        else:
            # We reuse the function in TimePhaseSNR to get
            # combinations of instruments.  We compute
            # probabilities for all instruments including singles.
            # Even if you are running a min_instruments = 2
            # analysis, the helper class  InspiralExtrinsics will
            # renormalize this pdf for you.  So you should never
            # call this directly
            combos = instrument_combos(self.instruments, min_instruments=1)

            # Setup the bins needed to store the probabilities of
            # getting a combination of instruments: Since we only
            # care about ratios, this will always be a
            # len(instruments) - 1 dimensional histogram, e.g., 2D
            # for H,L,V.  Obviously this approach won't scale to 5
            # detectors very well and we will need something new,
            # but it should hopefully be okay for 4 detectors to
            # get us through O3,O4,...  We use only 41 bins per
            # dimension, so a 3D histogram still has fewer than
            # 100,000 points.  While a pain to precompute, it is
            # not difficult to store or use.
            self.histograms = {}
            bins = []
            for i in range(len(self.instruments) - 1):
                # There are N-1 possible horizon distance ratio combinations
                bins.append(rate.LogarithmicBins(self.hmin, self.hmax, self.nbins))
            for combo in combos:
                # Each possible sub combination of ifos gets its own histogram.
                self.histograms[combo] = rate.BinnedArray(rate.NDBins(bins))

            # NOTE we end up clipping any value outside of our
            # histogram to just be the value in the last(first)
            # bin, so we track those center values here.
            self.first_center = list(self.histograms.values())[0].centres()[0][0]
            self.last_center = list(self.histograms.values())[0].centres()[0][-1]

            # Now we start the monte carlo simulation of a bunch of
            # signals distributed uniformly in the volume of space

            # The sky tile resolution here is lower than the
            # TimePhaseSNR calculation, but it seems good enough.
            # The only variable we care about here is deff, which a
            # dictionary of effective distances keyed by IFO for
            # the sky grid produced here assuming a physical
            # distance of 1 (thus deff is strictly >= 1).
            _, _, deff = TimePhaseSNR.tile(NSIDE=8, NANGLE=17)

            # Figure out the min and max effective distances to help with the integration over physical distance
            alldeff = []
            for v in deff.values():
                alldeff.extend(v)
            mindeff = min(alldeff)
            maxdeff = max(alldeff)

            # Iterate over the (# of instruments - 1) horizon
            # distance ratios for all of the instruments that could
            # have produced coincs
            for horizontuple in list(itertools.product(*[b.centres() for b in bins]))[
                bin_start:bin_stop
            ]:
                horizondict = {}
                # Calculate horizon distances for each of the
                # instruments based on these ratios NOTE by
                # convention the first instrument in
                # alphabetical order will always have a horizon
                # of 1 since we are only concerned about the ratio!
                horizondict[self.instruments[0]] = 1.0
                for i, ifo in enumerate(self.instruments[1:]):
                    horizondict[ifo] = horizontuple[i]

                #
                # Begin the count of sources, intended to
                # simulate real GWS, which pass a SNR threshold
                # to be found in a given set of detectors for a
                # given set of horizon distance ratios provided
                # by horizondict keyed by ifo
                #
                # 1) We generate a source at each point of a
                # coarse grid on the sky (healpix NSIDE = 8) as
                # well as a coarse gridding in psi and iota (17
                # points each)) for a total of 221952 source
                # locations and orientations
                #
                # 2) We iterate over 200 points in distance
                # between a LOW value and a HIGH value taken
                # from the range of effective distances between
                # detectors in the sky grid that should ensure
                # that we properly sample the probability space
                #
                # 3) We calculate the SNR for each distance for
                # each ifo for each sky point by choosing a
                # random number with the calculated SNR as the
                # mean but drawn from a chi2 distribution, in
                # order to model noise.  We track the above and
                # below threshold counts
                #
                # Note: The above samples should all be uniform
                # in the volume of space (and thereby a good
                # prior for GWs).  We actually do a linear in
                # distance sampling but weight it by D^2 to
                # ensure this.
                snrs = {}
                snrs_above_thresh = {}
                snrs_below_thresh = {}
                prob = []
                for cnt, ifo in enumerate(horizondict):
                    # We want to integrate over physical
                    # distance with limits set by the min
                    # and max effective distance
                    # FIXME these variables, LOW and HIGH
                    # should be moved out of the loop for
                    # clarity.  The point is that they are
                    # the same for every instrument
                    LOW = self.hmin * 8.0 / self.snr_thresh / maxdeff
                    HIGH = max(horizontuple + (1,)) * 8.0 / self.snr_thresh / mindeff
                    for D in numpy.linspace(LOW, HIGH, 200):
                        # go from horizon distance to an expected SNR
                        # NOTE deff[ifo] is an array of effective distances
                        snrs.setdefault(ifo, []).extend(
                            8 * horizondict[ifo] / (D * deff[ifo])
                        )
                        # We store the probability
                        # associated with this
                        # distance, but we only need to
                        # do it the first time through
                        if cnt == 0:
                            prob.extend([D**2] * len(deff[ifo]))
                    # Actually choose the SNR from a chi
                    # distribution with two degrees of
                    # freedom.  Only use the calculated SNR
                    # as the mean.
                    snrs[ifo] = stats.ncx2.rvs(2, numpy.array(snrs[ifo]) ** 2) ** 0.5
                    snrs_above_thresh[ifo] = snrs[ifo] >= self.snr_thresh
                    snrs_below_thresh[ifo] = snrs[ifo] < self.snr_thresh
                    prob = numpy.array(prob)

                #
                # Now that we have figured out how many
                # triggers survive above the threshold and how
                # many are below threshold, we can go through
                # and work out the prbabilities that we are
                # after for each combination of IFOs.
                # Normalizing the fractional counts gives us
                # the P(ifos | horizons).
                #
                total = 0.0
                # iterate over all subsets
                for combo in combos:
                    # All the ifos in this combo must be above threshold.
                    for cnt, ifo in enumerate(combo):
                        if cnt == 0:
                            must_be_above = snrs_above_thresh[ifo].copy()
                        else:
                            must_be_above &= snrs_above_thresh[ifo]
                    # The ones above thresh must be accompanied with the compliment to this combo being below thresh
                    for ifo in set(self.instruments) - set(combo):
                        must_be_above &= snrs_below_thresh[ifo]
                    # sum up the prob
                    count = sum(prob[must_be_above])
                    # record this probability in the histograms
                    self.histograms[combo][horizontuple] += count
                    total += count
                if bin_stop is None:
                    # normalize the result so that the sum at this horizon ratio is one over all the combinations
                    for j in self.histograms:
                        self.histograms[j][horizontuple] /= total
        self.mkinterp()

    def mkinterp(self):
        """
        Create an interpolated representation over the grid of horizon ratios
        """
        self.interps = {}
        for i in self.histograms:
            self.interps[i] = rate.InterpBinnedArray(self.histograms[i])

    def __call__(self, instruments, horizon_distances):
        """
        Calculate the probability of getting a trigger in instruments
        given the horizon distances.  NOTE! this should never be called directly.
        Always use the PFactor class P_of_ifos_given_tref in likelihood_ratio.py in order to deal with different
        possibilities for min_instruments (i.e., running an analysis with singles
        enabled or not)
        """
        H = [horizon_distances[k] for k in sorted(horizon_distances)]
        return self.interps[tuple(sorted(instruments))](
            *[min(max(h / H[0], self.first_center), self.last_center) for h in H[1:]]
        )

    def to_hdf5(self, fname):
        """
        Record the class data to a file so that you don't have to remake it from scratch
        """
        with h5py.File(fname, "w") as f:
            grp = f.create_group("gstlal_p_of_instruments")
            grp.attrs["snr_thresh"] = self.snr_thresh
            grp.attrs["hmin"] = self.hmin
            grp.attrs["hmax"] = self.hmax
            grp.attrs["nbins"] = self.nbins
            grp.attrs["instruments"] = ",".join(self.instruments)
            for combo in self.histograms:
                grp.create_dataset(
                    ",".join(combo),
                    data=self.histograms[combo].array,
                    compression="gzip",
                )

    @staticmethod
    def from_hdf5(fname, other_fnames=[], **kwargs):
        """
        Read data from a file so that you don't have to remake it from scratch
        """
        with h5py.File(fname, "r") as f:
            grp = f["gstlal_p_of_instruments"]
            snr_thresh = grp.attrs["snr_thresh"]
            hmin = grp.attrs["hmin"]
            hmax = grp.attrs["hmax"]
            nbins = int(grp.attrs["nbins"])
            instruments_attr = grp.attrs["instruments"]
            if isinstance(instruments_attr, bytes):
                instruments_attr = instruments_attr.decode("utf-8")
            instruments = tuple(sorted(instruments_attr.split(",")))
            histograms = {}
            bins = []
            combos = instrument_combos(instruments, min_instruments=1)
            for i in range(len(instruments) - 1):
                bins.append(rate.LogarithmicBins(hmin, hmax, nbins))
            for combo in combos:
                histograms[combo] = rate.BinnedArray(rate.NDBins(bins))
                histograms[combo].array[:] = numpy.array(grp[",".join(combo)])[:]

        if len(other_fnames) > 0:
            for fn in other_fnames:
                with h5py.File(fn, "r") as f:
                    grp = f["gstlal_p_of_instruments"]
                    for combo in combos:
                        histograms[combo].array[:] += numpy.array(grp[",".join(combo)])[
                            :
                        ]
        norm = numpy.sum(
            [BinnedArray.array[:] for BinnedArray in histograms.values()], axis=0
        )
        for combo in combos:
            histograms[combo].array[:][norm != 0] /= norm[norm != 0]

        return p_of_instruments_given_horizons(
            instruments=instruments,
            snr_thresh=snr_thresh,
            nbins=nbins,
            hmin=hmin,
            hmax=hmax,
            histograms=histograms,
            **kwargs,
        )


#
# =============================================================================
#
#          NOTE OLD CODE!
#   Helper class to wrap dt, dphi, deff ratio PDF and P(Ifos | Horizons)
#
# =============================================================================
#


class InspiralExtrinsics(object):
    """
    Helper class to use preinitialized data for the extrinsic parameter
    calculation. Presently only H,L,V is supported. K could be added by making new
    data files with :py:class:`TimePhaseSNR` and :py:class:`p_of_instruments_given_horizons`.

    This class is used to compute p_of_instruments_given_horizons
    and the probability of getting time phase and snrs from
    a given instrument combination.  The argument min_instruments will be
    used to normalize the p_of_instruments_given_horizons to set the probability of
    a combination with fewer than min_instruments to be 0.

    >>> IE = InspiralExtrinsics()
    >>> IE.p_of_instruments_given_horizons(("H1","L1"), {"H1":200, "L1":200})
    0.36681567679586446
    >>> IE.p_of_instruments_given_horizons(("H1","L1"), {"H1":20, "L1":200})
    0.0021601523270060085
    >>> IE.p_of_instruments_given_horizons(("H1","L1"), {"H1":200, "L1":200, "V1":200})
    0.14534898937680402

    >>> IE.p_of_instruments_given_horizons(("H1","L1"), {"H1":200, "L1":200, "V1":200}) + IE.p_of_instruments_given_horizons(("H1","V1"), {"H1":200, "L1":200, "V1":200}) + IE.p_of_instruments_given_horizons(("L1","V1"), {"H1":200, "L1":200, "V1":200}) + IE.p_of_instruments_given_horizons(("H1","L1","V1"), {"H1":200, "L1":200, "V1":200})
    1.0

    >>> IE.time_phase_snr({"H1":0.001, "L1":0.0, "V1":0.004}, {"H1":1.3, "L1":4.6, "V1":5.3}, {"H1":20, "L1":20, "V1":4}, {"H1":200, "L1":200, "V1":50})
    array([  1.01240596e-06], dtype=float32)
    >>> IE.time_phase_snr({"H1":0.001, "L1":0.0, "V1":0.004}, {"H1":1.3, "L1":1.6, "V1":5.3}, {"H1":20, "L1":20, "V1":4}, {"H1":200, "L1":200, "V1":50})
    array([  1.47201028e-15], dtype=float32)

    The total probability would be the product, e.g.,

    >>> IE.time_phase_snr({"H1":0.001, "L1":0.0, "V1":0.004}, {"H1":1.3, "L1":4.6, "V1":5.3}, {"H1":20, "L1":20, "V1":8}, {"H1":200, "L1":200, "V1":200}) * IE.p_of_instruments_given_horizons(("H1","L1","V1"), {"H1":200, "L1":200, "V1":200})
    array([  2.00510986e-08], dtype=float32)

    See the following for more details:

    * :py:class:`TimePhaseSNR`
    * :py:class:`p_of_instruments_given_horizons`
    """

    # Default class vars
    p_of_ifos = {}
    time_phase_snr = None

    def __init__(
        self, instruments=("H1", "K1", "L1", "V1"), min_instruments=1, filename=None
    ):
        # Load class data products if not already loaded
        self._setup_class_data()

        #
        # NOTE every instance will repeat this min_instruments
        # normalization.  Therefore different min_instruments are not
        # supported in the same process. You will get incorrect
        # results.
        #
        self.min_instruments = min_instruments
        # remove combinations less than min instruments and renormalize
        for pofI in self.p_of_ifos.values():
            total = numpy.zeros(list(pofI.histograms.values())[0].array.shape)
            for combo in list(pofI.histograms.keys()):
                if len(combo) < self.min_instruments:
                    del pofI.histograms[combo]
                else:
                    total += pofI.histograms[combo].array
            for combo in pofI.histograms:
                pofI.histograms[combo].array /= total
            pofI.mkinterp()

        # load time phase snr if not already available
        self.load_time_phase_snr(filename, instruments=instruments)

    @classmethod
    def _data_available(cls) -> bool:
        """Check if the data is available"""
        return list(sorted(cls.p_of_ifos.keys())) == list(
            sorted(
                [
                    "HKLV",
                    "HLV",
                    "HKV",
                    "HKL",
                    "KLV",
                    "HL",
                    "HV",
                    "LV",
                    "HK",
                    "KL",
                    "KV",
                ]
            )
        )

    @classmethod
    def _setup_class_data(cls):
        """This method sets the values of the class variables,
        including p_of_ifos. This is done to avoid reading data
        on import while still achieving the desired caching behavior.
        """
        # Only setup the data once per process
        if not cls._data_available():

            # Check data available before loading
            if not data.is_data_available():
                warnings.warn(
                    "Cannot setup InspiralExtrinsics class data: data is not available"
                )
                return

            # HKLV
            cls.p_of_ifos[IfoCombo.HKLV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1K1L1V1_P_INST_G_H_D)
            )

            # HLV
            cls.p_of_ifos[IfoCombo.HLV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1L1V1_P_INST_G_H_D)
            )

            # HKV
            cls.p_of_ifos[IfoCombo.HKV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1K1V1_P_INST_G_H_D)
            )

            # HKL
            cls.p_of_ifos[IfoCombo.HKL] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1K1L1_P_INST_G_H_D)
            )

            # KLV
            cls.p_of_ifos[IfoCombo.KLV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_K1L1V1_P_INST_G_H_D)
            )

            # HL
            cls.p_of_ifos[IfoCombo.HL] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1L1_P_INST_G_H_D)
            )

            # HV
            cls.p_of_ifos[IfoCombo.HV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1V1_P_INST_G_H_D)
            )

            # LV
            cls.p_of_ifos[IfoCombo.LV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_L1V1_P_INST_G_H_D)
            )

            # HK
            cls.p_of_ifos[IfoCombo.HK] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_H1K1_P_INST_G_H_D)
            )

            # KL
            cls.p_of_ifos[IfoCombo.KL] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_K1L1_P_INST_G_H_D)
            )

            # KV
            cls.p_of_ifos[IfoCombo.KV] = p_of_instruments_given_horizons.from_hdf5(
                data.get_data_file_path(data.FILE_K1V1_P_INST_G_H_D)
            )

    def p_of_instruments_given_horizons(self, instruments, horizons):
        horizons = dict((k, v) for k, v in horizons.items() if v != 0)
        # if only one instrument is on the probability is 1.0
        if set(horizons) & set(instruments) != set(instruments):
            raise ValueError(
                "A trigger exists for a detector with zero horizon distance"
            )
        if len(horizons) == 1:
            return 1.0
        on_ifos = tuple(sorted(horizons.keys()))
        return self.p_of_ifos[on_ifos](instruments, horizons)

    @classmethod
    def load_time_phase_snr(cls, filename=None, instruments=("H1", "K1", "L1", "V1")):
        if not cls.time_phase_snr:
            if filename is not None:
                cls.time_phase_snr = TimePhaseSNR.from_hdf5(
                    filename, instruments=instruments
                )
            else:
                cls.time_phase_snr = TimePhaseSNR.from_hdf5(
                    os.path.join(data.get_data_root_path(), "inspiral_dtdphi_pdf.h5"),
                    instruments=instruments,
                )
