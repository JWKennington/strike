"""Modules for sampling from noise model and FAR calculation"""

# Copyright (C) 2011--2014  Kipp Cannon, Chad Hanna, Drew Keppel
# Copyright (C) 2013  Jacob Peoples
# Copyright (C) 2024 Leo Tsukada, Prathamesh Joshi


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
import multiprocessing
import random
import sys
import time
from functools import partial

import numpy
import scipy
from igwn_ligolw import array as ligolw_array
from igwn_ligolw import ligolw, lsctables
from igwn_ligolw import param as ligolw_param
from igwn_ligolw import utils as ligolw_utils

# from igwn_ligolw.utils import process as ligolw_process
from igwn_segments import utils as segmentsUtils
from scipy import interpolate
from tqdm import tqdm

from strike import stats as gstlalstats
from strike import utilities as strikeutils
from strike.plots import stats as plotstats
from strike.stats import likelihood_ratio, rate

LIGOLW_BASE_NAME = "strike_stats"

#
# =============================================================================
#
#                       False Alarm Book-Keeping Object
#
# =============================================================================
#


def binned_log_likelihood_ratio_rates_from_samples(
    signal_lr_lnpdf, noise_lr_lnpdf, samples, nsamples
):
    """
    Populate signal and noise BinnedLnPDF densities from a sequence of
    samples (which can be a generator).  The first nsamples elements
    from the sequence are used.  The samples must be a sequence of
    three-element tuples (or sequences) in which the first element is a
    value of the ranking statistic (likelihood ratio) and the second
    and third elements the logs of the probabilities of obtaining that
    value of the ranking statistic in the signal and noise populations
    respectively.
    """
    exp = math.exp
    isnan = math.isnan
    signal_lr_lnpdf_count = signal_lr_lnpdf.count
    noise_lr_lnpdf_count = noise_lr_lnpdf.count
    for ln_lamb, lnP_signal, lnP_noise in itertools.islice(samples, nsamples):
        if isnan(ln_lamb):
            raise ValueError("encountered NaN likelihood ratio")
        if isnan(lnP_signal) or isnan(lnP_noise):
            raise ValueError(
                "encountered NaN signal or noise model probability densities"
            )
        signal_lr_lnpdf_count[ln_lamb,] += exp(lnP_signal)
        noise_lr_lnpdf_count[ln_lamb,] += exp(lnP_noise)


#
# Class to compute ranking statistic PDFs for background-like and
# signal-like populations
#


class RankingStatPDF(object):
    igwn_ligolw_name_suffix = "strike_rankingstatpdf"
    extinction_fitting_limits = (1 / 2.0, 1 / 100.0)
    # extinction curve fitting is done for the range of LRs
    # corresponding to the 1/2 and 1/100 point of the zl CCDF

    #
    # Default content handler for loading LnLikelihoodRatio objects from XML
    # documents
    #

    @ligolw_array.use_in
    @ligolw_param.use_in
    @lsctables.use_in
    class LIGOLWContentHandler(ligolw.LIGOLWContentHandler):
        pass

    @staticmethod
    def density_estimate(lnpdf, name, kernel=None):
        """
        For internal use only.
        """
        if kernel is None:
            kernel = rate.gaussian_window(4.0)
        assert not numpy.isnan(
            lnpdf.array
        ).any(), f"{name} log likelihood ratio PDF contain NaNs"
        rate.filter_array(lnpdf.array, kernel)

    @staticmethod
    def binned_log_likelihood_ratio_rates_from_samples_wrapper(
        queue, signal_lr_lnpdf, noise_lr_lnpdf, samples, nsamples
    ):
        """
        For internal use only.
        """
        try:
            # want the forked processes to use different random
            # number sequences, so we re-seed Python and
            # numpy's random number generators here in the
            # wrapper in the hope that that takes care of it
            random.seed()
            numpy.random.seed()
            binned_log_likelihood_ratio_rates_from_samples(
                signal_lr_lnpdf, noise_lr_lnpdf, samples, nsamples
            )
            queue.put((signal_lr_lnpdf.array, noise_lr_lnpdf.array))
        except ValueError:
            queue.put((None, None))
            raise

    def __init__(
        self,
        rankingstat,
        signal_noise_pdfs=None,
        nsamples=2**24,
        nthreads=8,
        verbose=False,
    ):
        #
        # initialize binnings
        #

        self.noise_lr_lnpdf = rate.BinnedLnPDF(
            rate.NDBins((rate.atan_bins(0.0, 110.0, 6000),))
        )
        self.signal_lr_lnpdf = rate.BinnedLnPDF(
            rate.NDBins((rate.atan_bins(0.0, 110.0, 6000),))
        )
        self.zero_lag_lr_lnpdf = rate.BinnedLnPDF(
            rate.NDBins((rate.atan_bins(0.0, 110.0, 6000),))
        )

        #
        # bailout out used by .from_xml() class method to get an
        # uninitialized instance
        #

        if rankingstat is None:
            return

        self.segments = segmentsUtils.vote(
            rankingstat.segmentlists.values(), rankingstat.min_instruments
        )
        self.instruments = rankingstat.instruments
        if rankingstat.template_ids is None:
            raise ValueError(
                "cannot be initialized from a RankingStat that is not for a "
                "specific set of templates"
            )
        self.template_ids = rankingstat.template_ids

        # the sum of noise counts may change due to first-round-extinction,
        # so store the sum of counts before extinction in a different variable.
        # This will be used for checking the health of the PDF
        self.noise_counts_before_extinction = 0

        #
        # bailout used by codes that want all-zeros histograms
        #

        if not nsamples:
            return

        #
        # run importance-weighted random sampling to populate
        # binnings.
        #

        if signal_noise_pdfs is None:
            signal_noise_pdfs = rankingstat

        nthreads = int(nthreads)
        assert nthreads >= 1
        if nthreads > 1:
            threads = []
            for _ in range(nthreads):
                assert nsamples // nthreads >= 1
                q = multiprocessing.SimpleQueue()
                n_samples_thread = nsamples // nthreads
                p = multiprocessing.Process(
                    target=partial(
                        self.binned_log_likelihood_ratio_rates_from_samples_wrapper,
                        q,
                        self.signal_lr_lnpdf,
                        self.noise_lr_lnpdf,
                        rankingstat.ln_lr_samples(
                            rankingstat.random_params_gen(), signal_noise_pdfs
                        ),
                        n_samples_thread,
                    )
                )
                p.start()
                threads.append((p, q))
                nsamples -= nsamples // nthreads
                nthreads -= 1
                # sleep a bit to help random number seeds change
                time.sleep(1.5)
            while threads:
                p, q = threads.pop(0)
                if p.exitcode:
                    raise Exception("sampling thread failed")
                signal_counts, noise_counts = q.get()
                self.signal_lr_lnpdf.array += signal_counts
                self.noise_lr_lnpdf.array += noise_counts
                p.join()
        else:
            import queue

            q = queue.Queue()
            self.binned_log_likelihood_ratio_rates_from_samples_wrapper(  # noqa : E501
                q,
                self.signal_lr_lnpdf,
                self.noise_lr_lnpdf,
                rankingstat.ln_lr_samples(
                    rankingstat.random_params_gen(), signal_noise_pdfs
                ),
                nsamples=nsamples,
            )
            signal_counts, noise_counts = q.get()
            self.signal_lr_lnpdf.array += signal_counts
            self.noise_lr_lnpdf.array += noise_counts

        if verbose:
            print("done computing ranking statistic PDFs", file=sys.stderr)

        #
        # apply density estimation kernels to counts
        #

        self.density_estimate(self.noise_lr_lnpdf, "noise model")
        self.density_estimate(self.signal_lr_lnpdf, "signal model")

        #
        # set the total sample count in the noise and signal
        # ranking statistic histogram equal to the total expected
        # count of the respective events from the experiment.  this
        # information is required so that when adding ranking
        # statistic PDFs in our .__iadd__() method they are
        # combined with the correct relative weights, so that
        # .__iadd__() has the effect of marginalizing the
        # distribution over the experiments being combined.
        #

        self.noise_lr_lnpdf.array *= (
            sum(rankingstat.candidate_count_model(noise_or_signal="noise").values())
            / self.noise_lr_lnpdf.array.sum()
        )
        self.noise_lr_lnpdf.normalize()
        self.signal_lr_lnpdf.array *= (
            rankingstat.candidate_count_model(noise_or_signal="signal")
            / self.signal_lr_lnpdf.array.sum()
        )
        self.signal_lr_lnpdf.normalize()
        self.noise_counts_before_extinction = self.noise_lr_lnpdf.array.sum()

    def copy(self):
        new = self.__class__(None)
        new.noise_lr_lnpdf = self.noise_lr_lnpdf.copy()
        new.signal_lr_lnpdf = self.signal_lr_lnpdf.copy()
        new.zero_lag_lr_lnpdf = self.zero_lag_lr_lnpdf.copy()
        new.segments = type(self.segments)(self.segments)
        new.template_ids = self.template_ids
        new.noise_counts_before_extinction = self.noise_counts_before_extinction
        return new

    def create_plots(
        self,
        zerolag_stats=None,
        is_open_box=True,
        save=False,
        savedir="",
        seg=None,
        output_format="png",
        verbose=False,
    ):
        figs_dict = {}
        if seg is None:
            seg = self.segments.extent()
        fapfar = FAPFAR(self)
        if zerolag_stats is not None:
            # NOTE : add plotting method name to populate more zerolag-related
            # plots
            plot_types = ("plot_rate_vs_ifar", "plot_rate_vs_lnlr")
            for plot_type in plot_types:
                plot_func = getattr(plotstats, plot_type)
                zerolag_key = plot_type.split("_")[-1]
                filename = plot_type.upper()
                if is_open_box:
                    filename += "_OPEN_BOX"
                plotname = strikeutils.T050017_filename(
                    "".join(sorted(self.instruments)),
                    filename,
                    seg,
                    output_format,
                    path=savedir,
                )
                fig = plot_func(
                    zerolag_stats[zerolag_key], fapfar, is_open_box=is_open_box
                )
                figs_dict[plotname] = fig
                if verbose:
                    print(f"Generating {plotname} ...")
                if save:
                    fig.savefig(plotname)
                    if verbose:
                        print(f"Saving {plotname} ...")
        return figs_dict

    def collect_zero_lag_rates(self, database):

        # FIXME : at that moment, there is no time slide table. We might revisit
        # this later. It is likely that the mapping in get_events() needs to be
        # modified and nothing here should change.
        for event in database.get_events():
            ln_likelihood_ratio = event["event"]["likelihood"]
            template_id = event["trigger"][0]["_filter_id"]
            assert ln_likelihood_ratio is not None, (
                "null likelihood ratio encountered.  "
                "probably coincs have not been ranked"
            )
            if template_id not in self.template_ids:
                raise ValueError(
                    "zero-lag candidate encountered with template ID not for this "
                    "RankingStatPDF"
                )
            self.zero_lag_lr_lnpdf.count[ln_likelihood_ratio,] += 1.0
        self.zero_lag_lr_lnpdf.normalize()

    def density_estimate_zero_lag_rates(self):
        # apply density estimation preserving total count, then
        # normalize PDF
        count_before = self.zero_lag_lr_lnpdf.array.sum()
        # FIXME:  should .normalize() be able to handle NaN?
        if count_before:
            self.density_estimate(self.zero_lag_lr_lnpdf, "zero lag")
            self.zero_lag_lr_lnpdf.array *= (
                count_before / self.zero_lag_lr_lnpdf.array.sum()
            )
        self.zero_lag_lr_lnpdf.normalize()

    def __iadd__(self, other):
        self.noise_lr_lnpdf += other.noise_lr_lnpdf
        self.noise_lr_lnpdf.normalize()
        self.signal_lr_lnpdf += other.signal_lr_lnpdf
        self.signal_lr_lnpdf.normalize()
        self.zero_lag_lr_lnpdf += other.zero_lag_lr_lnpdf
        self.zero_lag_lr_lnpdf.normalize()
        # FIXME:  now that we know what templates this is for, we
        # could conceivably impose a policy that if the segments
        # overlap then the templates must be different, and if the
        # templates are the same then the segments must be disjoint
        self.segments += other.segments
        self.template_ids = numpy.union1d(self.template_ids, other.template_ids)
        self.noise_counts_before_extinction += other.noise_counts_before_extinction
        return self

    def ready_for_extinction(self):
        # ensure we have sufficient zerolag and noise samples before attempting
        # the extinction curve fit. none of the checks below should evaluate to
        # True even with a small amount of zerolag and noise samples. They should
        # only evaluate to True at the start of an online analysis
        bg = self.noise_lr_lnpdf.copy().array
        fg = self.zero_lag_lr_lnpdf.copy().array
        bg[:10] = 0.0
        fg[:10] = 0.0
        if fg.sum() == 0 or bg.sum() == 0:
            return False

        fg_ccdf = numpy.cumsum(fg[::-1])[::-1]
        ix_min = (fg_ccdf < fg_ccdf[0] * self.extinction_fitting_limits[0]).argmax()
        ix_max = (fg_ccdf < fg_ccdf[0] * self.extinction_fitting_limits[1]).argmax()
        if ix_min == ix_max:
            return False

        if fg[ix_min : ix_max + 1].sum() == 0 or bg[ix_min : ix_max + 1].sum() == 0:
            return False

        if (fg_ccdf[ix_min : ix_max + 1] == 0).any():
            # log will evaluate to -inf, and the curve fitting will crash
            return False

        return True

    def new_with_extinction(self, verbose=False):
        self = self.copy()

        x = self.noise_lr_lnpdf.bins[0].centres()
        assert (x == self.zero_lag_lr_lnpdf.bins[0].centres()).all()

        # FIXME: Add comprehensive explanation about the extinction model

        bg = self.noise_lr_lnpdf.array
        fg = self.zero_lag_lr_lnpdf.array

        # zero out the beginning bins of each because they are notoriously
        # bad and should just be ignored
        bg[:10] = 0.0
        fg[:10] = 0.0

        # fitting is done between ix_min and ix_max
        fg_ccdf = numpy.cumsum(fg[::-1])[::-1]
        ix_min = (fg_ccdf < fg_ccdf[0] * self.extinction_fitting_limits[0]).argmax()
        ix_max = (fg_ccdf < fg_ccdf[0] * self.extinction_fitting_limits[1]).argmax()

        bgtotal = bg[ix_min : ix_max + 1].sum()
        bg_ccdf = numpy.cumsum(bg[::-1])[::-1] / bgtotal

        # define a function for the extincted bg for scipy.optimize.curve_fit to call
        def bg_ccdf_extinct_func(idx, c, A):
            return numpy.log(A * bgtotal / c) + numpy.log1p(
                -numpy.exp(-1 * bg_ccdf[idx] * c)
            )

        # find the best fit c for extinction
        c = scipy.optimize.curve_fit(
            bg_ccdf_extinct_func,
            range(ix_min, ix_max + 1),
            numpy.log(fg_ccdf[ix_min : ix_max + 1]),
            bounds=[0, numpy.inf],
            sigma=numpy.sqrt(1 / (bg_ccdf[ix_min : ix_max + 1] * bgtotal)),
        )  # , maxfev = 5000)
        if verbose:
            print(
                f"Best value of c is {c[0][0]}, A is {c[0][1]} with covariance {c[1]}",
                file=sys.stderr,
            )

        # calculate the extincted PDF
        bg_pdf_extinct = c[0][1] * bg * numpy.exp(-1 * bg_ccdf * c[0][0])

        self.noise_lr_lnpdf.array = bg_pdf_extinct
        self.noise_lr_lnpdf.normalize()

        return self

    def is_healthy(self, verbose=False):
        # do we believe the PDFs are sufficiently well-defined to
        # compute FAPs and FARs?
        health = min(
            self.noise_counts_before_extinction / 1000000.0,
            self.zero_lag_lr_lnpdf.array.sum() / 1000.0,
        )
        with tqdm(
            desc="ranking stat. health",
            total=1.0,
            bar_format="{l_bar}{bar}",
            disable=not verbose,
        ) as pbar:
            pbar.update(health)
        return health >= 1.0

    @classmethod
    def get_xml_root(cls, xml, name, suffix=None):
        """
        Sub-classes can use this in their overrides of the
        .from_xml() method to find the root element of the XML
        serialization.
        """
        if suffix is None:
            suffix = cls.igwn_ligolw_name_suffix
        name = f"{name}:{suffix}"
        xml = [
            elem
            for elem in xml.getElementsByTagName(ligolw.LIGO_LW.tagName)
            if elem.hasAttribute("Name") and elem.Name == name
        ]
        if len(xml) != 1:
            raise ValueError(
                "XML tree must contain exactly one %s element named %s"
                % (ligolw.LIGO_LW.tagName, name)
            )
        return xml[0]

    @classmethod
    def from_xml(cls, xml, name, suffix=None):
        # find the root of the XML tree containing the
        # serialization of this object
        xml = cls.get_xml_root(xml, name, suffix)
        # create a mostly uninitialized instance
        self = cls(None)
        # populate from XML
        self.noise_lr_lnpdf = rate.BinnedLnPDF.from_xml(xml, "noise_lr_lnpdf")
        self.signal_lr_lnpdf = rate.BinnedLnPDF.from_xml(xml, "signal_lr_lnpdf")
        self.zero_lag_lr_lnpdf = rate.BinnedLnPDF.from_xml(xml, "zero_lag_lr_lnpdf")
        self.segments = ligolw_param.Param.get_param(xml, "segments").value.strip()
        self.segments = segmentsUtils.from_range_strings(
            self.segments.split(",") if self.segments else [], float
        )

        try:
            self.template_ids = numpy.sort(
                ligolw_array.Array.get_array(xml, "template_ids").array
            )
        except ValueError:
            # for backward compatibility with old file format with
            # template_ids stored as a single string
            self.template_ids = numpy.sort(
                list(
                    frozenset(
                        map(
                            int,
                            ligolw_param.Param.get_param(
                                xml, "template_ids"
                            ).value.split(","),
                        )
                    )
                )
            )
        self.template_ids.flags.writeable = False

        try:
            self.instruments = lsctables.instrumentsproperty.get(
                ligolw_param.Param.get_param(xml, "instruments")
            )
        except ValueError:
            # for backward compatibility with old file format without
            # instruments saved
            self.instruments = frozenset(("H1", "L1", "V1"))

        try:
            self.noise_counts_before_extinction = ligolw_param.Param.get_param(
                xml, "noise_counts_before_extinction"
            ).value
        except ValueError:
            # the PDF was using the old extinction model
            # in which case noise_counts_before_extinction
            # is the same as the sum of the noise array
            self.noise_counts_before_extinction = self.noise_lr_lnpdf.array.sum()
        xml.unlink()
        return self

    def to_xml(self, name=LIGOLW_BASE_NAME):
        # do not allow ourselves to be written to disk without our
        # PDFs' internal normalization metadata being up to date
        self.noise_lr_lnpdf.normalize()
        self.signal_lr_lnpdf.normalize()
        self.zero_lag_lr_lnpdf.normalize()

        root = ligolw.Document()
        xml = ligolw.LIGO_LW({"Name": f"{name}:{self.igwn_ligolw_name_suffix}"})
        xml.appendChild(self.noise_lr_lnpdf.to_xml("noise_lr_lnpdf"))
        xml.appendChild(self.signal_lr_lnpdf.to_xml("signal_lr_lnpdf"))
        xml.appendChild(self.zero_lag_lr_lnpdf.to_xml("zero_lag_lr_lnpdf"))
        xml.appendChild(
            ligolw_param.Param.from_pyvalue(
                "segments", ",".join(segmentsUtils.to_range_strings(self.segments))
            )
        )
        xml.appendChild(ligolw_array.Array.build("template_ids", self.template_ids))
        xml.appendChild(
            ligolw_param.Param.from_pyvalue(
                "noise_counts_before_extinction",
                int(self.noise_counts_before_extinction),
            )
        )
        root.appendChild(xml)

        return root

    @classmethod
    def load(cls, url, verbose=False, gstlal=False):
        """
        Wrapper to "do the right thing" and load a single class from a file on disk
        """
        xmldoc = ligolw_utils.load_url(
            url, verbose=verbose, contenthandler=cls.LIGOLWContentHandler
        )
        if gstlal:
            out = cls.from_xml(
                xmldoc, "gstlal_inspiral_likelihood", "gstlal_inspiral_rankingstatpdf"
            )
        else:
            out = cls.from_xml(xmldoc, LIGOLW_BASE_NAME)
        xmldoc.unlink()
        return out

    def save(self, url, process_name=None, process_params=None, verbose=False):
        xmldoc = self.to_xml()
        if process_name is not None and process_params is not None:
            process = ligolw.Document.register_process(
                xmldoc, process_name, process_params
            )
            process.set_end_time_now()
        ligolw_utils.write_url(xmldoc, url, verbose=verbose)
        xmldoc.unlink()

    def save_fileobj(self, fileobj, process_name=None, process_params=None):
        xmldoc = self.to_xml()
        if process_name is not None and process_params is not None:
            process = ligolw.Document.register_process(
                xmldoc, process_name, process_params
            )
            process.set_end_time_now()
        ligolw_utils.write_fileobj(xmldoc, fileobj)
        xmldoc.unlink()


#
# Class to compute false-alarm probabilities and false-alarm rates from
# ranking statistic PDFs
#


class FAPFAR(object):
    def __init__(self, rankingstatpdf):
        # input checks
        if not rankingstatpdf.zero_lag_lr_lnpdf.array.any():
            raise ValueError("RankingStatPDF's zero-lag counts are all zero")

        # save the livetime
        self.livetime = float(abs(rankingstatpdf.segments))

        # set the rate normalization LR threshold to be the lower
        # index of extinction fitting. NOTE: this is a hack to
        # work around the extinction model's inability to model the
        # rate of extremly low significance events.  if the
        # extinction model can ever be made to model the observed
        # candidate rate at all ranking statistic values then this
        # threshold nonsense can be removed.  NOTE: some candidates
        # are rejected by the ranking statistic, causing there to
        # be a spike in the zero-lag density at ln L = -inf.  if
        # enough candidates get rejected this spike becomes the
        # mode of the PDF.  .new_with_extinction() above has a hack
        # to work around this in its noise mode fitting code, which
        # we need to reproduce here when picking the threshold
        # above which we believe the noise model to be correct
        zl = rankingstatpdf.zero_lag_lr_lnpdf.copy()
        zl.array[:10] = 0.0
        zl_ccdf = numpy.cumsum(zl.array[::-1])[::-1]
        ix_min = (
            zl_ccdf < zl_ccdf[0] * RankingStatPDF.extinction_fitting_limits[0]
        ).argmax()
        rate_normalization_lr_threshold = zl.centres()[0][ix_min]

        # record trials factor, with safety checks
        counts = rankingstatpdf.zero_lag_lr_lnpdf.count
        assert not numpy.isnan(
            counts.array
        ).any(), "zero lag log likelihood ratio counts contain NaNs"
        assert (
            counts.array >= 0.0
        ).all(), "zero lag log likelihood ratio rates contain negative values"
        self.count_above_threshold = counts[rate_normalization_lr_threshold:,].sum()

        # get noise model ranking stat values and event counts from
        # bins
        threshold_index = rankingstatpdf.noise_lr_lnpdf.bins[0][
            rate_normalization_lr_threshold
        ]
        ranks = rankingstatpdf.noise_lr_lnpdf.bins[0].lower()[threshold_index:]
        counts = rankingstatpdf.noise_lr_lnpdf.array[threshold_index:]
        assert not numpy.isnan(
            counts
        ).any(), "background log likelihood ratio rates contain NaNs"
        assert (
            counts >= 0.0
        ).all(), "background log likelihood ratio rates contain negative values"

        # complementary cumulative distribution function
        ccdf = counts[::-1].cumsum()[::-1]
        ccdf /= ccdf[0]

        # ccdf is P(ranking stat > threshold | a candidate).  we
        # need P(ranking stat > threshold), i.e. need to correct
        # for the possibility that no candidate is present.
        # specifically, the ccdf needs to =1-1/e at the candidate
        # identification threshold, and cdf=1/e at the candidate
        # threshold, in order for FAR(threshold) * livetime to
        # equal the actual observed number of candidates.
        ccdf = gstlalstats.poisson_p_not_0(ccdf)

        # safety checks
        assert not numpy.isnan(
            ranks
        ).any(), "log likelihood ratio coordinates contain NaNs"
        assert not numpy.isinf(
            ranks
        ).any(), "log likelihood ratio coordinates are not all finite"
        assert not numpy.isnan(ccdf).any(), "log likelihood ratio CCDF contains NaNs"
        assert (
            (0.0 <= ccdf) & (ccdf <= 1.0)
        ).all(), "log likelihood ratio CCDF failed to be normalized"

        # record min and max ranks so we know which end of the ccdf
        # to use when we're out of bounds
        self.minrank = ranks[0]
        self.maxrank = ranks[-1]

        # build interpolator.
        self.ccdf_interpolator = interpolate.interp1d(ranks, ccdf)
        self.rank_from_far_interpolator = interpolate.interp1d(
            numpy.log(self.far_from_rank(ranks)),
            ranks,
            bounds_error=False,
            fill_value=(self.maxrank, self.minrank),
        )

    @gstlalstats.assert_probability
    def ccdf_from_rank(self, rank):
        return self.ccdf_interpolator(numpy.clip(rank, self.minrank, self.maxrank))

    def fap_from_rank(self, rank):
        # implements equation (8) from Phys. Rev. D 88, 024025.
        # arXiv:1209.0718.
        return gstlalstats.fap_after_trials(
            self.ccdf_from_rank(rank), self.count_above_threshold
        )

    # FIXME : this is not working as expected. We will revisit this when this
    # needs to be used.
    # def rank_from_fap(self, p, tolerance=1e-6):
    #     """
    #     Inverts .fap_from_rank().  This function is sensitive to
    #     numerical noise for probabilities that are close to 1.  The
    #     tolerance sets the absolute error of the result.
    #     """
    #     assert 0.0 <= p <= 1.0, f"p ({p:g}) is not a valid probability"
    #     lo, hi = self.minrank, self.maxrank
    #     while hi - lo > tolerance:
    #         mid = (hi + lo) / 2.0
    #         mid_fap = self.fap_from_rank(mid)
    #         if p > mid_fap:
    #             # desired rank is below the middle
    #             hi = mid
    #         elif p < mid_fap:
    #             # desired rank is above the middle
    #             lo = mid
    #         else:
    #             # jackpot
    #             return mid
    #     return (hi + lo) / 2.0

    # rank_from_fap.__get__ = numpy.vectorize(  # type: ignore[method-assign]
    #     rank_from_fap, otypes=(numpy.float64,), excluded=(0, 2, "self", "tolerance")
    # )

    def far_from_rank(self, rank):
        # implements equation (B4) of Phys. Rev. D 88, 024025.
        # arXiv:1209.0718.  the return value is divided by T to
        # convert events/experiment to events/second.  "tdp" =
        # true-dismissal probability = 1 - single-event false-alarm
        # probability, the integral in equation (B4)
        log_tdp = numpy.log1p(-self.ccdf_from_rank(rank))
        return self.count_above_threshold * -log_tdp / self.livetime

    def rank_from_far(self, rate):
        """
        Inverts .far_from_rank() using a 1d interpolater
        """
        return numpy.clip(
            self.rank_from_far_interpolator(numpy.log(rate)), self.minrank, self.maxrank
        )

    def assign_fapfars(self, connection):
        # NOTE : This is not used at that moment. We might revisit this in terms
        # of computation efficiency.

        # assign false-alarm probabilities and false-alarm rates
        # FIXME:  abusing false_alarm_rate column to store FAP,
        # move to a false_alarm_probability column??
        def as_float(f):
            def g(x):
                return float(f(x))

            return g

        connection.create_function(
            "fap_from_rankingstat", 1, as_float(self.fap_from_rank)
        )
        connection.create_function(
            "far_from_rankingstat", 1, as_float(self.far_from_rank)
        )
        connection.cursor().execute(
            """
UPDATE
    coinc_inspiral
SET
    false_alarm_rate = (
        SELECT
            fap_from_rankingstat(coinc_event.likelihood)
        FROM
            coinc_event
        WHERE
            coinc_event.coinc_event_id == coinc_inspiral.coinc_event_id
    ),
    combined_far = (
        SELECT
            far_from_rankingstat(coinc_event.likelihood)
        FROM
            coinc_event
        WHERE
            coinc_event.coinc_event_id == coinc_inspiral.coinc_event_id
    )
"""
        )


#
# =============================================================================
#
#                                     I/O
#
# =============================================================================
#


def marginalize_pdf_urls(
    urls, which, ignore_missing_files=False, gstlal=False, verbose=False
):
    """
    Implements marginalization of PDFs in ranking statistic data files.
    The marginalization is over the degree of freedom represented by
    the file collection.  One or both of the candidate parameter PDFs
    and ranking statistic PDFs can be processed, with errors thrown if
    one or more files is missing the required component.
    """
    data = None
    for _, url in enumerate(urls, start=1):
        #
        # load input document andextract PDF objects compute weighted sum of
        # ranking data PDFs
        #

        try:
            if which == "LnLikelihoodRatio":
                if data is None:
                    data = likelihood_ratio.LnLikelihoodRatio.load(
                        url, gstlal=gstlal, verbose=verbose
                    )
                else:
                    data += likelihood_ratio.LnLikelihoodRatio.load(
                        url, gstlal=gstlal, verbose=verbose
                    )
            elif which == "RankingStatPDF":
                if data is None:
                    data = RankingStatPDF.load(url, verbose=verbose)
                else:
                    data += RankingStatPDF.load(url, verbose=verbose)
            else:
                raise ValueError(f"invalid which ({which})")
        except IOError:
            # IOError is raised when an on-disk file is
            # missing.  urllib2.URLError is raised when a URL
            # cannot be loaded, but this is subclassed from
            # IOError so IOError will catch those, too.
            if not ignore_missing_files:
                raise
            if verbose:
                print(
                    f'Could not load "{url}" ... skipping as requested',
                    file=sys.stderr,
                )
            continue

    return data
