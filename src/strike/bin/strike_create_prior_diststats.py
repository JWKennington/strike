#!/usr/bin/env python3
#
# Copyright (C) 2010--2014  Kipp Cannon, Chad Hanna
# Copyright (C) 2024 Leo Tsukada
#
# This program is free software; you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation; either version 2 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General
# Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
#

### A program to create some prior likelihood data to seed an offline analysis

#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#


from optparse import OptionParser
import numpy
import scipy
from collections import defaultdict
import warnings

from ligo.lw import ligolw
from ligo.lw import lsctables
from ligo.lw import array as ligolw_array
from ligo.lw import param as ligolw_param
from ligo.lw import utils as ligolw_utils
from ligo.lw.utils import process as ligolw_process
from lal.utils import CacheEntry

from sgnl import svd_bank

from strike.stats import likelihood_ratio
from strike.stats import far


@ligolw_array.use_in
@ligolw_param.use_in
@lsctables.use_in
class LIGOLWContentHandler(ligolw.LIGOLWContentHandler):
    pass


__author__ = "Leo Tsukada <leo.tsukada@ligo.org>"
__version__ = "git id %s" % ""  # FIXME
__date__ = ""  # FIXME


#
# =============================================================================
#
#                                 Command Line
#
# =============================================================================
#


def parse_command_line():
    parser = OptionParser(version="Name: %%prog\n%s" % "")  # FIXME
    parser.add_option("-v", "--verbose", action="store_true", help="Be verbose.")
    # FIXME:  default must be identical to gstlal_inspiral's default
    parser.add_option(
        "--coincidence-threshold",
        metavar="value",
        type="float",
        default=0.005,
        help="Set the coincidence window in seconds (default = 0.005).  The light-travel time between instruments will be added automatically in the coincidence test.",
    )
    # FIXME:  default must be identical to gstlal_inspiral's default
    parser.add_option(
        "--min-instruments",
        metavar="count",
        type="int",
        default=2,
        help="Set the minimum number of instruments that must contribute triggers to form a candidate (default = 2).",
    )
    parser.add_option(
        "--write-likelihood",
        metavar="filename",
        help="Write merged raw likelihood data to this file.",
    )
    parser.add_option(
        "--seed-likelihood",
        metavar="filename",
        help="Start with a likelihood file and only update certain components. This is incompatible with --coincidence-threshold, --min-instruments, --instrument, and --background-prior so these options will be ignored",
    )
    parser.add_option(
        "--instrument",
        action="append",
        help="Append to a list of instruments to create dist stats for.  List must be whatever instruments you intend to analyze.",
    )
    parser.add_option(
        "-p",
        "--background-prior",
        metavar="N",
        default=1,
        type="float",
        help="Include an exponential background prior with the maximum bin count = N, default 1",
    )
    parser.add_option(
        "--svd-file",
        metavar="filename",
        action="append",
        default=[],
        help="The SVD file to read the template ids from. Can be given multiple times.",
    )
    parser.add_option(
        "--mass-model-file",
        metavar="filename",
        help="The mass model file to read from (hdf5 format)",
    )
    parser.add_option(
        "--dtdphi-file",
        metavar="filename",
        help="dtdphi snr ratio pdfs to read from (hdf5 format). Default passed by gstlal_inspiral_pipe, but not when run as a standalone program.",
    )
    parser.add_option(
        "--idq-file", metavar="filename", help="idq glitch file (hdf5 format)"
    )
    parser.add_option(
        "--mismatch-min",
        metavar="float",
        default=0.001,
        type="float",
        help="Set minimum mismatch factor for chisq signal model. (default = 0.001)",
    )
    parser.add_option(
        "--mismatch-max",
        metavar="float",
        default=0.3,
        type="float",
        help="Set maximum mismatch factor for chisq signal model. (default = 0.3)",
    )
    options, filenames = parser.parse_args()

    process_params = dict(options.__dict__)

    if filenames:
        raise ValueError(
            "unrecognized arguments after options: %s" % " ".join(filenames)
        )

    template_ids = []
    horizon_factors = {}
    lambda_eta_sums_label = (
        "lambda_sum",
        "lambdasq_sum",
        "lambda_etasq_sum",
        "lambdasq_etasq_sum",
    )
    lambda_eta_sums_median = {
        label: defaultdict(dict) for label in lambda_eta_sums_label
    }

    for n, svd_file in enumerate(options.svd_file):
        if svd_file.endswith("xml") or svd_file.endswith("xml.gz"):
            svd_ifo = CacheEntry.from_T050017(svd_file).observatory
            horizon_factors_ifo = {}
            lambda_eta_sums = {
                "chisq": defaultdict(list),
                "combochisq": defaultdict(list),
            }
            for n, bank in enumerate(
                svd_bank.read_banks(
                    svd_file,
                    contenthandler=LIGOLWContentHandler,
                    verbose=options.verbose,
                )
            ):
                if bank.bank_type != "signal_model":
                    continue
                template_ids += [row.template_id for row in bank.sngl_inspiral_table]
                for i, chisq in enumerate(lambda_eta_sums.keys()):
                    for j, label in enumerate(lambda_eta_sums_label):
                        col_index = str(int(4 * i + j + 2))
                        col = "Gamma%s" % (col_index)
                        lambda_eta_list = [
                            getattr(row, col) for row in bank.sngl_inspiral_table
                        ]
                        if numpy.all(
                            numpy.array(lambda_eta_list == 0)
                        ) and col_index in ("2", "3", "4", "5"):
                            raise ValueError(
                                "Column '%s' in $s is all zero. Check the svd bank config or the column name."
                                % (col, svd_file)
                            )
                        else:
                            lambda_eta_sums[chisq][label] += lambda_eta_list
                horizon_factors_ifo.update(bank.horizon_factors)
            for chisq, lambda_eta_sums_dict in lambda_eta_sums.items():
                for label, lambda_eta_sum in lambda_eta_sums_dict.items():
                    lambda_eta_sums_median[label][chisq][svd_ifo] = numpy.median(
                        lambda_eta_sum
                    )
            horizon_factors.update({svd_ifo: horizon_factors_ifo})
        else:
            raise ValueError("svd file cannot be read")

    if options.seed_likelihood:
        warnings.warn(
            "--seed-likelihood given, the following options  will be ignored: --coincidence-threshold, --min-instruments, --instrument, and --background-prior"
        )
        options.coincidence_threshold = None
        options.min_instruments = None
        options.instrument = None
        options.background_prior = None
    else:
        if not options.instrument:
            raise ValueError("must specify at least one --instrument")
        options.instrument = set(options.instrument)
        if options.min_instruments < 1:
            raise ValueError("--min-instruments must be >= 1")
        if options.min_instruments > len(options.instrument):
            raise ValueError(
                "--min-instruments is greater than the number of unique --instrument's"
            )

    return (
        options,
        process_params,
        filenames,
        template_ids,
        horizon_factors,
        lambda_eta_sums_median,
    )


#
# =============================================================================
#
#                                     Main
#
# =============================================================================
#


def main():
    #
    # command line
    #

    (
        options,
        process_params,
        filenames,
        template_ids,
        horizon_factors,
        lambda_eta_sums_median,
    ) = parse_command_line()

    #
    # Either make a new file or use a seed which contains background data from a real analysis
    #

    #
    # initialize output document (records process start time),
    # create parameter distribution priors, and
    #

    xmldoc = ligolw.Document()
    xmldoc.appendChild(ligolw.LIGO_LW())
    process = ligolw_process.register_to_xmldoc(
        xmldoc,
        "strike_create_prior_diststats",
        instruments=options.instrument,
        paramdict=process_params,
    )

    if not options.seed_likelihood:
        #
        # add the denominator if starting from scratch
        #
        rankingstat = likelihood_ratio.LnLikelihoodRatio(
            template_ids=template_ids,
            instruments=options.instrument,
            min_instruments=options.min_instruments,
            population_model_file=options.mass_model_file,
            dtdphi_file=options.dtdphi_file,
            delta_t=options.coincidence_threshold,
            horizon_factors=horizon_factors,
            idq_file=options.idq_file,
        )
    else:
        #
        # Otherwise we have a seed and we will only overide signal options for e.g., a rerank
        #
        rankingstat, _ = far.parse_likelihood_control_doc(
            far.ligolw_utils.load_filename(
                options.seed_likelihood,
                verbose=options.verbose,
                contenthandler=far.RankingStat.LIGOLWContentHandler,
            )
        )
        if options.mass_model_file is not None:
            rankingstat.population_model_file = options.mass_model_file
        if options.dtdphi_file is not None:
            rankingstat.dtdphi_file = options.dtdphi_file
        if options.idq_file is not None:
            rankingstat.idq_file = options.idq_file

    #
    # Add the signal model
    #

    mismatch_range = (options.mismatch_min, options.mismatch_max)
    rankingstat.terms["P_of_SNR_chisq"].add_snr_chisq_signal_model(
        lambda_sum=lambda_eta_sums_median["lambda_sum"],
        lambdasq_sum=lambda_eta_sums_median["lambdasq_sum"],
        lambda_etasq_sum=lambda_eta_sums_median["lambda_etasq_sum"],
        lambdasq_etasq_sum=lambda_eta_sums_median["lambdasq_etasq_sum"],
        mismatch_range=mismatch_range,
        verbose=options.verbose,
    )

    #
    # record results in output file
    #

    far.gen_likelihood_control_doc(xmldoc, rankingstat, None)

    #
    # done
    #

    process.set_end_time_now()
    ligolw_utils.write_filename(
        xmldoc, options.write_likelihood, verbose=options.verbose
    )
