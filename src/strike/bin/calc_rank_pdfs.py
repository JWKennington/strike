#!/usr/bin/env python3
#
# Copyright (C) 2010--2015  Kipp Cannon, Chad Hanna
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

### A program to compute the noise probability distributions of likehood ratios for inspiral triggers

#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#


import logging
import os
from argparse import ArgumentParser

from lal.utils import CacheEntry

from strike.stats import far

#
# =============================================================================
#
#                                 Command Line
#
# =============================================================================
#


def parse_command_line():
    parser = ArgumentParser()
    parser.add_argument(
        "-i",
        "--input-likelihood-file",
        metavar="filename",
        action="append",
        default=[],
        nargs="+",
        help="Set the input LIKELIHOOD_RATIO filename. This can be given multiple times, being separated by a space, e.g., --input filename1 filename2 filename3.",
    )
    parser.add_argument(
        "--input-cache",
        metavar="filename",
        help="Also load the LIKELIHOOD_RATIO files listed in this LAL cache.  See lalapps_path2cache for information on how to produce a LAL cache file.",
    )
    parser.add_argument(
        "-o",
        "--output-rankingstatpdf-file",
        metavar="filename",
        help="Write likelihood ratio histograms to this RANK_STAT_PDF file with a XML format.",
    )
    parser.add_argument(
        "--num-samples",
        metavar="N",
        default=2**24,
        type=int,
        help="Construct ranking statistic histograms by drawing this many samples from the ranking statistic generator (default = 2^24).",
    )
    parser.add_argument(
        "-j",
        "--num-cores",
        metavar="cores",
        default=4,
        type=int,
        help="Number of cores to use when constructing ranking statistic histograms (default = 4 cores).",
    )
    parser.add_argument(
        "--add-zerolag-to-background",
        action="store_true",
        help="Add zerolag events to background before populating coincident parameter PDF histograms",
    )
    parser.add_argument(
        "--verbose-level",
        metavar="name",
        default="INFO",
        help="Give 'DEBUG' if printing out LR components to a .log file",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Be verbose.")
    options = parser.parse_args()

    paramdict = options.__dict__.copy()
    paramdict = {
        key: str(val) if type(val) == list else val for key, val in paramdict.items()
    }

    if options.input_cache is not None:
        options.input_likelihood_file += [
            CacheEntry(line).url for line in open(options.input_cache)
        ]
    if not options.input_likelihood_file:
        raise ValueError("must provide some LIKELIHOOD_RATIO files")

    if options.output_rankingstatpdf_file is None:
        raise ValueError("must set --output")

    if os.path.exists(options.output_rankingstatpdf_file):
        raise ValueError(
            "output file %s already exists" % options.output_rankingstatpdf_file
        )

    return options, paramdict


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

    options, paramdict = parse_command_line()

    #
    # set up logger
    #

    # FIXME : remove this logging after finishing the end-to-end test
    logger = logging.getLogger("LR_components")
    if options.verbose_level == "DEBUG":
        logger.setLevel(logging.DEBUG)
        logging.basicConfig(
            filename="assign_likelihood_terms.log",
            filemode="w",
            format="%(name)s - %(levelname)s - %(message)s",
        )
    else:
        logger.setLevel(logging.INFO)

    #
    # load parameter distribution data
    #

    rankingstat = far.marginalize_pdf_urls(
        [url for sublist in options.input_likelihood_file for url in sublist],
        "LnLikelihoodRatio",
        verbose=options.verbose,
    )

    #
    # invoke .finish() to apply density estimation kernels and correct the
    # normalization.  preserve the original, raw data, so we can write it do
    # disk later with the ranking stat PDF obtained from it.  if we wish to
    # draw samples from a population that includes the zero-lag, then we also
    # construct a separate, sampler, PDF object.
    #

    lr_rankingstat = rankingstat.copy()
    lr_rankingstat.finish()
    if options.add_zerolag_to_background:
        signal_noise_pdfs = rankingstat.copy()
        signal_noise_pdfs.finish(add_zerolag=True)
    else:
        signal_noise_pdfs = None

    #
    # generate likelihood ratio histograms
    #

    # FIXME : implement LR-informed masked sampling
    rankingstatpdf = far.RankingStatPDF(
        lr_rankingstat,
        signal_noise_pdfs=signal_noise_pdfs,
        nsamples=options.num_samples,
        nthreads=options.num_cores,
        verbose=options.verbose,
    )

    #
    # Write the parameter and ranking statistic distribution data to a file
    #

    rankingstatpdf.save(
        options.output_rankingstatpdf_file,
        process_name="strike-calc-rank-pdfs",
        process_params=paramdict,
    )


if __name__ == "__main__":
    main()
