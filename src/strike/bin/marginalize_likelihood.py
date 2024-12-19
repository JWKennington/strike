#!/usr/bin/env python3
#
# Copyright (C) 2024 Leo Tsukada
# Copyright (C) 2009-2013  Kipp Cannon, Chad Hanna, Drew Keppel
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

### A program to marginalize the likelihood pdfs in noise across mass bins for a gstlal inspiral analysis.


#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#


import os
import pathlib
from argparse import ArgumentParser
from typing import List, Union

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
        "--ignore-missing",
        action="store_true",
        help="Ignore and skip missing input documents.",
    )
    parser.add_argument(
        "--marginalize",
        metavar="{likelihood-ratio|ranking-stat-pdf}",
        default="likelihood-ratio",
        help="Set which set of PDFs to marginalize, the ranking statistics themselves, or the distributions of ranking statistic values (default: likelihood-ratio).",
    )
    parser.add_argument(
        "--density-estimate-zero-lag",
        action="store_true",
        help="Apply density estimation algorithm to zero-lag PDFs (default: do not).  Requires --marginalize=ranking-stat-pdf.  In the online analysis, the ingested zero-lag histograms contain raw bin counts, but the consumer of this program's output requires the PDFs to be properly density-estimated, so we provide the option of performing that operation here as a courtesy.  This will probably work differently one day.",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="filename",
        help="Set the output LIKELIHOOD_RATIO/RANK_STAT_PDF file name (default = write to stdout).",
    )
    parser.add_argument(
        "-i",
        "--input",
        metavar="filename",
        action="append",
        default=[],
        nargs="*",
        help="Set the input LIKELIHOOD_RATIO/RANK_STAT_PDF file name. This can be given multiple times, being separated by a space, e.g., --input filename1 filename2 filename3.",
    )
    parser.add_argument(
        "--input-cache",
        metavar="filename",
        help="Set the cache file name from which to read input files.",
    )
    parser.add_argument("--verbose", action="store_true", help="Be verbose.")

    options = parser.parse_args()

    if options.marginalize not in ("likelihood-ratio", "ranking-stat-pdf"):
        raise ValueError(
            "--marginalize must be one of 'likelihood-ratio' or 'ranking-stat-pdf'"
        )
    if options.density_estimate_zero_lag and options.marginalize != "ranking-stat-pdf":
        raise ValueError(
            "--density-estimate-zero-lag cannot be set unless --marginalize=ranking-stat-pdf"
        )

    if options.input_cache:
        options.input += [CacheEntry(line).url for line in open(options.input_cache)]
    options.input = [url for sublist in options.input for url in sublist]

    if not options.input and not options.ignore_missing:
        raise ValueError("no input documents")

    if os.path.exists(options.output):
        raise ValueError("output file %s already exists" % options.output)

    return options


#
# =============================================================================
#
#                                     Main
#
# =============================================================================
#


def marginalize_likelihood(
    input: List[str],
    output: Union[str, pathlib.Path],
    marginalize: str = "likelihood-ratio",
    process_params: dict = None,
    ignore_missing: bool = False,
    density_estimate_zero_lag: bool = False,
    verbose: bool = False,
):
    marginalized = far.marginalize_pdf_urls(
        input,
        which=(
            "LnLikelihoodRatio"
            if marginalize == "likelihood-ratio"
            else "RankingStatPDF"
        ),
        ignore_missing_files=ignore_missing,
        verbose=verbose,
    )

    #
    # Apply density estimation to zero-lag rates
    #

    if density_estimate_zero_lag and marginalize == "ranking-stat-pdf":
        marginalized.density_estimate_zero_lag_rates()

    #
    # write output document
    #

    marginalized.save(
        output,
        process_name="strike-marginalize-likelihood",
        process_params=process_params,
    )


def main():
    #
    # parse command line
    #

    options = parse_command_line()

    #
    # loop over input documents.  NOTE:  this process leaves the internal PDF
    # metadata improperly normalized (the normalizations are not recomputed by
    # the .__iadd__() methods for performance reasons).  The XML writing code,
    # however, will ensure everything has been normalized properly before
    # writing it to disk.
    #

    process_params = options.__dict__.copy()

    marginalize_likelihood(
        input=options.input,
        output=options.output,
        marginalize=options.marginalize,
        process_params=process_params,
        ignore_missing=options.ignore_missing,
        density_estimate_zero_lag=options.density_estimate_zero_lag,
        verbose=options.verbose,
    )


if __name__ == "__main__":
    main()
