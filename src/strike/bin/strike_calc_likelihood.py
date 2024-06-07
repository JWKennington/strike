#!/usr/bin/env python3
#
# Copyright (C) 2023 Leo Tsukada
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

# A program to compute the likelhood ratios of inspiral triggers


#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#


from optparse import OptionParser
import os
import sys
import logging


from ligo.lw import ligolw
from ligo.lw import lsctables
from ligo.lw import array as ligolw_array
from ligo.lw import param as ligolw_param
from ligo.lw import utils as ligolw_utils
from ligo.lw.utils import process as ligolw_process
from ligo.lw.utils import segments as ligolw_segments
from ligo import segments
from lalburst import calc_likelihood
from lalinspiral import thinca
from lal.utils import CacheEntry

from strike.stats import far

from strike.stats import likelihood_ratio

process_name = "strike_calc_likelihood"


__author__ = "Leo Tsukada <leo.tsukada@ligo.org>"
__version__ = "git id "  # FIXME
__date__ = ""  # FIXME


#
# =============================================================================
#
#                                 Command Line
#
# =============================================================================
#


def parse_command_line():
    parser = OptionParser(version="Name: %prog\n")  # FIXME
    parser.add_option(
        "-c",
        "--input-cache",
        metavar="filename",
        help="Also process the files named in this LAL cache.  See \
            lalapps_path2cache for information on how to produce a LAL cache file.",
    )
    parser.add_option(
        "-l",
        "--likelihood-url",
        metavar="URL",
        action="append",
        help="Set the name of the likelihood ratio data file to use. \
            Can be given more than once.  Filenames and URLs are accepted.",
    )
    parser.add_option(
        "--likelihood-cache",
        metavar="filename",
        help="Also load the likelihood ratio data files listsed in this LAL \
            cache.  See lalapps_path2cache for information on how to produce a \
            LAL cache file.",
    )
    parser.add_option(
        "--gstlal",
        action="store_true",
        help="Set if the likelihood ratio data file is in gstlal's format.",
    )
    parser.add_option(
        "-t",
        "--tmp-space",
        metavar="path",
        help="Path to a directory suitable for use as a work area while \
        manipulating the database file.  The database file will be worked on in \
        this directory, and then moved to the final location when complete. \
        This option is intended to improve performance when running in a \
        networked environment, where there might be a local disk with higher \
        bandwidth than is available to the filesystem on which the final output \
        will reside.",
    )
    parser.add_option(
        "--vetoes-name",
        metavar="name",
        help="Set the name of the segment lists to use as vetoes (default = do \
            not apply vetoes).",
    )
    parser.add_option(
        "--add-zerolag-to-background",
        action="store_true",
        help="Add zerolag events to background before populating coincident \
            parameter PDF histograms",
    )
    parser.add_option(
        "-f",
        "--force",
        action="store_true",
        help="Force recomputation of likelihood values.",
    )
    parser.add_option(
        "--copy",
        action="store_true",
        help="If set, copy triggers to --copy-dir instead of computing \
            likelihoods in place.",
    )
    parser.add_option(
        "--copy-dir",
        metavar="path",
        default=".",
        help="Path to copy triggers to if --copy is specified. Default = '.'",
    )
    parser.add_option(
        "--verbose-level",
        metavar="name",
        default="INFO",
        help="Give 'DEBUG' if printing out LR components to a .log file",
    )
    parser.add_option("-v", "--verbose", action="store_true", help="Be verbose.")
    options, urls = parser.parse_args()

    paramdict = options.__dict__.copy()

    options.likelihood_urls = []
    if options.likelihood_url is not None:
        options.likelihood_urls += options.likelihood_url
    if options.likelihood_cache is not None:
        options.likelihood_urls += [
            CacheEntry(line).url for line in open(options.likelihood_cache)
        ]
    if not options.likelihood_urls:
        raise ValueError("no likelihood URLs specified")

    if options.input_cache:
        urls += [CacheEntry(line).path for line in open(options.input_cache)]

    return options, paramdict, urls


#
# =============================================================================
#
#                   Support Funcs for Likelihood Ratio Code
#
# =============================================================================
#


def sngl_inspiral_veto_func(event, vetoseglists):
    # return True if event should be *retained*
    return event.ifo not in vetoseglists or event.end not in vetoseglists[event.ifo]


#
# Default content handler for loading RankingStat objects from XML
# documents
#


@ligolw_array.use_in
@ligolw_param.use_in
@lsctables.use_in
class LIGOLWContentHandler(ligolw.LIGOLWContentHandler):
    pass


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

    options, paramdict, urls = parse_command_line()

    #
    # set up logger
    #

    logger = logging.getLogger("LR_components")
    if options.verbose_level == "DEBUG":
        logger.setLevel(logging.DEBUG)
        if len(options.likelihood_urls) == 1 and len(urls) == 1:
            rankingstat_filename = os.path.splitext(
                os.path.splitext(os.path.basename(str(options.likelihood_url)))[0]
            )[0]
            db_xml = ligolw_utils.load_url(
                urls[0],
                contenthandler=far.RankingStat.LIGOLWContentHandler,
                verbose=True,
            )
            logging.basicConfig(
                filename="%s-%s-%s_GREG_LR_COMPONENTS-%d-%d.log"
                % (
                    rankingstat_filename.split("-")[0],
                    rankingstat_filename.split("-")[1].split("_")[0],
                    rankingstat_filename.split("-")[1].split("_")[1],
                    lsctables.CoincInspiralTable.get_table(db_xml)[0].end_time,
                    1,
                ),
                filemode="w",
                format="%(name)s - %(levelname)s - %(message)s",
            )
        else:
            logging.basicConfig(
                filename="gstlal_inspiral_calc_likelihood.log",
                filemode="w",
                format="%(name)s - %(levelname)s - %(message)s",
            )
    else:
        logger.setLevel(logging.INFO)

    #
    # load parameter distribution data
    #

    rankingstat = likelihood_ratio.LnLikelihoodRatio.load(
        options.likelihood_urls[0], gstlal=options.gstlal, verbose=options.verbose
    )

    #
    # include zero-lag candidates in ranking statistic denominator if requested
    #

    if options.add_zerolag_to_background:
        rankingstat.denominator.lnzerolagdensity = rankingstat.zerolag

    #
    # apply density estimation kernels, etc.
    #

    rankingstat.finish()

    #
    # iterate over candidate files
    #

    failed = []
    for n, url in enumerate(urls, 1):
        #
        # open the file.  be lazy and use the content handler for the
        # distribution data files because it's fine for this, too.  if a
        # file can't be loaded because of a filesystem failure or CRC
        # failure, or whatever, try to do the rest of the files before
        # exiting instead of crashing right away to reduce the time spent
        # in rescue dags.
        #

        if options.verbose:
            print("%d/%d:" % (n, len(urls)), file=sys.stderr)
        try:
            xmldoc = ligolw_utils.load_url(
                url,
                contenthandler=far.RankingStat.LIGOLWContentHandler,
                verbose=options.verbose,
            )
        except Exception as e:
            if options.verbose:
                print(
                    "failed to load '%s': %s.  trying to continue with remaining files"
                    % (url, str(e)),
                    file=sys.stderr,
                )
            failed.append(url)
            continue

        if not options.force and ligolw_process.doc_includes_process(
            xmldoc, process_name
        ):
            if options.verbose:
                print("already processed, skipping", file=sys.stderr)
            xmldoc.unlink()
            continue

        #
        # summarize the database, and record our passage.
        #

        try:
            coinc_def_id = lsctables.CoincDefTable.get_table(xmldoc).get_coinc_def_id(
                thinca.InspiralCoincDef.search,
                thinca.InspiralCoincDef.search_coinc_type,
                create_new=False,
            )
        except KeyError:
            if options.verbose:
                print(
                    "document does not contain inspiral coincidences.  skipping.",
                    file=sys.stderr,
                )
            xmldoc.unlink()
            continue

        process = ligolw_process.register_to_xmldoc(
            xmldoc, process_name, paramdict, instruments=rankingstat.instruments
        )

        if options.verbose:
            print("indexing document ...", file=sys.stderr)
        sngl_inspiral_table_index = dict(
            (row.event_id, row) for row in lsctables.SnglInspiralTable.get_table(xmldoc)
        )
        coinc_event_map_index = dict(
            (row.coinc_event_id, [])
            for row in lsctables.CoincTable.get_table(xmldoc)
            if row.coinc_def_id == coinc_def_id
        )
        for row in lsctables.CoincMapTable.get_table(xmldoc):
            if row.coinc_event_id not in coinc_event_map_index:
                continue
            coinc_event_map_index[row.coinc_event_id].append(
                sngl_inspiral_table_index[row.event_id]
            )
        del sngl_inspiral_table_index
        # coinc_inspiral_index = dict(
        #     (row.coinc_event_id, row)
        #     for row in lsctables.CoincInspiralTable.get_table(xmldoc)
        # )

        offset_vectors = lsctables.TimeSlideTable.get_table(xmldoc).as_dict()

        if options.vetoes_name is not None:
            vetoseglists = ligolw_segments.segmenttable_get_by_name(
                xmldoc, options.vetoes_name
            ).coalesce()
        else:
            vetoseglists = segments.segmentlistdict()
        if options.verbose:
            print("done", file=sys.stderr)

        #
        # run likelihood ratio calculation.
        #

        calc_likelihood.assign_likelihood_ratios_xml(
            xmldoc=xmldoc,
            coinc_def_id=coinc_def_id,
            offset_vectors=offset_vectors,
            vetoseglists=vetoseglists,
            events_func=lambda _, coinc_event_id: coinc_event_map_index[coinc_event_id],
            veto_func=sngl_inspiral_veto_func,
            ln_likelihood_ratio_func=rankingstat.ln_lr_from_triggers,
            verbose=options.verbose,
        )

        #
        # close out process metadata.
        #

        process.set_end_time_now()

        #
        # copy triggers to new location if specified.
        #

        if options.copy:
            url = os.path.join(options.copy_dir, os.path.basename(url))

        #
        # clean up.
        #

        ligolw_utils.write_url(xmldoc, url, verbose=options.verbose)
        xmldoc.unlink()

    #
    # crash if any input files were broken
    #

    if failed:
        raise ValueError(
            "%s could not be processed" % ", ".join("'%s'" % url for url in failed)
        )
