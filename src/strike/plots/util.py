"""A file that contains some generic plotting module code"""

# Copyright (C) 2013-2016 Kipp Cannon
# Copyright (C) 2015      Chad Hanna


import math
import re

import numpy
from matplotlib import figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.colors import hex2color

golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0


def colour_from_instruments(instruments, colours=None):
    if colours is None:
        colours = {
            "G1": numpy.array(hex2color("#222222")),
            "H1": numpy.array(hex2color("#ee0000")),
            "L1": numpy.array(hex2color("#4ba6ff")),
            "V1": numpy.array(hex2color("#9b59b6")),
            "K1": numpy.array(hex2color("#ffb200")),
            "E1": numpy.array((1.0, 0.0, 0.0)),
            "E2": numpy.array((0.0, 0.8, 0.0)),
            "E3": numpy.array((1.0, 0.0, 1.0)),
        }
    # mix colours additively
    colour = sum(map(colours.__getitem__, instruments))
    # use single-instrument colours as-given
    if len(instruments) > 1:
        # desaturate
        colour += len(instruments) - 1
        # normalize
        colour /= colour.max()
    return colour


def init_plot(x_label=None, y_label=None, title=None, width=165.0, aspect=golden_ratio):
    #
    # width is in mm, default aspect ratio is the golden ratio
    #
    fig = figure.Figure()
    FigureCanvas(fig)
    fig.set_size_inches(width / 25.4, width / 25.4 / aspect)
    axes = fig.add_axes((0.1, 0.12, 0.875, 0.80))
    axes.grid(True)
    if x_label is not None:
        axes.set_xlabel(x_label)
    if y_label is not None:
        axes.set_ylabel(y_label)
    if title is not None:
        axes.set_title(title)

    return fig, axes


def sigma_region(mean, nsigma):
    return numpy.concatenate(
        (mean - nsigma * numpy.sqrt(mean), (mean + nsigma * numpy.sqrt(mean))[::-1])
    )


#
# =============================================================================
#
#                                 TeX Helpers
#
# =============================================================================
#


floatpattern = re.compile("([+-]?[.0-9]+)[Ee]([+-]?[0-9]+)")


def latexnumber(s):
    """
    Convert a string of the form "d.dddde-dd" to "d.dddd \\times
    10^{-dd}".  Strings that contain neither an "e" nor an "E" are
    returned unchanged.

    Example:

    >>> import math
    >>> latexnumber("%.12g" % (math.pi * 1e18))
    '3.14159265359 \\\\times 10^{18}'
    """
    if "e" not in s and "E" not in s:
        return s
    m, e = floatpattern.match(s).groups()
    return r"%s \times 10^{%d}" % (m, int(e))


def latexfilename(s):
    """
    Escapes "\\" and "_" characters, and replaces " " with "~"
    (non-breaking space).
    """
    return s.replace("\\", "\\\\").replace("_", "\\_").replace(" ", "~")
