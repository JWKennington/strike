# Copyright (C) 2011--2014  Kipp Cannon, Chad Hanna, Drew Keppel
# Copyright (C) 2013  Jacob Peoples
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
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#

import warnings
import matplotlib
from matplotlib import figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib import pyplot
import numpy
from lalburst.snglcoinc import light_travel_time
from strike.plots import util as plotutil

matplotlib.rcParams.update(
    {
        "font.size": 10.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "text.usetex": True,
    }
)


def init_plot(figsize):
    fig = figure.Figure()
    FigureCanvas(fig)
    fig.set_size_inches(figsize)
    axes = fig.gca()

    return fig, axes


def plot_snr_chi_pdf(
    PFactor,
    instrument,
    which,
    snr_max,
    event_snr=None,
    event_chisq=None,
    combochisq=False,
    sngls=None,
):
    if combochisq:
        base = "snr_combochi"
    else:
        base = "snr_chi"

    # also checks that which is an allowed value
    tag = {
        "background_pdf": "Noise",
        "injection_pdf": "Signal",
        "zero_lag_pdf": "Candidates",
        "LR": "LR",
    }[which]

    # sngls is a sequence of {instrument: (snr, chisq)} dictionaries,
    # obtain the coordinates for a sngls scatter plot for this
    # instrument from that.  need to handle case in which there are no
    # singles for this instrument
    if sngls is not None:
        sngls = numpy.array([sngl[instrument] for sngl in sngls if instrument in sngl])
        if not len(sngls):
            sngls = None

    if which == "background_pdf":
        # a ln PDF object
        binnedarray = PFactor.snr_chisq_lnpdf_noise[f"{instrument}_{base}"]
    elif which == "injection_pdf":
        # a ln PDF object.  numerator has only one, same for all
        # instruments
        binnedarray = PFactor.snr_chisq_lnpdf_signal[f"{instrument}_{base}"]
    elif which == "zero_lag_pdf":
        # a ln PDF object
        binnedarray = PFactor.snr_chisq_lnpdf_zerolag[f"{instrument}_{base}"]
    elif which == "LR":
        num = PFactor.snr_chisq_lnpdf_signal[f"{instrument}_{base}"]
        den = PFactor.snr_chisq_lnpdf_noise[f"{instrument}_{base}"]
        assert num.bins == den.bins
        binnedarray = num.count.copy()
        with numpy.errstate(invalid="ignore"):
            binnedarray.array[:, :] = num.at_centres() - den.at_centres()
        binnedarray.array[num.count.array == 0] = float("-inf")
    else:
        raise ValueError(f"invalid which ({which})")

    # the last bin can have a centre at infinity, and its value is
    # always 0 anyway so there's no point in trying to include it
    x = binnedarray.bins[0].centres()[:-1]
    y = binnedarray.bins[1].centres()[:-1]
    z = binnedarray.at_centres()[:-1, :-1]
    if numpy.isnan(z).any():
        if numpy.isnan(z).all():
            warnings.warn(f"{instrument} {which} is all NaN, skipping")
            return None
        warnings.warn(f"{instrument} {which} contains NaNs")
        z = numpy.ma.masked_where(numpy.isnan(z), z)

    # the range of the plots
    xlo, xhi = PFactor.snr_min, snr_max
    ylo, yhi = 0.0001, 1.0

    x = x[binnedarray.bins[xlo:xhi, ylo:yhi][0]]
    y = y[binnedarray.bins[xlo:xhi, ylo:yhi][1]]
    z = z[binnedarray.bins[xlo:xhi, ylo:yhi]]

    fig, axes = init_plot((8.0, 8.0 / plotutil.golden_ratio))
    if which == "LR":
        norm = matplotlib.colors.Normalize(vmin=-80.0, vmax=+200.0)
        levels = numpy.linspace(-80.0, +200, 141)
    elif which == "background_pdf":
        norm = matplotlib.colors.Normalize(vmin=-30.0, vmax=z.max())
        levels = 50
    elif which == "injection_pdf":
        norm = matplotlib.colors.Normalize(vmin=-60.0, vmax=z.max())
        levels = 50
    elif which == "zero_lag_pdf":
        norm = matplotlib.colors.Normalize(vmin=-30.0, vmax=z.max())
        levels = 50
    else:
        raise ValueError(f"invalid which ({which})")

    mesh = axes.pcolormesh(x, y, z.T, norm=norm, cmap="afmhot", shading="gouraud")
    if which == "LR":
        cs = axes.contour(
            x, y, z.T, levels, norm=norm, colors="k", linewidths=0.5, alpha=0.3
        )
        axes.clabel(cs, [-20.0, -10.0, 0.0, +10.0, +20.0], fmt="%g", fontsize=8)
    else:
        axes.contour(
            x,
            y,
            z.T,
            levels,
            norm=norm,
            colors="k",
            linestyles="-",
            linewidths=0.5,
            alpha=0.3,
        )
    if event_snr is not None and event_chisq is not None:
        axes.plot(
            event_snr,
            event_chisq / event_snr / event_snr,
            "ko",
            mfc="None",
            mec="g",
            ms=14,
            mew=4,
        )
    if sngls is not None:
        axes.plot(sngls[:, 0], sngls[:, 1] / sngls[:, 0] ** 2.0, "b.", alpha=0.2)
    axes.loglog()
    axes.grid(which="both")
    # axes.set_xlim((xlo, xhi))
    # axes.set_ylim((ylo, yhi))
    fig.colorbar(mesh, ax=axes)
    axes.set_xlabel(r"$\mathrm{SNR}$")
    if combochisq:
        label = "_{\mathrm{combo}}"  # noqa : W 605
    else:
        label = ""
    axes.set_ylabel(r"$\chi%s^{2} / \mathrm{SNR}^{2}$" % label)
    if tag.lower() in ("signal",):
        axes.set_title(
            r"$\ln P(\chi%s^{2} / \mathrm{SNR}^{2} | \mathrm{SNR}, \mathrm{%s})$ in %s"
            % (label, tag.lower(), instrument)
        )
    elif tag.lower() in ("noise", "candidates"):
        axes.set_title(
            r"$\ln P(\mathrm{SNR}, \chi%s^{2} / \mathrm{SNR}^{2} | \mathrm{%s})$ in %s"
            % (label, tag.lower(), instrument)
        )
    elif tag.lower() in ("lr",):
        axes.set_title(
            r"$\ln P(\chi%s^{2} / \mathrm{SNR}^{2} | \mathrm{SNR}, \mathrm{signal} ) / P(\mathrm{SNR}, \chi%s^{2} / \mathrm{SNR}^{2} | \mathrm{noise})$ in %s"  # noqa E501
            % (label, label, instrument)
        )
    else:
        raise ValueError(tag)
    fig.tight_layout(pad=0.8)
    return fig


def plot_dtdphi(PFactor, ifo1, ifo2, snrs, horizons, event_dt=None, event_dphi=None):
    len_arr = 100
    dt_max = light_travel_time(ifo1, ifo2)
    dtvec = numpy.linspace(-dt_max, dt_max, len_arr)
    dphivec = numpy.linspace(-2 * numpy.pi, 2 * numpy.pi, len_arr)
    DTProb = numpy.zeros(len_arr)
    DPProb = numpy.zeros(len_arr)
    Prob = numpy.zeros((len_arr, len_arr))

    for j, dt in enumerate(dtvec):
        for i, dphi in enumerate(dphivec):
            dts = {ifo1: 0, ifo2: dt}
            dphis = {ifo1: 0, ifo2: dphi}
            p = (
                PFactor.time_phase_snr(dts, dphis, snrs, horizons)
                * (sum(snr**2 for snr in snrs.values()) ** 0.5) ** 4
            )
            Prob[j, i] = p
            DPProb[i] += p
            DTProb[j] += p

    fig = pyplot.figure(figsize=(7.5, 7.5))
    ax1 = fig.add_subplot(221)
    ax1.plot(
        dphivec,
        DPProb / numpy.sum(DPProb) / (dphivec[1] - dphivec[0]),
        label="Direct Calculation",
    )
    ax1.set_ylabel(
        r"""$P(\Delta\phi | s, \{D_{%s}, D_{%s}\}, \{\rho_{%s}, \rho_{%s}\})$"""
        % (ifo1, ifo2, ifo1, ifo2)
    )
    ax1.legend(bbox_to_anchor=(1, 1), loc="upper left", ncol=1)

    ax2 = fig.add_subplot(223)
    ax2.pcolor(dphivec, dtvec, Prob)
    ax2.set_xlabel(r"""$\phi_{%s} - \phi_{%s}$""" % (ifo2, ifo1))
    ax2.set_ylabel(r"""$t_{%s} - t_{%s}$""" % (ifo2, ifo1))

    ax3 = fig.add_subplot(224)
    ax3.plot(DTProb / numpy.sum(DTProb) / (dtvec[1] - dtvec[0]), dtvec)
    ax3.set_xlabel(
        r"""$P(\Delta t | s, \{D_{%s}, D_{%s}\}, \{\rho_{%s}, \rho_{%s}\})$"""
        % (ifo1, ifo2, ifo1, ifo2)
    )

    if event_dt is not None and event_dphi is not None:
        ax1.axvline(event_dphi, ls="--", color="r", lw=4)
        ax2.plot(event_dphi, event_dt, "ko", mfc="None", mec="r", ms=14, mew=4)
        ax3.axhline(event_dt, ls="--", color="r", lw=4)
    fig.tight_layout(pad=0.8)

    return fig
