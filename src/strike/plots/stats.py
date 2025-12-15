"""A module that defines several plotting function related to ranking statistics"""

# Copyright (C) 2011--2014  Kipp Cannon, Chad Hanna, Drew Keppel
# Copyright (C) 2013  Jacob Peoples
# Copyright (C) 2024  Leo Tsukada


#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#

from __future__ import annotations

import bisect
import math
import warnings
from typing import Optional

import matplotlib
import numpy
from matplotlib import figure, pyplot
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from strike.plots import util as plotutil
from strike.stats.snglcoinc import light_travel_time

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
        "text.usetex": False,
    }
)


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
    try:
        tag = {
            "background_pdf": "Noise",
            "injection_pdf": "Signal",
            "zero_lag_pdf": "Candidates",
            "LR": "LR",
        }[which]
    except KeyError:
        valid_options = ["background_pdf", "injection_pdf", "zero_lag_pdf", "LR"]
        raise KeyError(
            f"invalid which ({which}) : choose from {', '.join(valid_options)}"
        )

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

    # the last bin can have a centre at infinity, and its value is
    # always 0 anyway so there's no point in trying to include it
    x = binnedarray.bins[0].centres()[:-1]
    y = binnedarray.bins[1].centres()[:-1]
    z = binnedarray.at_centres()[:-1, :-1]
    if numpy.isnan(z).any():
        if numpy.isnan(z).all():
            warnings.warn(f"{instrument} {which} is all NaN, skipping", stacklevel=2)
            return None
        warnings.warn(f"{instrument} {which} contains NaNs", stacklevel=2)
        z = numpy.ma.masked_where(numpy.isnan(z), z)

    # the range of the plots
    xlo, xhi = PFactor.snr_min, snr_max
    ylo, yhi = 0.0001, 1.0

    x = x[binnedarray.bins[xlo:xhi, ylo:yhi][0]]
    y = y[binnedarray.bins[xlo:xhi, ylo:yhi][1]]
    z = z[binnedarray.bins[xlo:xhi, ylo:yhi]]

    fig, axes = plotutil.init_plot()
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
        label = r"_{\mathrm{combo}}"  # noqa : W 605
    else:
        label = ""
    axes.set_ylabel(r"$\xi%s^{2} / \mathrm{SNR}^{2}$" % label)
    if tag.lower() in ("signal",):
        axes.set_title(
            r"$\ln P(\xi%s^{2} / \mathrm{SNR}^{2} | \mathrm{SNR}, \mathrm{%s})$ in %s"
            % (label, tag.lower(), instrument)
        )
    elif tag.lower() in ("noise", "candidates"):
        axes.set_title(
            r"$\ln P(\mathrm{SNR}, \xi%s^{2} / \mathrm{SNR}^{2} | \mathrm{%s})$ in %s"
            % (label, tag.lower(), instrument)
        )
    elif tag.lower() in ("lr",):
        axes.set_title(
            r"$\ln P(\xi%s^{2} / \mathrm{SNR}^{2} | \mathrm{SNR}, \mathrm{signal} ) / P(\mathrm{SNR}, \xi%s^{2} / \mathrm{SNR}^{2} | \mathrm{noise})$ in %s"  # noqa E501
            % (label, label, instrument)
        )
    fig.tight_layout(pad=0.8)
    return fig


def plot_dtdphi(
    PFactor,
    ifo1,
    ifo2,
    snrs,
    horizons,
    event_dt: Optional[float] = None,
    event_dphi: Optional[float] = None,
):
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
        color="#1f77b4",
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
    ax3.plot(DTProb / numpy.sum(DTProb) / (dtvec[1] - dtvec[0]), dtvec, color="#1f77b4")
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


def plot_likelihood_ratio_ccdf(
    fapfar,
    xlohi,
    observed_ln_likelihood_ratios=None,
    is_open_box=False,
    ln_likelihood_ratio_markers=None,
):

    xlo, xhi = xlohi
    assert xlo < xhi

    fig, axes = plotutil.init_plot((8.0, 8.0 / plotutil.golden_ratio))

    x = numpy.linspace(xlo, xhi, int(math.ceil(xhi - xlo)) * 8)
    axes.semilogy(x, fapfar.fap_from_rank(x), color="k")

    ylo = fapfar.fap_from_rank(xhi)
    ylo = 10 ** math.floor(math.log10(ylo))
    yhi = 10.0

    if observed_ln_likelihood_ratios is not None:
        observed_ln_likelihood_ratios = numpy.array(observed_ln_likelihood_ratios)
        x = observed_ln_likelihood_ratios[:, 0]
        y = observed_ln_likelihood_ratios[:, 1]
        axes.semilogy(
            x,
            y,
            color="k",
            linestyle="",
            marker="+",
            label=r"Candidates" if is_open_box else r"Candidates (time shifted)",
        )
        axes.legend(loc="upper right")

    if ln_likelihood_ratio_markers is not None:
        for ln_likelihood_ratio in ln_likelihood_ratio_markers:
            axes.axvline(ln_likelihood_ratio)

    axes.set_xlim((xlo, xhi))
    axes.set_ylim((ylo, yhi))
    axes.grid(which="major", linestyle="-", linewidth=0.2)
    axes.set_title(r"False Alarm Probability vs.\ Log Likelihood Ratio")
    axes.set_xlabel(r"$\ln \mathcal{L}$")
    axes.set_ylabel(
        r"$P(\mathrm{one\ or\ more\ candidates} \geq \ln \mathcal{L} | \mathrm{noise})$"
    )
    fig.tight_layout(pad=0.8)
    return fig


def plot_horizon_distance_vs_time(rankingstat, tlohi, masses=(1.4, 1.4), tref=None):
    tlo, thi = tlohi
    fig, axes = plotutil.init_plot((8.0, 8.0 / plotutil.golden_ratio))
    axes.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1800.0))
    axes.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(15.0))
    axes.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(100.0))
    axes.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(10.0))

    yhi = 1.0
    for instrument, history in rankingstat.terms[
        "P_of_tref_Dh"
    ].horizon_history.items():
        x = numpy.array([t for t in history.keys() if tlo <= t < thi])
        y = list(map(history.__getitem__, x))
        if tref is not None:
            x -= float(tref)
        axes.plot(
            x,
            y,
            color=plotutil.colour_from_instruments([instrument]),
            label="%s" % instrument,
        )
        try:
            yhi = max(max(y), yhi)
        except ValueError:
            pass
    if tref is not None:
        axes.set_xlabel("Time From GPS %.2f (s)" % float(tref))
    else:
        axes.set_xlim((math.floor(tlo), math.ceil(thi)))
        axes.set_xlabel("GPS Time (s)")
    axes.set_yscale("log")
    axes.set_ylim((0.0, math.ceil(yhi / 10.0) * 10.0))
    axes.set_ylabel("Horizon Distance (Mpc)")
    axes.set_title(
        r"Horizon Distance for $%.3g\,\mathrm{M}_{\odot}$-"
        r"-$%.3g\,\mathrm{M}_{\odot}$ vs.\ Time" % masses
    )
    axes.grid(which="major", linestyle="-", linewidth=0.2)
    axes.legend(loc="lower left")
    fig.tight_layout(pad=0.8)
    return fig


def plot_rates(rankingstat):
    fig = figure.Figure()
    FigureCanvas(fig)
    fig.set_size_inches((6.0, 6.0))
    axes0 = fig.add_subplot(2, 2, 1)
    axes1 = fig.add_subplot(2, 2, 2)
    axes2 = fig.add_subplot(2, 2, 3)
    axes3 = fig.add_subplot(2, 2, 4)

    # singles counts
    labels = []
    sizes = []
    colours = []
    for instrument, count in sorted(
        rankingstat.terms["P_of_tref_Dh"].triggerrates.counts.items()
    ):
        labels.append("%s\n(%d)" % (instrument, count))
        sizes.append(count)
        colours.append(plotutil.colour_from_instruments((instrument,)))
    axes0.pie(
        sizes,
        labels=labels,
        colors=colours,
        autopct="%.3g%%",
        pctdistance=0.4,
        labeldistance=0.8,
    )
    axes0.set_title("Trigger Counts")

    # singles rates
    labels = []
    sizes = []
    colours = []
    for instrument, rate in sorted(
        rankingstat.terms["P_of_tref_Dh"].triggerrates.densities.items()
    ):
        labels.append("%s\n(%g Hz)" % (instrument, rate))
        sizes.append(rate)
        colours.append(plotutil.colour_from_instruments((instrument,)))
    axes1.pie(
        sizes,
        labels=labels,
        colors=colours,
        autopct="%.3g%%",
        pctdistance=0.4,
        labeldistance=0.8,
    )
    axes1.set_title(r"Mean Trigger Rates (per live-time)")

    # live time
    labels = []
    sizes = []
    colours = []
    seglists = rankingstat.terms["P_of_tref_Dh"].triggerrates.segmentlistdict()
    for instruments in sorted(
        rankingstat.terms["P_of_tref_Dh"].coinc_rates.all_instrument_combos,
        key=lambda instruments: sorted(instruments),
    ):
        livetime = float(
            abs(
                seglists.intersection(instruments)
                - seglists.union(frozenset(seglists) - instruments)
            )
        )
        labels.append("%s\n(%g s)" % (", ".join(sorted(instruments)), livetime))
        sizes.append(livetime)
        colours.append(plotutil.colour_from_instruments(instruments))
    axes2.pie(
        sizes,
        labels=labels,
        colors=colours,
        autopct="%.3g%%",
        pctdistance=0.4,
        labeldistance=0.8,
    )
    axes2.set_title("Live-time")

    # projected background counts
    labels = []
    sizes = []
    colours = []
    # FIXME: make sure this sort works
    for instruments, count in sorted(
        rankingstat.candidate_count_model("noise").items(),
        key=lambda instruments: sorted(instruments[0]),
    ):
        labels.append("%s\n(%d)" % (", ".join(sorted(instruments)), count))
        sizes.append(count)
        colours.append(plotutil.colour_from_instruments(instruments))
    axes3.pie(
        sizes,
        labels=labels,
        colors=colours,
        autopct="%.3g%%",
        pctdistance=0.4,
        labeldistance=0.8,
    )
    axes3.set_title(
        r"Expected Background Candidate Counts\\ (before $\ln \mathcal{L}$ cut)",
        loc="center",
    )

    fig.tight_layout(pad=0.8)
    return fig


def plot_rate_vs_ifar(ifar, fapfar, is_open_box=False, stair_steps=False):
    title = r"Event Count vs.\ Inverse False-Alarm Rate Threshold"
    if not is_open_box:
        title += r" (Closed Box)"
    fig, axes = plotutil.init_plot(
        x_label=r"Inverse False-Alarm Rate (s)",
        y_label=r"Number of Events",
        title=title,
    )
    expected_count_y = numpy.logspace(-7, numpy.log10(len(ifar)), 100)
    expected_count_x = fapfar.livetime / expected_count_y
    axes.loglog()

    # determine plot limits
    ifar = numpy.sort(ifar)[::-1]
    xlim = (fapfar.livetime / fapfar.count_above_threshold, fapfar.livetime / 1e-4)
    xlim = max(ifar.min(), xlim[0]), max(
        2.0 ** math.ceil(math.log(ifar.max(), 2.0)), xlim[1]
    )
    ylim = 0.001, (
        10.0
        ** math.ceil(
            math.log10(
                expected_count_y[::-1][
                    bisect.bisect_right(expected_count_x[::-1], xlim[0])
                ]
            )
        )
        if xlim[0] is not None
        else None
    )

    # background. stair_steps option makes the background
    # stair-step-style like the observed counts
    if stair_steps:
        expected_count_x = expected_count_x.repeat(2)[1:]
        expected_count_y = expected_count_y.repeat(2)[:-1]
    (line1,) = axes.plot(expected_count_x, expected_count_y, "k--", linewidth=1)

    # error bands
    expected_count_x = numpy.concatenate((expected_count_x, expected_count_x[::-1]))
    (line2,) = axes.fill(
        expected_count_x,
        plotutil.sigma_region(expected_count_y, 3.0).clip(*ylim),
        alpha=0.25,
        facecolor=[0.75, 0.75, 0.75],
    )
    (line3,) = axes.fill(
        expected_count_x,
        plotutil.sigma_region(expected_count_y, 2.0).clip(*ylim),
        alpha=0.25,
        facecolor=[0.5, 0.5, 0.5],
    )
    (line4,) = axes.fill(
        expected_count_x,
        plotutil.sigma_region(expected_count_y, 1.0).clip(*ylim),
        alpha=0.25,
        facecolor=[0.25, 0.25, 0.25],
    )

    # zero-lag
    N = numpy.arange(1.0, len(ifar) + 1.0, dtype="double")
    (line5,) = axes.plot(ifar.repeat(2)[1:], N.repeat(2)[:-1], "k", linewidth=2)

    # legend
    labels = [
        r"Expected, $\langle N \rangle$",
        r"$\pm\sqrt{\langle N \rangle}$",
        r"$\pm 2\sqrt{\langle N \rangle}$",
        r"$\pm 3\sqrt{\langle N \rangle}$",
    ]
    if is_open_box:
        axes.legend(
            (line5, line1, line4, line3, line2),
            tuple(["Observed"] + labels),
            loc="upper right",
        )
    else:
        axes.legend(
            (line5, line1, line4, line3, line2),
            tuple([r"Observed (time shifted)"] + labels),
            loc="upper right",
        )

    # adjust bounds of plot
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)

    return fig


def plot_rate_vs_lnlr(lnlr, fapfar, is_open_box):
    title = r"Event Count vs.\ Ranking Statistic Threshold"
    if not is_open_box:
        title += r" (Closed Box)"
    fig, axes = plotutil.init_plot(
        x_label=r"$\ln \mathcal{L}$ Threshold",
        y_label=r"Number of Events $\geq \ln \mathcal{L}$",
        title=title,
    )
    axes.semilogy()

    # plot limits and expected counts
    def expected_count(lr):
        return fapfar.far_from_rank(lr) * fapfar.livetime

    lnlr = numpy.sort(lnlr)[::-1]
    xlim = max(lnlr.min(), fapfar.minrank), max(2.0 * math.ceil(lnlr.max() / 2.0), 30.0)
    ylim = 0.001, 10.0 ** math.ceil(math.log10(expected_count(xlim[0])))

    # expected count curve
    expected_count_x = numpy.linspace(xlim[0], xlim[1], 10000)
    expected_count_y = list(map(expected_count, expected_count_x))
    (line1,) = axes.plot(expected_count_x, expected_count_y, "k--", linewidth=1)

    # error bands
    expected_count_x = numpy.concatenate((expected_count_x, expected_count_x[::-1]))
    (line2,) = axes.fill(
        expected_count_x,
        plotutil.sigma_region(expected_count_y, 3.0).clip(*ylim),
        alpha=0.25,
        facecolor=[0.75, 0.75, 0.75],
    )
    (line3,) = axes.fill(
        expected_count_x,
        plotutil.sigma_region(expected_count_y, 2.0).clip(*ylim),
        alpha=0.25,
        facecolor=[0.5, 0.5, 0.5],
    )
    (line4,) = axes.fill(
        expected_count_x,
        plotutil.sigma_region(expected_count_y, 1.0).clip(*ylim),
        alpha=0.25,
        facecolor=[0.25, 0.25, 0.25],
    )

    # zero-lag
    if lnlr is not None:
        N = numpy.arange(1.0, len(lnlr) + 1.0, dtype="double")
        (line5,) = axes.plot(lnlr.repeat(2)[1:], N.repeat(2)[:-1], "k", linewidth=2)

    # legend
    labels = [
        r"Noise Model, $\langle N \rangle$",
        r"$\pm\sqrt{\langle N \rangle}$",
        r"$\pm 2\sqrt{\langle N \rangle}$",
        r"$\pm 3\sqrt{\langle N \rangle}$",
    ]
    if is_open_box:
        axes.legend(
            (line5, line1, line4, line3, line2),
            tuple(["Observed"] + labels),
            loc="upper right",
        )
    else:
        axes.legend(
            (line5, line1, line4, line3, line2),
            tuple([r"Observed (time shifted)"] + labels),
            loc="upper right",
        )

    # adjust bounds of plot
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)

    return fig


#
# FIXME : ported from gstlal, but this is not used without the timeshift
# implemented in sgnl. Will revisit/clean up this once this is ready to be used.
#


def plot_rate_vs_background_lnL(zerolag_stats, background_stats, fapfar):
    fig, axes = plotutil.init_plot(
        x_label=r"$\ln \mathcal{L}$ Threshold",
        y_label=r"Number of Events $\geq \ln \mathcal{L}$",
    )
    axes.semilogy()

    # plot limits and expected counts
    def expected_count(lr):
        return fapfar.far_from_rank(lr) * fapfar.livetime

    xlim = max(zerolag_stats.min(), fapfar.minrank), 2.0 * math.ceil(
        min(max(zerolag_stats.max(), background_stats.max()), 200.0) / 2.0
    )
    ylim = 10.0 ** math.floor(
        math.log10(expected_count(zerolag_stats.max()))
    ), 10.0 ** math.ceil(math.log10(expected_count(xlim[0])))

    axes.set_position((0.10, 0.12, 0.88, 0.78))
    fig.suptitle(r"Event Count vs.\ Ranking Statistic Threshold")

    # expected count curve
    expected_count_x = numpy.linspace(xlim[0], xlim[1], 10000)
    expected_count_y = list(map(expected_count, expected_count_x))
    (line1,) = axes.plot(expected_count_x, expected_count_y, "k--", linewidth=1)

    # time slide
    N = numpy.arange(1.0, len(background_stats) + 1.0, dtype="double")
    (line5,) = axes.plot(
        background_stats.repeat(2)[1:], N.repeat(2)[:-1], "k", linewidth=2
    )

    # zero-lag
    N = numpy.arange(1.0, len(zerolag_stats) + 1.0, dtype="double")
    (line6,) = axes.plot(
        zerolag_stats.repeat(2)[1:], N.repeat(2)[:-1], "r", linewidth=1
    )

    # legend
    axes.legend(
        (line1, line5, line6),
        (r"Noise Model", r"Time-shifted Trial", r"Observed"),
        loc="lower left",
        handlelength=5,
    )

    # adjust bounds of plot
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)

    # build false-alarm probability labels
    ax = axes.twiny()
    ax.set_xlim(xlim)
    ax.set_xlabel(
        r"$P(\geq 1 \mathrm{candidate} | \mathrm{noise})$",
        horizontalalignment="left",
        position=(0.05, 1.02),
        size="small",
    )

    if False:
        label_rank_alpha = [
            (None, xlim[0], None),  # left-edge of plot
            (r"$1 \sigma$", fapfar.rank_from_fap(math.erfc(1.0 / math.sqrt(2.0))), 0.1),
            (r"$2 \sigma$", fapfar.rank_from_fap(math.erfc(2.0 / math.sqrt(2.0))), 0.2),
            (r"$3 \sigma$", fapfar.rank_from_fap(math.erfc(3.0 / math.sqrt(2.0))), 0.3),
            (r"$4 \sigma$", fapfar.rank_from_fap(math.erfc(4.0 / math.sqrt(2.0))), 0.4),
            (r"$5 \sigma$", fapfar.rank_from_fap(math.erfc(5.0 / math.sqrt(2.0))), 0.5),
        ]
    else:
        label_rank_alpha = [
            (None, xlim[0], None),  # left-edge of plot
            (r"$10^{-1}$", fapfar.rank_from_fap(0.1), 0.1),
            (r"$10^{-3}$", fapfar.rank_from_fap(0.001), 0.2),
            (r"$10^{-6}$", fapfar.rank_from_fap(0.000001), 0.3),
        ]

    for (_, lo, _), (_, hi, alpha) in zip(label_rank_alpha[:-1], label_rank_alpha[1:]):
        if hi < lo:  # can happen if xlim[0] > 1 sigma
            continue
        ax.axvspan(lo, hi, color="k", alpha=alpha)

    ax.set_xticks([rank for (label, rank, _) in label_rank_alpha[1:]])
    ax.set_xticklabels([label for (label, rank, _) in label_rank_alpha[1:]])

    return fig
