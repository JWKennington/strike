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

import math
import warnings

import matplotlib
import numpy
from lalburst.snglcoinc import light_travel_time
from matplotlib import figure, pyplot
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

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

    fig, axes = init_plot((8.0, 8.0 / plotutil.golden_ratio))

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
    fig, axes = init_plot((8.0, 8.0 / plotutil.golden_ratio))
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
