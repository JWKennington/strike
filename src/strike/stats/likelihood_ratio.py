"""A module to calculate likelihood ratio"""

# Copyright (C) 2023  Leo Tsukada, Chad Hanna

from __future__ import annotations

#
# =============================================================================
#
#                                   Preamble
#
# =============================================================================
#


try:
    from fpconst import NegInf
except ImportError:
    # not all machines have fpconst installed
    NegInf = float("-inf")
import itertools
import json
import logging
import math
import os
import random
import sys
import warnings
from collections import OrderedDict, defaultdict
from typing import Optional

import igwn_segments as segments
import numpy
from igwn_ligolw import array as ligolw_array
from igwn_ligolw import ligolw, lsctables
from igwn_ligolw import param as ligolw_param
from igwn_ligolw import utils as ligolw_utils
from igwn_ligolw.utils import process as ligolw_process
from scipy import interpolate, stats
from scipy.stats import binom
from tqdm import tqdm

from strike.config import get_analysis_config

# FIXME:  caution, this information might get organized differently later.
# for now we just need to figure out where the gstlal-inspiral directory in
# share/ is.  don't write anything that assumes that this module will
# continue to define any of these symbols
from strike.stats import (
    horizonhistory,
    inspiral_extrinsics,
    inspiral_intrinsics,
    rate,
    snglcoinc,
    trigger_rate,
)
from strike.utilities import data
from strike.utilities.data import IfoCombo
from strike.utilities.initializer import initializer

default_config = get_analysis_config()["default"]

__all__ = [
    "PFactor",
    "P_of_Template",
    "P_of_tref_given_Template",
    "P_of_dt_dphi_given_tref_Template",
    "P_of_SNR_chisq_given_dt_dphi_tref_Template",
    "P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template",
    "LnLRDensity",
    "LnLikelihoodRatio",
]

# The typical horizon distance used to normalize such values in the likelihood
# ratio. Units are Mpc
TYPICAL_HORIZON_DISTANCE = 150.0

LIGOLW_BASE_NAME = "strike_stats"


# utility function to make an idq interpolator from an h5 file
def idq_interp(idq_file):
    # set a default function to simply return 0
    out = {}
    for ifo in ("H1", "L1", "V1", "K1"):
        out[ifo] = lambda x: numpy.zeros(len(x))
    if idq_file is not None:
        import h5py

        f = h5py.File(idq_file, "r")
        for ifo in f:
            # Pad the boundaries - FIXME remove
            t = [0.0] + list(numpy.array(f[ifo]["time"])) + [2000000000.0]
            d = [0.0] + list(numpy.array(f[ifo]["data"])) + [0.0]
            out[ifo] = interpolate.interp1d(t, d)
    return out


#
# =============================================================================
#
#                            PDF Factor class
#
# =============================================================================
#


#
# Revised LnNoiseDensity from Chad and Leo (CL)
# NOTE entirely untested for now
#


class PFactor(object):
    """
    This is used to encapsulate a single independent term in a likelihood
    ratio. This need not be a single parameter, but must be a factor in a
    product of distributions.

    NOTE this is just a base class and cannot be used as is.
    """

    igwn_ligolw_default_name = "PFactor"

    # NOTE : define this as a class attribute and inialize it as None so that
    # its subclasses can inherit it. During __init__, "class" will be
    # overwritten by CoincRates instance.
    coinc_rates = None

    # Type hints for attributes set by @initializer
    delta_t: float
    template_ids: Optional[numpy.ndarray]
    instruments: frozenset
    min_instruments: int
    idq_file: Optional[str]

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        delta_t: float = 0,
        template_ids: Optional[numpy.ndarray] = None,
        instruments: frozenset = frozenset(("H1", "L1", "V1")),
        min_instruments: int = 1,
        idq_file: Optional[str] = None,
        **kwargs,
    ):
        #
        # check input
        #
        if delta_t < 0.0:
            raise ValueError(f"delta_t={delta_t:g} must be >= 0")
        if template_ids is not None and not len(template_ids) > 0:
            raise ValueError("template_ids cannot be empty")
        if min_instruments < 1:
            raise ValueError("min_instruments=%d must be >= 1" % min_instruments)
        if min_instruments > len(instruments):
            raise ValueError(
                "not enough instruments (%s) to satisfy min_instruments=%d"
                % (", ".join(sorted(instruments)), min_instruments)
            )
        if self.template_ids is not None and not isinstance(
            self.template_ids, numpy.ndarray
        ):
            self.template_ids = numpy.array(self.template_ids)
        if type(self.instruments) is not frozenset:
            self.instruments = frozenset(self.instruments)

        # FIXME : revisit the need of CoincRates module class initialize a
        # CoincRates object.  NOTE:  this is potentially time-consuming.  the
        # current implementation includes hard-coded fast-paths for the
        # standard gstlal-based inspiral pipeline's coincidence and network
        # configurations, but if those change then doing this will suck.  when
        # scipy >= 0.19 becomes available on LDG clusters this issue will go
        # away (can use qhull's algebraic geometry code for the probability
        # calculations).
        self.coinc_rates = snglcoinc.CoincRates(  # type: ignore[attr-defined]
            instruments=self.instruments,
            delta_t=self.delta_t,
            min_instruments=self.min_instruments,
        )

    def __eq__(self, other):
        return isinstance(other, PFactor) and (
            self.delta_t == other.delta_t
            and (self.template_ids == other.template_ids).all()
            and self.instruments == other.instruments
            and self.min_instruments == other.min_instruments
            and self.idq_file == other.idq_file
        )

    def lnp_signal(self, **kwargs):
        raise NotImplementedError

    def lnp_noise(self, **kwargs):
        raise NotImplementedError

    def draw_random_param(self, **kwargs):
        raise NotImplementedError

    def setup_paramgen(self):
        #
        # some remapping
        #
        self.arccos = numpy.arccos
        self.two_pi = 2.0 * numpy.pi
        self.random_uniform = random.uniform
        self.random_power = numpy.random.power

    def finish(self, **kwargs):
        pass

    @property
    def is_finished(self):
        return True

    def __iadd__(self, other):
        if type(other) is not type(self):
            raise TypeError(other)

        if self.delta_t != other.delta_t:
            raise ValueError("incompatible delta_t coincidence thresholds")

        # template_id set mismatch is allowed in the special case
        # that one or the other is None to make it possible to
        # construct generic seed objects providing initialization
        # data for the ranking statistics.
        if (
            self.template_ids is not None
            and other.template_ids is not None
            and (self.template_ids != other.template_ids).any()
        ):
            raise ValueError("incompatible template IDs")
        if self.template_ids is None and other.template_ids is not None:
            self.template_ids = numpy.sort(other.template_ids)

        if self.instruments != other.instruments:
            raise ValueError("incompatible instrument sets")
        if self.min_instruments != other.min_instruments:
            raise ValueError("incompatible minimum number of instruments")

        if (
            self.idq_file is not None
            and other.idq_file is not None
            and other.idq_file != self.idq_file
        ):
            raise ValueError("incompatible idq files")
        if self.idq_file is None and other.idq_file is not None:
            self.idq_file = other.idq_file

        return self

    def train_noise(self, event_list):
        pass

    def train_signal(self, event, **kwargs):
        pass

    def copy(self):
        new = type(self)(
            delta_t=self.delta_t,
            template_ids=self.template_ids,
            instruments=self.instruments,
            min_instruments=self.min_instruments,
            idq_file=self.idq_file,
        )
        return new

    def create_plots(self, **kwargs):
        return {}

    def to_xml(self, name=LIGOLW_BASE_NAME):
        xml = ligolw.LIGO_LW({"Name": f"{self.igwn_ligolw_default_name}:{name}"})
        xml.appendChild(ligolw_param.Param.from_pyvalue("delta_t", self.delta_t))
        xml.appendChild(
            ligolw_array.Array.build(
                "template_ids",
                self.template_ids,
            )
        )
        # FIXME this is not an ideal way to get only one into the file
        xml.appendChild(
            ligolw_param.Param.from_pyvalue(
                "instruments", lsctables.instrumentsproperty.set(self.instruments)
            )
        )
        xml.appendChild(
            ligolw_param.Param.from_pyvalue("min_instruments", self.min_instruments)
        )
        # FIXME : For the time being, idq_file is included for completeness but
        # is not used anywhere in the likelihood evaluation.
        xml.appendChild(ligolw_param.Param.from_pyvalue("idq_file", self.idq_file))
        return xml

    @classmethod
    def get_xml_root(cls, xml, name):
        """
        Sub-classes can use this in their overrides of the
        .from_xml() method to find the root element of the XML
        serialization.
        """
        name = f"{cls.igwn_ligolw_default_name}:{name}"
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
    def from_xml(cls, xml, name):
        xml = cls.get_xml_root(xml, name)
        delta_t = ligolw_param.Param.get_param(xml, "delta_t").value
        try:
            template_ids_arr = ligolw_array.Array.get_array(xml, "template_ids")
            if template_ids_arr is not None:
                # Array.get_array() may return an Array object with .array attribute
                # or a numpy array directly. Handle both cases.
                if hasattr(template_ids_arr, "array"):
                    template_ids = numpy.sort(template_ids_arr.array)
                else:
                    # Ensure it's a 1D array before sorting
                    template_ids = numpy.asarray(template_ids_arr)
                    if template_ids.ndim == 0:
                        # 0-dimensional array (scalar) - convert to 1D array
                        template_ids = numpy.array([template_ids.item()])
                    else:
                        template_ids = numpy.sort(template_ids)
            else:
                template_ids = None
        except (ValueError, AttributeError):
            # for backward compatibility with old file format with
            # template_ids stored as a single string
            try:
                template_ids_param = ligolw_param.Param.get_param(
                    xml, "template_ids"
                ).value
                if template_ids_param is not None:
                    template_ids = numpy.sort(
                        list(
                            frozenset(
                                map(
                                    int,
                                    template_ids_param.split(","),
                                )
                            )
                        )
                    )
                else:
                    template_ids = None
            except ValueError:
                template_ids = None

        if template_ids is not None:
            template_ids.flags.writeable = False
        try:
            idq_file = ligolw_param.Param.get_param(xml, "idq_file").value
        except ValueError as e:
            print("idq file not found", e, file=sys.stderr)
            idq_file = None
        self = cls(
            delta_t=delta_t,
            template_ids=template_ids,
            instruments=lsctables.instrumentsproperty.get(
                ligolw_param.Param.get_param(xml, "instruments").value
            ),
            min_instruments=ligolw_param.Param.get_param(xml, "min_instruments").value,
            idq_file=idq_file,
        )
        print(f"Parsing {self.igwn_ligolw_default_name} class")
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = cls(
            delta_t=rankingstat_gstlal.numerator.delta_t,
            template_ids=rankingstat_gstlal.numerator.template_ids,
            instruments=rankingstat_gstlal.numerator.instruments,
            min_instruments=rankingstat_gstlal.min_instruments,
            idq_file=rankingstat_gstlal.numerator.idq_file,
        )
        print(
            f"Parsing {self.igwn_ligolw_default_name} class from GstLAL's RankingStat"
        )
        return self


class P_of_Template(PFactor):
    igwn_ligolw_default_name = "P_of_Template"

    population_model = None

    # Type hints for attributes set by @initializer
    counts_by_template_id: dict
    population_model_file: Optional[str]

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        counts_by_template_id: Optional[dict] = None,
        population_model_file: Optional[str] = None,
        **kwargs,
    ):
        super(P_of_Template, self).__init__(**kwargs)

        # FIXME this needs to be stored in the dist stats files.  Any
        # **coinc** that gstlal inspiral allows to be a candidate (after
        # e.g., the network snr maximization) should have its ID and
        # count stored. This code should then normalize it to be a
        # reasonable probability distribution by adding 1 to each count
        # and dividing by the total (so that no bin is zero and it sums
        # to 1) REMOVE THE DEFAULT WHEN IT IS FIXED

        if counts_by_template_id is None:
            if self.template_ids is not None:
                self.counts_by_template_id = {k: 0 for k in self.template_ids}
            else:
                self.counts_by_template_id = {}
        else:
            if self.template_ids is not None:
                assert set(counts_by_template_id) == set(self.template_ids)
            self.counts_by_template_id = counts_by_template_id

    def __eq__(self, other):
        return super().__eq__(other) and (
            self.counts_by_template_id == other.counts_by_template_id
            and self.population_model_file == other.population_model_file
        )

    def lnp_signal(self, **kwargs):
        """
        Assume signals are drawn from the population model (aka mass model)
        """
        return self.population_model.lnP_template_signal(
            kwargs["template_id"], max(kwargs["snrs"].values())
        )

    def lnp_noise(self, **kwargs):
        """
        Assume that the recorded trigger list defines the noise probability for
        a template.
        """
        return self.lnP_template_noise[kwargs["template_id"]]

    def draw_random_param(self, **kwargs):
        out = kwargs.copy()
        assert "template_id" not in out
        out["template_id"] = self.random_sample(tuple(self.template_ids), k=1)[0]
        out["lnP_params"] += -math.log(len(self.template_ids))
        return out

    def setup_paramgen(self):
        super(P_of_Template, self).setup_paramgen()
        self.random_sample = random.sample

    def __iadd__(self, other):
        if self.is_finished:
            raise NotImplementedError(
                "adding up .finish()'ed counts_by_template_id is forbidden"
            )
        super(P_of_Template, self).__iadd__(other)
        # counts_by_template_id set mismatch is allowed in the special case
        # that one or the other is None to make it possible to
        # construct generic seed objects providing initialization
        # data for the ranking statistics.
        if (
            self.counts_by_template_id is not None
            and other.counts_by_template_id is not None
        ):
            for template_id in self.counts_by_template_id:
                self.counts_by_template_id[template_id] += other.counts_by_template_id[
                    template_id
                ]
            self.lnP_template_noise = {
                k: v + 1 for k, v in self.counts_by_template_id.items()
            }
            _norm = sum(self.lnP_template_noise.values())
            self.lnP_template_noise = {
                k: math.log(float(v) / _norm)
                for k, v in self.lnP_template_noise.items()
            }
        elif (
            self.counts_by_template_id is None
            and other.counts_by_template_id is not None
        ):
            self.counts_by_template_id = other.counts_by_template_id

        if (
            self.population_model_file is not None
            and other.population_model_file is not None
            and other.population_model_file != self.population_model_file
        ):
            raise ValueError("incompatible mass model file names")
        if (
            self.population_model_file is None
            and other.population_model_file is not None
        ):
            self.population_model_file = other.population_model_file
        return self

    def train_noise(self, event_list):
        if self.is_finished:
            raise NotImplementedError(
                "adding samples to a .finish()ed counts_by_template_id is forbidden"
            )
        template_ids = numpy.array([event.template_id for event in event_list])
        if not numpy.isin(template_ids, self.template_ids).all():
            raise ValueError(
                f"event from wrong template. Offending template ids: "
                f"{set(template_ids) - set(self.template_ids)}"
            )
        for event in event_list:
            self.counts_by_template_id[event.template_id] += 1

    def copy(self):
        new = super(P_of_Template, self).copy()
        new.counts_by_template_id = self.counts_by_template_id.copy()
        new.population_model_file = self.population_model_file
        new = type(self)(**(new.__dict__))
        return new

    def finish(self, **kwargs):
        if self.is_finished:
            raise NotImplementedError(
                "finishing an already finished instances is forbidden"
            )
        lnP_template_noise = {k: v + 1 for k, v in self.counts_by_template_id.items()}
        _norm = sum(lnP_template_noise.values())
        self.lnP_template_noise = {
            k: math.log(float(v) / _norm) for k, v in lnP_template_noise.items()
        }

        self.load_population_model(self.template_ids, self.population_model_file)

    @property
    def is_finished(self):
        return (
            hasattr(self, "lnP_template_noise")
            and isinstance(
                self.population_model, inspiral_intrinsics.SourcePopulationModel
            )
            and self.population_model.polys is not None
        )

    @classmethod
    def load_population_model(cls, template_ids, population_model_file):
        """
        Load the population model from the given file.
        """
        if (
            cls.population_model is None
            or not numpy.isin(template_ids, cls.population_model.template_ids).all()
        ):
            print("Loading population model")
            cls.population_model = inspiral_intrinsics.SourcePopulationModel(
                template_ids=template_ids, filename=population_model_file
            )
        else:
            print("Not loading population model")
            warnings.warn(
                "Population model already loaded. Ignoring new file.", stacklevel=2
            )

    def to_xml(self, name=LIGOLW_BASE_NAME):
        xml = super(P_of_Template, self).to_xml(name)
        xml.appendChild(
            ligolw_array.Array.build(
                "counts_by_template_id",
                (
                    numpy.array(
                        [
                            self.counts_by_template_id[template_id]
                            for template_id in sorted(self.template_ids)
                        ]
                    )
                    if self.counts_by_template_id is not None
                    else None
                ),
            )
        )
        # FIXME : do we want to store "population model" instance itself? or Is
        # the population_model_file enough? Self-contained xml would be useful
        # when the population_model_file is set as a relative path or the file
        # does not exist anymore.
        xml.appendChild(
            ligolw_param.Param.from_pyvalue(
                "population_model_file", self.population_model_file
            )
        )
        return xml

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        self = super().from_xml(xml, name)
        self.population_model_file = ligolw_param.Param.get_param(
            xml, "population_model_file"
        ).value
        try:
            counts_by_template_id = ligolw_array.Array.get_array(
                xml, "counts_by_template_id"
            )
            if self.template_ids is not None and counts_by_template_id is not None:
                counts_by_template_id = counts_by_template_id.array
        except ValueError:
            # for backward compatibility with old file format with
            # counts_by_template_ids stored as a single string
            counts_by_template_id = ligolw_param.Param.get_param(
                xml, "counts_by_template_id"
            ).value
            if self.template_ids is not None and counts_by_template_id is not None:
                counts_by_template_id = counts_by_template_id.split(",")
        assert len(counts_by_template_id) == len(self.template_ids)
        self.counts_by_template_id = {
            template_id: int(count)
            for template_id, count in zip(self.template_ids, counts_by_template_id)
        }

        self = cls(**(self.__dict__))
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = super(P_of_Template, cls).from_gstlal(rankingstat_gstlal)
        self.population_model_file = rankingstat_gstlal.numerator.population_model_file
        self.population_model = rankingstat_gstlal.numerator.population_model
        # NOTE : give None for gstlal conversion
        self.counts_by_template_id = None
        self = cls(**(self.__dict__))
        return self


class P_of_tref_given_Template(PFactor):
    igwn_ligolw_default_name = "P_of_tref_given_Template"

    # Type hints for attributes set by @initializer
    triggerrates: Optional["trigger_rate.triggerrates"]
    horizon_history: Optional["horizonhistory.HorizonHistories"]
    horizon_factors: Optional[dict]

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        triggerrates: Optional["trigger_rate.triggerrates"] = None,
        horizon_history: Optional["horizonhistory.HorizonHistories"] = None,
        horizon_factors: Optional[dict] = None,
        **kwargs,
    ):
        super(P_of_tref_given_Template, self).__init__(**kwargs)
        if self.triggerrates is None:
            self.triggerrates = trigger_rate.triggerrates(
                (instrument, trigger_rate.ratebinlist())
                for instrument in self.instruments
            )
        if self.horizon_history is None:
            self.horizon_history = horizonhistory.HorizonHistories(
                (instrument, horizonhistory.NearestLeafTree())
                for instrument in self.instruments
            )

    def __eq__(self, other):
        return super().__eq__(other) and (
            self.triggerrates == other.triggerrates
            and self.horizon_history == other.horizon_history
            and self.horizon_factors == other.horizon_factors
        )

    def lnp_signal(self, **kwargs):
        """
        The probability of getting a horizon is always 1, and getting a tref is
        proportional to the sensitive volume given by cubic of the horizon distance.
        """
        horizon = (
            sorted(kwargs["horizons"].values())[-self.min_instruments]
            / TYPICAL_HORIZON_DISTANCE
        )
        if not horizon:
            return NegInf
        return 3 * math.log(horizon) + math.log(len(self.template_ids))

    def lnp_noise(self, **kwargs):
        """
        The probability of getting a horizon is always 1
        """

        # sanity check rates
        assert all(
            kwargs["triggers_per_sec"][instrument] for instrument in kwargs["snrs"]
        ), (
            "impossible candidate in %s at %s when rates were %s triggers/s/template"
            % (
                ", ".join(sorted(kwargs["snrs"])),
                ", ".join(
                    "%s s in %s" % (str(seg[1]), instrument)
                    for instrument, seg in sorted(kwargs["segments"].items())
                ),
                str(kwargs["triggers_per_sec"]),
            )
        )

        # FIXME : for the time being, we just leave what has been used here,
        # but we want to store coinc trigger rates from data as well rather
        # than calling coinc_rates.strict_coinc_rates().
        # FIXME : do we want to store the coinc rates for each template id so
        # that we can encode template-dependence here?

        # P(t | noise) = (candidates per unit time @ t) / total
        # candidates.  by not normalizing by the total candidates
        # the return value can only ever be proportional to the
        # probability density, but we avoid the problem of the
        # ranking statistic definition changing on-the-fly while
        # running online, allowing candidates collected later to
        # have their ranking statistics compared meaningfully to
        # the values assigned to candidates collected earlier, when
        # the total number of candidates was smaller.

        return math.log(
            sum(
                self.coinc_rates.strict_coinc_rates(
                    **kwargs["triggers_per_sec"]
                ).values()
            )
            * len(self.template_ids)
        )

    def draw_random_param(self, **kwargs):
        out = kwargs.copy()
        assert (
            "horizons" not in out
            and "t_ref" not in out
            and "segments" not in out
            and "triggers_per_sec" not in out
        )
        # FIXME : currently ifo combo is assumed to be fixed for simplicity but
        # needs to be fixed in the future.
        out["t_ref"], rates, lnP_t = self.t_and_rate_gen()
        if len([rate for rate in rates.values() if rate > 0]) < self.min_instruments:
            raise ValueError(
                f"The number of instrument with nonzero trigger rate at the time "
                f"of a drawn trigger ({out['t_ref']}) is less than "
                f"min_instrument={self.min_instruments}"
            )
        # FIXME! Don't hard code 10s. We need to store template durations by ID
        # in the dist stats files.
        # FIXME : technically, trigger time should be different detector by
        # detector but we assume it to be the same as it won't affect noticeble
        # difference in horizon distance
        out["segments"] = {
            instrument: segments.segment(out["t_ref"] - 10.0, out["t_ref"])
            for instrument in rates
        }
        out["horizons"] = self.local_mean_horizon_distance(
            out["segments"], template_id=out["template_id"]
        )
        out["triggers_per_sec"] = self.compute_triggers_per_sec(out["segments"])
        out["lnP_params"] += lnP_t
        return out

    def setup_paramgen(self):
        super(P_of_tref_given_Template, self).setup_paramgen()
        self.t_and_rate_gen = iter(self.triggerrates.random_uniform()).__next__

    def __iadd__(self, other):
        super(P_of_tref_given_Template, self).__iadd__(other)
        self.triggerrates += other.triggerrates
        self.horizon_history += other.horizon_history

        if (
            self.horizon_factors is not None
            and other.horizon_factors is not None
            and other.horizon_factors != self.horizon_factors
        ):
            # require that the horizon factors be the same within 1%
            for instrument, horizon_factors_self in self.horizon_factors.items():
                for template_id, horizon_factor in horizon_factors_self.items():
                    frac_diff = (
                        horizon_factor / other.horizon_factors[instrument][template_id]
                    )
                    if 0.99 > frac_diff or frac_diff > 1.01:
                        raise ValueError("incompatible horizon_factors")
        if self.horizon_factors is None and other.horizon_factors is not None:
            self.horizon_factors = other.horizon_factors
        return self

    def copy(self):
        new = super(P_of_tref_given_Template, self).copy()
        new.triggerrates = self.triggerrates.copy()
        new.horizon_history = self.horizon_history.copy()
        new.horizon_factors = self.horizon_factors
        new = type(self)(**(new.__dict__))
        return new

    def to_xml(self, name=LIGOLW_BASE_NAME):
        xml = super(P_of_tref_given_Template, self).to_xml(name)
        xml.appendChild(self.triggerrates.to_xml("triggerrates"))
        xml.appendChild(self.horizon_history.to_xml("horizon_history"))
        xml.appendChild(
            ligolw_param.Param.from_pyvalue(
                "horizon_factors",
                (
                    json.dumps(self.horizon_factors)
                    if self.horizon_factors is not None
                    else None
                ),
            )
        )
        return xml

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        self = super(P_of_tref_given_Template, cls).from_xml(xml, name)
        triggerrates = trigger_rate.triggerrates.from_xml(xml, "triggerrates")
        self.triggerrates = triggerrates.coalesce()  # just in case
        self.horizon_history = horizonhistory.HorizonHistories.from_xml(
            xml, "horizon_history"
        )
        # FIXME this should be removed once there are not legacy files
        horizon_factors = ligolw_param.Param.get_param(xml, "horizon_factors").value
        if horizon_factors is not None:
            # FIXME, how do we properly decode the json, I assume something in
            # ligolw can do this?
            horizon_factors = horizon_factors.replace("\\", "").replace('\\"', '"')
            horizon_factors = json.loads(horizon_factors)
            self.horizon_factors = {
                instrument: {int(k): v for k, v in horizon_dict.items()}
                for instrument, horizon_dict in horizon_factors.items()
            }
            for _, horizon_dict in self.horizon_factors.items():
                assert set(self.template_ids) == set(horizon_dict)

        self = cls(**(self.__dict__))
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = super(P_of_tref_given_Template, cls).from_gstlal(rankingstat_gstlal)
        self.triggerrates = rankingstat_gstlal.denominator.triggerrates
        self.horizon_history = rankingstat_gstlal.numerator.horizon_history
        self.horizon_factors = rankingstat_gstlal.numerator.horizon_factors
        self = cls(**(self.__dict__))
        return self

    def set_horizon_factors(self, horizon_factors):
        self.horizon_factors = horizon_factors

    def local_mean_horizon_distance(self, segs, template_id=None):
        """
        Compute the volume-weighted mean horizon distance for each
        of the detectors within its respective time interval.  segs
        is a dictionary mapping instrument-->GPS segment.  If
        template_id is None then the calculation is for the
        canonical template for this template bank bin, otherwise it
        is for the given template.
        """
        # horizon_factor adjusts the computed horizon distance
        # according to the sigma values computed at the time of the
        # SVD.  This gives a good approximation to the horizon
        # distance for each template without computing them each
        # explicitly.  Only one template has its horizon calculated
        # explicitly. FIXME sanity check the horizon factors
        horizon_factor = {}
        for instrument in segs:
            horizon_factor[instrument] = (
                1.0
                if template_id is None
                else self.horizon_factors[instrument][template_id]
            )
        return dict(
            (
                instrument,
                (
                    self.horizon_history[instrument].functional_integral(
                        map(float, segs[seg]), lambda D: D**3.0
                    )
                    / float(abs(segs[seg]))
                )
                ** (1.0 / 3.0)
                * horizon_factor[instrument],
            )
            for instrument, seg in zip(horizon_factor, segs)
        )

    def compute_triggers_per_sec(self, segs):
        # FIXME:  the +/-3600 s window thing is a temporary hack to
        # work around the problem of vetoes creating short segments
        # that have no triggers in them but that can have
        # injections recovered in them.  the +/- 3600 s window is
        # just a guess as to what might be sufficient to work
        # around it.  you might need to make this bigger.
        triggers_per_sec = {}
        for instrument, seg in segs.items():
            triggers_per_sec[instrument] = (
                self.triggerrates[instrument]
                & trigger_rate.ratebinlist(
                    [trigger_rate.ratebin(seg[1] - 3600.0, seg[1] + 3600.0, count=0)]
                )
            ).density / len(self.template_ids)
        return triggers_per_sec


class P_of_ifos_given_tref(PFactor):
    igwn_ligolw_default_name = "P_of_ifos_given_tref"

    p_of_ifos: dict = {}

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        **kwargs,
    ):
        super(P_of_ifos_given_tref, self).__init__(**kwargs)

    def lnp_signal(self, **kwargs):
        """
        The probability of getting a horizon is always 1, and getting a tref is
        proportional to the sensitive volume given by cubic of the horizon distance.
        """
        # Add P(instruments | horizon distances)
        try:
            return math.log(
                self.p_of_instruments_given_horizons(
                    kwargs["snrs"].keys(), kwargs["horizons"]
                )
            )
        except ValueError:
            # The code raises a value error when a needed horizon distance is zero
            return NegInf

    def lnp_noise(self, **kwargs):
        """
        The probability of getting ifos given noise
        """
        # P(instruments | t, noise)
        return self.coinc_rates.lnP_instruments(**kwargs["triggers_per_sec"])[
            frozenset(kwargs["snrs"])
        ]

    def draw_random_param(self, **kwargs):

        def nCk(n, k):
            return math.factorial(n) // math.factorial(k) // math.factorial(n - k)

        out = kwargs.copy()
        assert "instruments" not in out
        # FIXME : currently ifo combo is assumed to be fixed for simplicity but
        # needs to be fixed in the future.
        on_instruments = tuple(
            instrument
            for instrument, triggerrate in out["triggers_per_sec"].items()
            if triggerrate > 0
        )
        k = self.random_randint(self.min_instruments, len(on_instruments))
        out["instruments"] = frozenset(self.random_sample(on_instruments, k))
        out["lnP_params"] += -math.log(
            (len(on_instruments) - self.min_instruments + 1)
            * nCk(len(on_instruments), k)
        )
        return out

    def setup_paramgen(self):
        super(P_of_ifos_given_tref, self).setup_paramgen()
        self.random_randint = random.randint
        self.random_sample = random.sample

    def __iadd__(self, other):
        super(P_of_ifos_given_tref, self).__iadd__(other)
        return self

    def copy(self):
        new = super(P_of_ifos_given_tref, self).copy()
        new = type(self)(**(new.__dict__))
        return new

    def finish(self, **kwargs):
        self.load_p_of_ifos(
            instruments=self.instruments, min_instruments=self.min_instruments
        )

    @property
    def is_finished(self):
        return bool(self.p_of_ifos)

    @classmethod
    def load_p_of_ifos(cls, instruments=("H1", "K1", "L1", "V1"), min_instruments=1):
        if not cls.p_of_ifos:
            for on_ifos in inspiral_extrinsics.instrument_combos(
                instruments,
                min_instruments=(2 if min_instruments == 1 else min_instruments),
            ):
                pofI = inspiral_extrinsics.p_of_instruments_given_horizons.from_hdf5(
                    os.path.join(
                        data.get_data_root_path(),
                        getattr(data, "FILE_%s_P_INST_G_H_D" % "".join(on_ifos)),
                    )
                )

                total = numpy.zeros(list(pofI.histograms.values())[0].array.shape)
                for combo in list(pofI.histograms.keys()):
                    if len(combo) < min_instruments:
                        del pofI.histograms[combo]
                    else:
                        total += pofI.histograms[combo].array
                for combo in pofI.histograms:
                    pofI.histograms[combo].array /= total
                pofI.mkinterp()
                cls.p_of_ifos[getattr(IfoCombo, "".join(on_ifos)[::2])] = pofI

        else:
            print(
                "p_of_ifos has already been populated as a class attribute so "
                "skipping loading the p_of_instruments files...",
                file=sys.stderr,
            )

    def to_xml(self, name=LIGOLW_BASE_NAME):
        xml = super(P_of_ifos_given_tref, self).to_xml(name)
        return xml

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        self = super(P_of_ifos_given_tref, cls).from_xml(xml, name)
        self = cls(**(self.__dict__))
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = super(P_of_ifos_given_tref, cls).from_gstlal(rankingstat_gstlal)
        self = cls(**(self.__dict__))
        return self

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


class P_of_dt_dphi_given_tref_Template(PFactor):
    igwn_ligolw_default_name = "P_of_dt_dphi_given_tref_Template"

    time_phase_snr = None

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        dtdphi_file: Optional[str] = None,
        **kwargs,
    ):
        super(P_of_dt_dphi_given_tref_Template, self).__init__(**kwargs)

    def __eq__(self, other):
        return super().__eq__(other) and self.dtdphi_file == other.dtdphi_file

    def lnp_signal(self, **kwargs):
        """
        The dependence of rho^-4 is included in the dtdphi code, so we can
        directly call the class to evaluate lnP
        """
        # evaluate dtdphi term
        try:
            lnP = math.log(
                self.time_phase_snr(
                    kwargs["dt"], kwargs["dphi"], kwargs["snrs"], kwargs["horizons"]
                )
            )
        except ValueError:
            # to avoid math domain error when math.log(0)
            lnP = NegInf
        return lnP

    def lnp_noise(self, **kwargs):
        """
        We assume dt and dphi is uniformly distributed. Hence, p(dt/dphi) = 0
        """
        lnP = 0

        return lnP

    def draw_random_param(self, **kwargs):
        """

        SNR/dt/dphi can be factorized out and dt/dphi are distributed uniformly
        """
        # NOTE : this donesn't return SNR samples as they will be taken care of
        # by the subsequent p(chisq | rho) factor
        out = kwargs.copy()
        assert "dt" not in out or "dphi" not in out
        instrument_ref = sorted(out["instruments"])[0]
        out["dphi"] = {
            instrument: (
                self.uniform(0, self.two_pi) if instrument != instrument_ref else 0.0
            )
            for instrument in kwargs["instruments"]
        }
        out["lnP_params"] += -math.log(self.two_pi)

        # FIXME: we keep these machinery for the future when we start taking
        # into account.
        out["dt"] = self.t_offsets_gen[kwargs["instruments"]]()
        # FIXME : shouldn't we account for lnP_params of dt draw?
        # calculate that?
        # out["lnP_params"] += self.lnP_params_dt[kwargs["instruments"]]
        return out

    def setup_paramgen(self):
        super(P_of_dt_dphi_given_tref_Template, self).setup_paramgen()
        self.uniform = random.uniform
        self.t_offsets_gen = dict(
            (instruments, self.coinc_rates.plausible_toas(instruments).__next__)
            for instruments in self.coinc_rates.all_instrument_combos
        )
        # FIXME : if we want to account for lnP_params of dt draw, we should
        # pre-compute that for each ifo combo
        # self.lnP_params_dt = dict(
        #     (instruments, sum(
        #         -math.log(2) - math.log(
        #             self.coinc_rates.tau[frozenset(instruments[0], instrument)]
        #         )
        #         for instrument in instruments[1:]
        #     ))
        #     for instruments in self.coinc_rates.all_instrument_combos
        # )

    def __iadd__(self, other):
        super(P_of_dt_dphi_given_tref_Template, self).__iadd__(other)
        if (
            self.dtdphi_file is not None
            and other.dtdphi_file is not None
            and other.dtdphi_file != self.dtdphi_file
        ):
            raise ValueError("incompatible dtdphi files")
        if self.dtdphi_file is None and other.dtdphi_file is not None:
            self.dtdphi_file = other.dtdphi_file

        return self

    def train_noise(self, event_list):
        pass

    def train_signal(self, event, **kwargs):
        pass

    def train_zerolag(self, event):
        pass

    def copy(self):
        new = super(P_of_dt_dphi_given_tref_Template, self).copy()
        new.dtdphi_file = self.dtdphi_file
        new = type(self)(**(new.__dict__))
        return new

    def finish(self, **kwargs):
        # load time phase snr if not already available
        self.load_time_phase_snr(
            dtdphi_file=self.dtdphi_file, instruments=self.instruments
        )

    @property
    def is_finished(self):
        # FIXME : this logic needs to be fixed once we let self.time_phase_snr a dict
        return self.time_phase_snr is not None

    @classmethod
    def load_time_phase_snr(
        cls, dtdphi_file=None, instruments=("H1", "K1", "L1", "V1")
    ):
        if not cls.time_phase_snr:
            if dtdphi_file is not None:
                cls.time_phase_snr = inspiral_extrinsics.TimePhaseSNR.from_hdf5(
                    dtdphi_file, instruments=instruments
                )
                print("loading file: %s" % dtdphi_file)
            else:
                filename = os.path.join(
                    data.get_data_root_path(), "inspiral_dtdphi_pdf.h5"
                )
                cls.time_phase_snr = inspiral_extrinsics.TimePhaseSNR.from_hdf5(
                    filename, instruments=instruments
                )
                print(
                    "dtdphi_file is not set, so loading the file in the build : %s"
                    % filename
                )
        else:
            print(
                "time_phase_snr has already been populated as a class attribute so "
                "skipping loading the dtdphi file...",
                file=sys.stderr,
            )

    def create_plots(
        self,
        save=False,
        savedir="",
        seg=(0, 0),
        output_format="png",
        verbose=False,
        **kwargs,
    ):
        from strike import utilities as strikeutils
        from strike.plots import stats as plotstats

        assert (
            "horizons" in kwargs
        ), "horizon distance is not provided in the dtdphi plotting code."
        horizons = kwargs["horizons"]
        ifos = sorted(horizons)
        ifo1 = ifos.pop(0)
        assert (
            len(ifos) > 0
        ), f"horizon distance for more than two detectors\
            needs to be provided. Only {ifo1}'s is given."
        snrs = kwargs["snrs"]

        # generate and upload plots
        figs_dict = {}
        for ifo2 in ifos:
            if "dt" in kwargs and "phase" in kwargs:
                dt_ref = kwargs["dt"][ifo2] - kwargs["dt"][ifo1]
                dphi_ref = kwargs["phase"][ifo2] - kwargs["phase"][ifo1]
            else:
                dt_ref = None
                dphi_ref = None

            ifo_pair = ifo1 + ifo2
            fig = plotstats.plot_dtdphi(
                self, ifo1, ifo2, snrs, horizons, event_dt=dt_ref, event_dphi=dphi_ref
            )
            filename = "PLOT_DTDPHI"
            plotname = strikeutils.T050017_filename(
                ifo_pair, filename, seg, output_format, path=savedir
            )
            figs_dict[plotname] = fig
            if verbose:
                print(f"Generating {plotname} ...")
            if save:
                fig.savefig(plotname)
                if verbose:
                    print(f"Saving {plotname} ...")
        return figs_dict

    def to_xml(self, name=LIGOLW_BASE_NAME):
        xml = super(P_of_dt_dphi_given_tref_Template, self).to_xml(name)
        xml.appendChild(
            ligolw_param.Param.from_pyvalue("dtdphi_file", self.dtdphi_file)
        )
        return xml

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        self = super(P_of_dt_dphi_given_tref_Template, cls).from_xml(xml, name)
        dtdphi_file = ligolw_param.Param.get_param(xml, "dtdphi_file").value
        self.dtdphi_file = dtdphi_file
        self = cls(**(self.__dict__))
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = super(P_of_dt_dphi_given_tref_Template, cls).from_gstlal(
            rankingstat_gstlal
        )
        self.dtdphi_file = rankingstat_gstlal.numerator.dtdphi_file
        self = cls(**(self.__dict__))
        return self


class P_of_SNR_chisq_given_dt_dphi_tref_Template(PFactor):
    igwn_ligolw_default_name = "P_of_SNR_chisq_given_dt_dphi_tref_Template"

    #
    # range of SNRs covered by this object
    #
    snr_min = 4
    snr_max = 1e9
    # netsnr_max = 1000

    # Type annotations for attributes set by @initializer
    snr_chisq_lnpdf_noise: Optional[dict]
    snr_chisq_lnpdf_signal: Optional[dict]
    snr_chisq_lnpdf_zerolag: Optional[dict]
    count_tracker_chi: Optional[dict]
    count_tracker_combochi: Optional[dict]
    remove_counts_times: Optional[list]

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        chi2_over_snr2_min: float = default_config["chi2_over_snr2_min"],
        chi2_over_snr2_max: float = default_config["chi2_over_snr2_max"],
        chi_bin_min: float = default_config["chi_bin_min"],
        chi_bin_max: float = default_config["chi_bin_max"],
        chi_bin_num: int = default_config["chi_bin_num"],
        snr_chisq_lnpdf_noise: Optional[dict] = None,
        snr_chisq_lnpdf_signal: Optional[dict] = None,
        snr_chisq_lnpdf_zerolag: Optional[dict] = None,
        count_tracker_chi=None,
        count_tracker_combochi=None,
        remove_counts_times=None,
        use_combochisq=False,
        **kwargs,
    ):
        if self.snr_chisq_lnpdf_noise is None:
            self.snr_chisq_lnpdf_noise = {}
        if self.snr_chisq_lnpdf_signal is None:
            self.snr_chisq_lnpdf_signal = {}
        if self.snr_chisq_lnpdf_zerolag is None:
            self.snr_chisq_lnpdf_zerolag = {}
        if self.count_tracker_chi is None:
            self.count_tracker_chi = defaultdict(dict)
        if self.count_tracker_combochi is None:
            self.count_tracker_combochi = defaultdict(dict)
        if self.remove_counts_times is None:
            self.remove_counts_times = []

        super(P_of_SNR_chisq_given_dt_dphi_tref_Template, self).__init__(**kwargs)
        # FIXME see this class to produce the p(chisq | snr) from p(chisq, snr)
        # - I think
        # https://git.ligo.org/lscsoft/gstlal/-/blob/master/gstlal-inspiral/
        # python/stats/inspiral_extrinsics.py#L871
        # NOTE, with this factorization calling this "numerator" is probably a
        # bad idea.^^

        #
        # SNR, \chi^2 binning definition
        #
        self.snr_chi_binning = rate.NDBins(
            (
                rate.ATanLogarithmicBins(2.6, 26.0, 300),
                rate.ATanLogarithmicBins(chi_bin_min, chi_bin_max, chi_bin_num),
            )
        )
        self.snr_combochi_binning = rate.NDBins(
            (
                rate.ATanLogarithmicBins(2.6, 26.0, 300),
                rate.ATanLogarithmicBins(chi_bin_min, chi_bin_max, chi_bin_num),
            )
        )

        #
        # install SNR, chi^2 PDFs for noise model.
        #
        for noise_or_zerolag in ["noise", "zerolag"]:
            snr_chisq_lnpdf = getattr(self, f"snr_chisq_lnpdf_{noise_or_zerolag}")
            if not snr_chisq_lnpdf:
                for instrument in self.instruments:
                    snr_chisq_lnpdf[f"{instrument}_snr_chi"] = rate.BinnedLnPDF(
                        self.snr_chi_binning
                    )
                    snr_chisq_lnpdf[f"{instrument}_snr_combochi"] = rate.BinnedLnPDF(
                        self.snr_combochi_binning
                    )
            else:
                assert set(snr_chisq_lnpdf.keys()) == set(
                    f"{instrument}_snr_{chi}"
                    for instrument in self.instruments
                    for chi in ("chi", "combochi")
                )

        self.count_tracker_chi_temp: dict = {
            ifo: OrderedDict() for ifo in self.instruments
        }
        self.count_tracker_combochi_temp: dict = {
            ifo: OrderedDict() for ifo in self.instruments
        }

        # install SNR, chi^2 PDFs for signal model.
        if not self.snr_chisq_lnpdf_signal:
            for instrument in self.instruments:
                self.snr_chisq_lnpdf_signal[f"{instrument}_snr_chi"] = (
                    inspiral_extrinsics.NumeratorSNRCHIPDF(self.snr_chi_binning)
                )
                self.snr_chisq_lnpdf_signal[f"{instrument}_snr_combochi"] = (
                    inspiral_extrinsics.NumeratorSNRCHIPDF(self.snr_combochi_binning)
                )
        else:
            assert set(self.snr_chisq_lnpdf_signal.keys()) == set(
                f"{instrument}_snr_{chi}"
                for instrument in self.instruments
                for chi in ("chi", "combochi")
            )

        self.noise_prior_is_added = False

    def __eq__(self, other):
        return (
            super().__eq__(other)
            and self.snr_chisq_lnpdf_noise == other.snr_chisq_lnpdf_noise
            and self.snr_chisq_lnpdf_signal == other.snr_chisq_lnpdf_signal
            and self.snr_chisq_lnpdf_zerolag == other.snr_chisq_lnpdf_zerolag
            and self.count_tracker_chi == other.count_tracker_chi
            and self.count_tracker_chi_temp == other.count_tracker_chi_temp
            and self.count_tracker_combochi == other.count_tracker_combochi
            and self.count_tracker_combochi_temp == other.count_tracker_combochi_temp
            and self.remove_counts_times == other.remove_counts_times
            and self.use_combochisq == other.use_combochisq
        )

    def lnp_signal(self, **kwargs):
        """
        Technically, this returns P(chisq | SNR) via
        inspiral_extrinsics.NumeratorSNRCHIPDF.
        """
        # evaluate P(chisq | SNR, signal)
        # FIXME : stick with only autochisq for now
        lnP = 0
        if self.use_combochisq:
            chi_type = "combochi"
        else:
            chi_type = "chi"
        interps = self.lnpdfs_signal_interps
        for instrument in kwargs["snrs"]:
            key = f"{instrument}_snr_{chi_type}"
            lnP += interps[key](
                kwargs["snrs"][instrument],
                kwargs[f"{chi_type}2s_over_snr2s"][instrument],
            )
        return lnP

    def lnp_noise(self, **kwargs):
        """
        SNR and chisq are independely drawn from the estimated 2D-hitograms for each
        instrument without marginalization.
        """
        lnP = 0

        # evaluate P(SNR, chisq | noise)
        if self.use_combochisq:
            chi_type = "combochi"
        else:
            chi_type = "chi"
        interps = self.lnpdfs_noise_interps
        for instrument in kwargs["snrs"]:
            key = f"{instrument}_snr_{chi_type}"
            lnP += interps[key](
                kwargs["snrs"][instrument],
                kwargs[f"{chi_type}2s_over_snr2s"][instrument],
            )
        return lnP

    def draw_random_param(self, **kwargs):
        """

        SNR/dt/dphi can be factorized out and dt/dphi are distributed uniformly
        """
        # NOTE : this donesn't return SNR samples as they will be taken care of
        # by the subsequent p(chisq | rho) factor
        out = kwargs.copy()
        assert (
            "snrs" not in out
            or "chi2s_over_snr2s" not in out
            or "combochi2s_over_snr2s" not in out
        )
        out["snrs"] = {}
        out["chi2s_over_snr2s"] = {}
        # draw a sample for auto-chisq first
        for instrument in out["instruments"]:
            key = f"{instrument}_snr_chi"
            (
                out["snrs"][instrument],
                out["chi2s_over_snr2s"][instrument],
            ), lnP_snr_chi = self.snrchi2gens[key]()
            out["lnP_params"] += lnP_snr_chi
        # NOTE : we *reuse* the drawn sample of auto-chisq for combo-chisq.
        # Since the binning is identical between the two types of chisq, the
        # lnP_snr_chi is identical too. Then it won't lose generality as long as
        # the drawn sample and lnP_snr_chi are self-consistent. During the
        # importance sampling later on, the sample will be given different
        # weights in lnP_noise() depending on which type of chisq gets used.
        out["combochi2s_over_snr2s"] = out["chi2s_over_snr2s"].copy()
        return out

    def setup_paramgen(self):
        super(P_of_SNR_chisq_given_dt_dphi_tref_Template, self).setup_paramgen()
        # FIXME : for the time being, combochi pdf is not integrated here as
        # (SNR and combochi) sample cannot be drawn independently from auto-chi.
        # So this is disabled until we figure out how to draw combochi sample
        # conditioned by a SNR sample.
        snr_slope = 0.8 / len(self.instruments) ** 3
        self.snrchi2gens = {
            key: iter(
                lnpdf_noise.bins.randcoord(
                    ns=(snr_slope, 1.0),
                    domain=(
                        slice(self.snr_min, self.snr_max),
                        slice(self.chi2_over_snr2_min, self.chi2_over_snr2_max),
                    ),
                )
            ).__next__
            for key, lnpdf_noise in self.snr_chisq_lnpdf_noise.items()
        }

    def __iadd__(self, other):
        if self.is_finished or other.is_finished:
            raise ValueError(
                "Cannot add two P_of_SNR_chisq_given_dt_dphi_tref_Template "
                "instances after either of them is finished."
            )
        super(P_of_SNR_chisq_given_dt_dphi_tref_Template, self).__iadd__(other)

        # FIXME : don't store use_combochisq as a static attribute. Instead,
        # dynamically set while during LR evaluation and remove the below
        # checking.
        if self.use_combochisq != other.use_combochisq:
            raise ValueError(
                f"incompatible use_combochisq.\
                    (self.use_combochisq={self.use_combochisq} and\
                        other.use_combochisq={other.use_combochisq})"
            )

        # FIXME : maybe we want to prevent this from being called after either
        # of instance calls finish?
        for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
            lnpdfs_self = getattr(self, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
            lnpdfs_other = getattr(other, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
            for key, lnpdf in lnpdfs_self.items():
                lnpdf += lnpdfs_other[key]

        for chi_type in ("chi", "combochi"):
            ct_self = getattr(self, f"count_tracker_{chi_type}")
            ct_other = getattr(other, f"count_tracker_{chi_type}")
            for ifo, count_tracker in ct_other.items():
                for gpstime, _ in count_tracker.items():
                    if gpstime in list(ct_self[ifo].keys()):
                        ct_self[ifo][gpstime] = numpy.concatenate(
                            (ct_self[ifo][gpstime], ct_other[ifo][gpstime])
                        )
                    else:
                        ct_self[ifo][gpstime] = ct_other[ifo][gpstime]
        return self

    def train_noise(self, event_list):
        # this test is intended to fail if .template_ids is None:
        # must not collect trigger statistics unless we can verify
        # that they are for the correct templates. however, this test
        # should only applies to 'signal_model' triggers since
        # 'noise_model' triggers are excluded from template_ids on
        # purpose. but by definition, 'noise_model' triggers are for
        # denominator.
        template_ids = numpy.array([event.template_id for event in event_list])
        if not numpy.isin(template_ids, self.template_ids).all():
            raise ValueError(
                f"event from wrong template. Offending template ids: "
                f"{set(template_ids) - set(self.template_ids)}"
            )
        # ignore events below threshold.  the trigger generation
        # mechanism now produces sub-threshold triggers to
        # facilitate the construction of sky maps in the online
        # search.  it's therefore now our responsibility to exclude
        # them from the PDFs in the ranking statistic here.
        #
        # FIXME:  this creates an inconsistency.  we exclude events
        # from the PDFs, but we don't exclude them from the
        # evaluation of those PDFs in the .__call__() method,
        # instead we'll report that the candidate is impossible
        # because it contains a trigger in a "forbidden" region of
        # the parameter space (forbidden because we've ensured
        # nothing populates those bins).  the .__call__() methods
        # should probably be modified to exclude triggers with
        # sub-threshold SNRs just as we've excluded them here, but
        # I'm not yet sure.  instead, for the time being, we
        # resolve the problem by excluding sub-threshold triggers
        # from the "-from-triggers" method in far.py.  there is a
        # FIXME related to this same issue in that code.
        event_list_above_snr_min = []
        for event in event_list:
            if event.snr >= self.snr_min:
                event_list_above_snr_min.append(event)
        if len(event_list_above_snr_min) == 0:
            return

        # check that all the events provided correspond to the same ifo
        ifo_list = [event.ifo for event in event_list]
        assert (
            len(set(ifo_list)) == 1
        ), "events corresponding to multiple ifos provided to train_noise"
        ifo = ifo_list[0]

        # track counts in time-dependent manner at given granularity
        # NOTE: only store counts for events in the tail
        num_keys = (
            500  # max number of time keys after which old temp counts are deleted
        )

        for chi_type in ("chi", "combochi"):
            key = f"{event.ifo}_snr_{chi_type}"
            binning = getattr(self, f"snr_{chi_type}_binning")
            bins = numpy.array([_bin.boundaries for _bin in binning], dtype="object")
            ct_temp = getattr(self, f"count_tracker_{chi_type}_temp")

            noise_events = [
                (event.snr, getattr(event, f"{chi_type}sq") / event.snr**2.0)
                for event in event_list_above_snr_min
            ]
            self.snr_chisq_lnpdf_noise[key].array += numpy.histogramdd(
                numpy.array(noise_events), bins=bins
            )[0]

            # arrange events in a form suitable for the count tracker
            ct_events = {}
            for event in event_list_above_snr_min:
                if (
                    event.snr >= 6
                    and (getattr(event, f"{chi_type}sq") / event.snr**2.0) <= 4e-2
                ):
                    ct_events.setdefault(self.time_key(int(event.end)), []).append(
                        (event.snr, getattr(event, f"{chi_type}sq") / event.snr**2.0)
                    )

            for _time_key, events in ct_events.items():
                # find indices for the count tracker events
                # numpy.digitize does a similar calculation to numpy.histogramdd or
                # binning[snr, chisq/snr**2], but always returns an index greater by 1
                # numpy.digitize also requires the calculation is each dimension
                # to be done separately
                indices_snr = (
                    numpy.digitize(numpy.array(events)[:, 0], bins=bins[0]) - 1
                )
                indices_chisq = (
                    numpy.digitize(numpy.array(events)[:, 1], bins=bins[1]) - 1
                )

                # add them to the count tracker
                counts = numpy.ravel_multi_index(
                    [indices_snr, indices_chisq], binning.shape
                )
                if _time_key in ct_temp[ifo]:
                    ct_temp[ifo][_time_key] = numpy.concatenate(
                        (ct_temp[ifo][_time_key], counts)
                    )
                else:
                    ct_temp[ifo][_time_key] = counts
                while len(ct_temp[ifo]) > num_keys:
                    ct_temp[ifo].popitem(last=False)

    def train_signal(self, *args, **kwargs):
        #
        # add a prior in the SNR-chisq histogram. This won't be run more than once.
        #
        self.add_snr_chisq_signal_model(**kwargs)

    def train_zerolag(self, event):
        for chi_type in ("chi", "combochi"):
            key = f"{event.ifo}_snr_{chi_type}"
            chisq = getattr(event, f"{chi_type}sq")
            self.snr_chisq_lnpdf_zerolag[key].count[
                event.snr, chisq / event.snr**2.0
            ] += 1.0

    def store_counts(self, gracedb_times):
        gracedb_times_new = []
        for gracedb_time in gracedb_times:
            gracedb_times_new.append(self.time_key(gracedb_time))
        gracedb_times_new = list(set(gracedb_times_new))
        for gracedb_time in gracedb_times_new:
            for chi_type in ("chi", "combochi"):
                ct = getattr(self, f"count_tracker_{chi_type}")
                ct_temp = getattr(self, f"count_tracker_{chi_type}_temp")
                for ifo in ct_temp.keys():
                    if gracedb_time in ct_temp[ifo].keys():
                        # add a count in ct_temp to self.count_tracker
                        if gracedb_time in ct[ifo].keys():
                            ct[ifo][gracedb_time] = numpy.concatenate(
                                (ct[ifo][gracedb_time], ct_temp[ifo][gracedb_time])
                            )
                        else:
                            ct[ifo][gracedb_time] = ct_temp[ifo][gracedb_time]
                        # remove the transferred counts from self.count_tracker_chi_temp
                        del ct_temp[ifo][gracedb_time]

    def remove_counts(self, gps_time_list):
        # this method subtracts triggers tracked by self.count_tracker
        # associated with one of the given gps time from the original
        # background
        if len(gps_time_list) == 0:
            return
        gps_time_list_new = []
        for gps_time in gps_time_list:
            gps_time_list_new.append(self.time_key(gps_time))
        gps_time_list_new = list(set(gps_time_list_new))
        for key, lnpdf in self.snr_chisq_lnpdf_noise.items():
            chi_type = key.split("_")[-1]
            binning = getattr(self, f"snr_{chi_type}_binning")
            ct = getattr(self, f"count_tracker_{chi_type}")
            ifo = key.split("_")[0]
            for gps_time in ct[ifo].keys():
                if gps_time not in gps_time_list_new:
                    continue
                for bin_id in ct[ifo][gps_time]:
                    (snr_ind, chi_ind) = numpy.unravel_index(bin_id, binning.shape)
                    assert lnpdf.array[snr_ind, chi_ind] - 1 >= 0.0, (
                        "Negative values in PDF while removing counts in "
                        + ifo
                        + " at time "
                        + str(gps_time)
                    )
                    lnpdf.array[snr_ind, chi_ind] -= 1

    # size and duration: useful stuff for the count tracker
    def time_key(self, time):
        size = 10  # granularity for tracking counts
        return int(time) - int(time) % size

    def copy(self):
        new = super(P_of_SNR_chisq_given_dt_dphi_tref_Template, self).copy()
        for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
            lnpdfs_self = getattr(self, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
            lnpdfs_new = getattr(new, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
            for key, lnpdf in lnpdfs_self.items():
                lnpdfs_new[key] = lnpdf.copy()
        for attr in [
            "chi2_over_snr2_min",
            "chi2_over_snr2_max",
            "chi_bin_min",
            "chi_bin_max",
            "chi_bin_num",
        ]:
            setattr(new, attr, getattr(self, attr))
        for chi_type in ("chi", "combochi"):
            setattr(
                new,
                f"count_tracker_{chi_type}",
                getattr(self, f"count_tracker_{chi_type}").copy(),
            )
        new.remove_counts_times = self.remove_counts_times.copy()
        new.use_combochisq = self.use_combochisq

        new = type(self)(**(new.__dict__))
        return new

    def finish(self, add_zerolag=False, **kwargs):
        #
        # add a prior in the SNR-chisq histogram. This won't be run more than once.
        #
        if self.is_finished:
            raise NotImplementedError(
                ".finish()ing a .finish()ed LnLRDensity object is forbidden"
            )
        self.add_snr_chisq_noise_prior(number_of_events=1)

        snr_kernel_width_at_8 = 8.0
        chisq_kernel_width = 0.08
        sigma = 10.0
        extrap_snr_max = 20
        chi2 = stats.chi2(df=2)
        self.remove_counts(self.remove_counts_times)
        for which in ["signal", "noise", "zerolag"]:
            snr_chisq_lnpdfs = getattr(self, f"snr_chisq_lnpdf_{which}")
            for key, lnpdf in snr_chisq_lnpdfs.items():
                if which == "noise":
                    #
                    # Gaussian extrapotion
                    # This is meant to fill the gap between collected background
                    # counts and the counts expected from purely Gaussian noise. See
                    # https://dcc.ligo.org/DocDB/0196/G2401764/001/KDE%20update.pdf
                    # for more details
                    #
                    snr_bins, chisq_bins = lnpdf.bins
                    snrindices = snr_bins[self.snr_min : extrap_snr_max]
                    rcossindices = chisq_bins[extrap_snr_max**-2 : self.snr_min**-2]
                    snr_array, dsnr = (
                        lnpdf.bins[0].centres()[snrindices],
                        lnpdf.bins[0].upper()[snrindices]
                        - lnpdf.bins[0].lower()[snrindices],
                    )
                    chisq_array, _ = (
                        lnpdf.bins[1].centres()[rcossindices],
                        lnpdf.bins[1].upper()[rcossindices]
                        - lnpdf.bins[1].lower()[rcossindices],
                    )
                    counts_tot = lnpdf.array.sum()
                    counts = lnpdf.array[snrindices, rcossindices]

                    snr_grid = snr_array[:, numpy.newaxis] * numpy.ones(counts.shape)
                    dsnr_grid = dsnr[:, numpy.newaxis] * numpy.ones(counts.shape)
                    chisq_grid = (
                        chisq_array[numpy.newaxis, :] * (snr_array**2)[:, numpy.newaxis]
                    )
                    counts_extrap = numpy.zeros(counts.shape)

                    logchisq_delta = 0.02
                    logchisq_range = 0.5
                    for logchisq in numpy.arange(
                        -logchisq_range, logchisq_range, step=logchisq_delta
                    ):
                        mask = (
                            (numpy.log(chisq_grid) > logchisq)
                            & (numpy.log(chisq_grid) <= logchisq + logchisq_delta)
                            & (counts >= 10)
                        )
                        if not len(counts[mask]):
                            continue

                        # convert from probabilty density to pure probability
                        prob_gaussian = chi2.pdf(snr_grid**2) * 2 * snr_grid * dsnr_grid
                        counts_gaussian = (
                            prob_gaussian
                            * numpy.sum(counts[mask])
                            / numpy.sum(prob_gaussian[mask])
                        )
                        mask_extrap = (
                            (numpy.log(chisq_grid) > logchisq)
                            & (numpy.log(chisq_grid) <= logchisq + logchisq_delta)
                            & (counts < counts_gaussian)
                            & (counts < 1)
                        )
                        counts_extrap[mask_extrap] = counts_gaussian[mask_extrap]
                    lnpdf.array[snrindices, rcossindices] += counts_extrap

                    # renormalize with the old counts
                    lnpdf.array *= counts_tot / lnpdf.array.sum()

                    #
                    # add zerolag counts if necessary
                    #
                    if add_zerolag:
                        lnpdf += self.snr_chisq_lnpdf_zerolag[key]

                    #
                    # Apply KDE
                    #
                    # construct the density estimation kernel.  be
                    # extremely conservative and assume only 1 in 10
                    # samples are independent, but assume there are
                    # always at least 1e7 samples.
                    numsamples = max(lnpdf.array.sum() / 10.0 + 1.0, 1e6)
                    snr_bins, chisq_bins = lnpdf.bins
                    snr_per_bin_at_8 = (snr_bins.upper() - snr_bins.lower())[
                        snr_bins[8.0]
                    ]
                    chisq_per_bin_at_0_02 = (chisq_bins.upper() - chisq_bins.lower())[
                        chisq_bins[0.02]
                    ]

                    # apply Silverman's rule so that the width scales
                    # with numsamples**(-1./6.) for a 2D PDF
                    snr_kernel_bins = (
                        snr_kernel_width_at_8
                        / snr_per_bin_at_8
                        / numsamples ** (1.0 / 6.0)
                    )
                    chisq_kernel_bins = (
                        chisq_kernel_width
                        / chisq_per_bin_at_0_02
                        / numsamples ** (1.0 / 6.0)
                    )

                    # check the size of the kernel. We don't ever let
                    # it get smaller than the 6.5 times the bin size for
                    # snr width and 10.5 times the bin size for chisq width
                    # These values are taken from a 40-day analysis period
                    if snr_kernel_bins < 6.5:
                        snr_kernel_bins = 6.5
                        warnings.warn(
                            "Replacing snr kernel bins with 6.5", stacklevel=2
                        )
                    if chisq_kernel_bins < 10.5:
                        chisq_kernel_bins = 10.5
                        warnings.warn(
                            "Replacing chisq kernel bins with 10.5", stacklevel=2
                        )

                    # convolve bin count with density estimation kernel
                    rate.filter_array(
                        lnpdf.array,
                        rate.gaussian_window(
                            snr_kernel_bins, chisq_kernel_bins, sigma=sigma
                        ),
                    )

                else:
                    print("skipping KDE smoothing...", file=sys.stderr)

                # zero everything below the SNR cut-off.  need to
                # do the slicing ourselves to avoid zeroing the
                # at-threshold bin
                lnpdf.array[: lnpdf.bins[0][self.snr_min], :] = 0.0

                # normalize what remains
                lnpdf.normalize()
            setattr(
                self,
                f"lnpdfs_{which}_interps",
                self.mkinterps(snr_chisq_lnpdfs),
            )

    @property
    def is_finished(self):
        return all(
            hasattr(self, f"lnpdfs_{which}_interps")
            for which in ["signal", "noise", "zerolag"]
        )

    def create_plots(
        self,
        savedir=None,
        seg=(0, 0),
        output_format="png",
        verbose=False,
        **kwargs,
    ):
        from strike import utilities as strikeutils
        from strike.plots import stats as plotstats

        figs_dict = {}
        for snr_chi_type in ("background_pdf", "injection_pdf", "LR"):
            for instrument in self.instruments:
                for chi_type in ("chi", "combochi"):
                    combochisq = True if chi_type == "combochi" else False
                    if (
                        "snrs" in kwargs
                        and instrument in kwargs["snrs"]
                        and f"{chi_type}2s_over_snr2s" in kwargs
                        and instrument in kwargs[f"{chi_type}2s_over_snr2s"]
                    ):
                        snr = kwargs["snrs"][instrument]
                        chisq = kwargs[f"{chi_type}2s_over_snr2s"][instrument] * snr**2
                    else:
                        snr = None
                        chisq = None
                    fig = plotstats.plot_snr_chi_pdf(
                        self,
                        instrument,
                        snr_chi_type,
                        200,
                        event_snr=snr,
                        event_chisq=chisq,
                        combochisq=combochisq,
                        sngls=None,
                    )
                    filename = f"PLOT_SNR{chi_type.upper()}2_{snr_chi_type.upper()}"  # noqa: E501
                    plotname = strikeutils.T050017_filename(
                        instrument,
                        filename,
                        seg,
                        output_format,
                        path="" if savedir is None else savedir,
                    )
                    figs_dict[plotname] = fig
                    if fig is None:
                        if verbose:
                            print(
                                "Failing to generate plot: %s" % filename,
                                file=sys.stderr,
                            )
                        continue
                    elif verbose:
                        print(f"Generating {plotname} ...")

                    if savedir is not None:
                        fig.savefig(plotname)
                        if verbose:
                            print(f"Saving {plotname} ...")
        return figs_dict

    def to_xml(self, name=LIGOLW_BASE_NAME):
        if self.is_finished:
            raise NotImplementedError(
                "writing .finish()'ed LnLRDensity object to disk is forbidden"
            )

        xml = super(P_of_SNR_chisq_given_dt_dphi_tref_Template, self).to_xml(name)
        xml.appendChild(
            ligolw_param.Param.from_pyvalue("use_combochisq", int(self.use_combochisq))
        )
        elem = ligolw.LIGO_LW()
        elem.Name = "remove_counts_times:pylal_rate_binnedarray"
        elem.appendChild(
            ligolw_array.Array.build("array", numpy.array(self.remove_counts_times))
        )
        xml.appendChild(elem)
        for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
            for key, lnpdf in getattr(
                self, f"snr_chisq_lnpdf_{signal_noise_zerolag}"
            ).items():
                key = signal_noise_zerolag + "-" + key
                # never write PDFs to disk without ensuring the
                # normalization metadata is up to date
                lnpdf.normalize()
                xml.appendChild(lnpdf.to_xml(key))
        for attr in [
            "chi2_over_snr2_min",
            "chi2_over_snr2_max",
            "chi_bin_min",
            "chi_bin_max",
            "chi_bin_num",
        ]:
            xml.appendChild(ligolw_param.Param.from_pyvalue(attr, getattr(self, attr)))
        for chi_type in ("chi", "combochi"):
            ct = getattr(self, f"count_tracker_{chi_type}")
            for ifo in ct.keys():
                elem = ligolw.LIGO_LW()
                elem.Name = (
                    ifo + f"_count_tracker_{chi_type}_gps:pylal_rate_binnedarray"
                )
                elem.appendChild(
                    ligolw_array.Array.build("array", numpy.array(list(ct[ifo].keys())))
                )
                xml.appendChild(elem)
                for gps_time in ct[ifo].keys():
                    elem = ligolw.LIGO_LW()
                    elem.Name = (
                        ifo
                        + "_"
                        + str(gps_time)
                        + f"_count_tracker_{chi_type}:pylal_rate_binnedarray"
                    )
                    elem.appendChild(
                        ligolw_array.Array.build(
                            "array", numpy.array(ct[ifo][gps_time])
                        )
                    )
                    xml.appendChild(elem)
        return xml

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        self = super(P_of_SNR_chisq_given_dt_dphi_tref_Template, cls).from_xml(
            xml, name
        )
        for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
            snr_chisq_lnpdfs = getattr(self, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
            for key, lnpdf in snr_chisq_lnpdfs.items():
                snr_chisq_lnpdfs[key] = lnpdf.from_xml(
                    xml, signal_noise_zerolag + "-" + key
                )
                # never write PDFs to disk without ensuring the
                # normalization metadata is up to date
            setattr(self, f"snr_chisq_lnpdf_{signal_noise_zerolag}", snr_chisq_lnpdfs)
        for attr in [
            "chi2_over_snr2_min",
            "chi2_over_snr2_max",
            "chi_bin_min",
            "chi_bin_max",
            "chi_bin_num",
        ]:
            try:
                value = ligolw_param.Param.get_param(xml, attr).value
            except ValueError:
                # NOTE: This might silently do the wrong thing. However, at the
                # time this change was introduced, every LR file created was using
                # the values in the default config, so we do not expect to run
                # into a situation where this is doing the wrong thing.
                value = default_config[attr]
            setattr(self, attr, value)
        try:
            elem = rate.BinnedArray.get_xml_root(xml, "remove_counts_times")
            self.remove_counts_times = ligolw_array.Array.get_array(
                elem, "array"
            ).array.tolist()
        except ValueError:
            print("No remove_counts data to load", file=sys.stderr)
        for chi_type in ("chi", "combochi"):
            ct_gpstimes = {ifo: [] for ifo in self.instruments}
            ct = {ifo: {} for ifo in self.instruments}
            for ifo in self.instruments:
                try:
                    elem = rate.BinnedArray.get_xml_root(
                        xml, ifo + f"_count_tracker_{chi_type}_gps"
                    )
                    ct_gpstimes[ifo] = ligolw_array.Array.get_array(elem, "array").array
                    for gps_time in ct_gpstimes[ifo]:
                        elem = rate.BinnedArray.get_xml_root(
                            xml,
                            ifo + "_" + str(gps_time) + f"_count_tracker_{chi_type}",
                        )
                        ct[ifo][gps_time] = ligolw_array.Array.get_array(
                            elem, "array"
                        ).array
                except ValueError:
                    print(
                        f"No count_tracker data to load for ifo: {ifo} {chi_type}",
                        file=sys.stderr,
                    )
            setattr(self, f"count_tracker_{chi_type}", ct)
        try:
            self.use_bankchisq = bool(
                ligolw_param.Param.get_param(xml, "use_combochisq").value
            )
        except ValueError:
            # FIXME : remove this try/except when we are confident all files
            # contain the use_bankchisq attribute
            self.use_combochisq = False

        self = cls(**(self.__dict__))
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = super(P_of_SNR_chisq_given_dt_dphi_tref_Template, cls).from_gstlal(
            rankingstat_gstlal
        )
        key_mapping = {
            "signal": "numerator",
            "noise": "denominator",
            "zerolag": "zerolag",
        }
        for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
            lnP_gstlal = getattr(rankingstat_gstlal, key_mapping[signal_noise_zerolag])
            setattr(
                self,
                f"snr_chisq_lnpdf_{signal_noise_zerolag}",
                {
                    key.replace("bankchi", "combochi"): lnpdf
                    for key, lnpdf in lnP_gstlal.densities.items()
                },
            )

        self.count_tracker_chi = rankingstat_gstlal.denominator.count_tracker
        if hasattr(rankingstat_gstlal.denominator, "count_tracker_bankchi"):
            self.count_tracker_combochi = (
                rankingstat_gstlal.denominator.count_tracker_bankchi
            )
        else:
            self.count_tracker_combochi = None
        self.remove_counts_times = rankingstat_gstlal.denominator.remove_counts_times
        if hasattr(rankingstat_gstlal.denominator, "use_bankchisq"):
            self.use_combochisq = rankingstat_gstlal.denominator.use_bankchisq
        else:
            self.use_combochisq = False
        if hasattr(rankingstat_gstlal.numerator, "skip_kde"):
            self.skip_kde = rankingstat_gstlal.numerator.skip_kde
        self = cls(**(self.__dict__))
        return self

    def mkinterps(self, lnpdfs):
        return dict((key, lnpdf.mkinterp()) for key, lnpdf in lnpdfs.items())

    def add_snr_chisq_signal_model(
        self,
        lambda_sum,
        lambdasq_sum,
        lambda_etasq_sum,
        lambdasq_etasq_sum,
        mismatch_range=(0.001, 0.30),
        verbose=False,
    ):
        for chi_type in ("chi", "combochi"):
            key = f"{chi_type}sq"
            for instrument in self.instruments:
                inspiral_extrinsics.NumeratorSNRCHIPDF.add_signal_model_analytic(
                    self.snr_chisq_lnpdf_signal[f"{instrument}_snr_{chi_type}"],
                    lambda_sum[key][instrument],
                    lambdasq_sum[key][instrument],
                    lambda_etasq_sum[key][instrument],
                    lambdasq_etasq_sum[key][instrument],
                    mismatch_range,
                    snr_slice=slice(self.snr_min, self.snr_max),
                    chi2_slice=slice(self.chi2_over_snr2_min, self.chi2_over_snr2_max),
                    verbose=verbose,
                )
                self.snr_chisq_lnpdf_signal[f"{instrument}_snr_{chi_type}"].normalize()

        #
        # after next time, this will be passed
        #
        def add_snr_chisq_signal_model(*args, **kwargs):
            pass

        self.add_snr_chisq_signal_model = add_snr_chisq_signal_model

    def add_snr_chisq_noise_prior(self, number_of_events=1):
        #
        # populate snr,chi2 binnings with a slope to force
        # higher-SNR events to be assesed to be more significant
        # when in the regime beyond the edge of measured or even
        # extrapolated background.
        #

        if self.noise_prior_is_added:
            return

        # pick a canonical PDF to definine the binning (we assume
        # they're all the same and only compute this array once to
        # save time

        lnpdf = list(self.snr_chisq_lnpdf_noise.values())[0]
        arr = numpy.zeros_like(lnpdf.array)

        snrindices, rcossindices = lnpdf.bins[self.snr_min : 1e10, 1e-6:1e2]
        snr, dsnr = (
            lnpdf.bins[0].centres()[snrindices],
            lnpdf.bins[0].upper()[snrindices] - lnpdf.bins[0].lower()[snrindices],
        )
        rcoss, drcoss = (
            lnpdf.bins[1].centres()[rcossindices],
            lnpdf.bins[1].upper()[rcossindices] - lnpdf.bins[1].lower()[rcossindices],
        )

        # This adds a faint power law that falls off faster than GWs
        # but not exponential (to avoid numerical errors). It has
        # approximately the same value at SNR 8 as does exp(-8**2 / 2.)
        # NOTE : experiment a modified prior by the survival probability through
        # peak finding during filtering
        k = 0
        n = 400
        psnr = binom.pmf(k, n, numpy.exp(-(snr**2) / 2.0)) * snr**-15
        # psnr = snr**-5
        psnr = numpy.outer(psnr, numpy.ones(len(rcoss)))
        vol = numpy.outer(dsnr, drcoss)
        # arr[snrindices, rcossindices] = psnr
        arr[snrindices, rcossindices] = psnr * vol

        # normalize to the requested count.  give 99% of the
        # requested events to this portion of the model
        arr *= number_of_events / arr.sum()

        for _, lnpdf in self.snr_chisq_lnpdf_noise.items():
            # add in the noise model
            lnpdf.array += arr
            # re-normalize
            lnpdf.normalize()

        self.noise_prior_is_added = True


class P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(PFactor):
    igwn_ligolw_default_name = "P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template"

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(self, **kwargs):
        super(P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, self).__init__(
            **kwargs
        )

    def lnp_signal(self, **kwargs):
        """
        Assume signals have a random phase of coalescence measured in a reference frame
        """
        return 0.0

    def lnp_noise(self, **kwargs):
        """
        Assume noise has a random phase of coalescence measured in a reference frame
        """
        return 0.0

    def draw_random_param(self, **kwargs):
        out = kwargs.copy()
        assert "phi_ref" not in out
        out["phi_ref"] = random.uniform(0, self.two_pi)
        return out

    def __iadd__(self, other):
        self = super(P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, self).__iadd__(
            other
        )
        return self

    def copy(self):
        new = super(P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, self).copy()
        return new

    def to_xml(self, name=LIGOLW_BASE_NAME):
        xml = super(P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, self).to_xml(
            name
        )
        return xml

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        self = super(P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, cls).from_xml(
            xml, name
        )
        self = cls(**(self.__dict__))
        return self

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        self = super(
            P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, cls
        ).from_gstlal(rankingstat_gstlal)
        return self


class LnLRDensity(object):
    # Order matters!!
    # These need to be evaluated such that dependencies are met
    necessary_terms = {
        "P_of_Template": P_of_Template,
        "P_of_tref_Dh": P_of_tref_given_Template,
        "P_of_ifos": P_of_ifos_given_tref,
        "P_of_dt_dphi": P_of_dt_dphi_given_tref_Template,
        "P_of_SNR_chisq": P_of_SNR_chisq_given_dt_dphi_tref_Template,
        "P_of_phiref": P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template,
    }

    igwn_ligolw_name_suffix = "strike_lnlrdensity"

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(self, **kwargs):
        # ORDER MATTERS (python 3.6 preserves dictionary order)
        self.terms = {t: kwargs.pop(t) for t in self.necessary_terms}
        for k in kwargs:
            setattr(self, k, kwargs[k])

    def __eq__(self, other):
        return isinstance(other, LnLRDensity) and self.terms == other.terms

    def __iadd__(self, other):
        if type(other) is not type(self):
            raise TypeError(other)
        for term in self.terms:
            self.terms[term] += other.terms[term]
        return self

    @property
    def snr_min(self):
        return self.terms["P_of_SNR_chisq"].snr_min

    @property
    def segmentlists(self):
        return self.terms["P_of_tref_Dh"].triggerrates.segmentlistdict()

    @property
    def is_finished(self):
        return all(term.is_finished for term in self.terms.values())

    def train_noise(self, event_list):
        for term in self.terms.values():
            term.train_noise(event_list)

    def train_signal(self, event, **kwargs):
        for term in self.terms.values():
            term.train_signal(event, **kwargs)

    def copy(self, frankenstein=False):
        # NOTE : "P_of_template" term needs to be copied for a frankenstein
        # instance, because its counts_by_template_ids data is subject to change
        # during finish() and further change in the original data after finish()
        # is not allowed by defnition.  Also, this way is consistent with the
        # idea that any data-driven data product except horizon_history and
        # trigger_rates are static in frankenstein instance.
        return type(self)(
            **{
                k: (
                    v.copy()
                    if not frankenstein or k in ["P_of_SNR_chisq", "P_of_Template"]
                    else v
                )
                for k, v in self.terms.items()
            }
        )

    def create_plots(self, **kwargs):
        figs_dict = {}
        for term in self.terms.values():
            figs_dict.update(term.create_plots(**kwargs))
        return figs_dict

    def finish(self, **kwargs):
        for term in self.terms.values():
            try:
                term.finish(**kwargs)
            except NotImplementedError:
                pass

    def setup_paramgen(self):
        for term in self.terms.values():
            term.setup_paramgen()

    def random_params(self):
        kwargs = {"lnP_params": 0}
        for term in self.terms.values():
            kwargs.update(term.draw_random_param(**kwargs))
        lnP_params = kwargs.pop("lnP_params")
        return (), kwargs, lnP_params

    def random_params_gen(self):
        self.setup_paramgen()
        self.finish()
        while 1:
            # FIXME : this error handling with ValueError might let the sampling
            # slently continue depite potential critical ValueError during
            # sampling or LR evaluation. Come up with a better error handling.
            try:
                yield self.random_params()
            except ValueError:
                continue

    def denominator(self, terms_dict=False, **kwargs):
        lnPs = {}
        for term in self.terms:
            lnPs[term] = self.terms[term].lnp_noise(**kwargs)
        lnPs["total"] = sum(lnPs.values())
        return lnPs if terms_dict else lnPs["total"]

    def numerator(self, terms_dict=False, **kwargs):
        lnPs = {}
        for term in self.terms:
            lnPs[term] = self.terms[term].lnp_signal(**kwargs)
        lnPs["total"] = sum(lnPs.values())
        return lnPs if terms_dict else lnPs["total"]

    def to_xml(self, name=LIGOLW_BASE_NAME):
        # Use the class's own name suffix, not the instance's (which may be
        # from a subclass)
        xml = ligolw.LIGO_LW({"Name": f"{LnLRDensity.igwn_ligolw_name_suffix}:{name}"})
        for _, c in self.terms.items():
            xml.appendChild(c.to_xml(name=name))
        return xml

    @classmethod
    def get_xml_root(cls, xml, name=LIGOLW_BASE_NAME):
        """
        Sub-classes can use this in their overrides of the
        .from_xml() method to find the root element of the XML
        serialization.
        """
        name = f"{cls.igwn_ligolw_name_suffix}:{name}"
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
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        xml = cls.get_xml_root(xml, name)
        return cls(
            **{term: c.from_xml(xml, name) for term, c in cls.necessary_terms.items()}
        )

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        return cls(
            **{
                term: c.from_gstlal(rankingstat_gstlal)
                for term, c in cls.necessary_terms.items()
            }
        )


#
# =============================================================================
#
#                              Likelihood Ratio class
#
# =============================================================================
#


def kwarggeniter(d, min_instruments):
    d = tuple(sorted(d.items()))
    return map(
        dict,
        itertools.chain(
            *(itertools.combinations(d, i) for i in range(min_instruments, len(d) + 1))
        ),
    )


def kwarggen(
    segments,
    snrs,
    chi2s_over_snr2s,
    combochi2s_over_snr2s,
    phase,
    dt,
    template_id,
    min_instruments,
):
    # segments and template_id held fixed
    for snrs, chi2s_over_snr2s, combochi2s_over_snr2s, phase, dt in zip(  # noqa: B020
        kwarggeniter(snrs, min_instruments),
        kwarggeniter(chi2s_over_snr2s, min_instruments),
        kwarggeniter(combochi2s_over_snr2s, min_instruments),
        kwarggeniter(phase, min_instruments),
        kwarggeniter(dt, min_instruments),
    ):
        yield {
            "segments": segments,
            "snrs": snrs,
            "chi2s_over_snr2s": chi2s_over_snr2s,
            "combochi2s_over_snr2s": combochi2s_over_snr2s,
            "phase": phase,
            "dt": dt,
            "template_id": template_id,
        }


class LnLikelihoodRatio(
    snglcoinc.LnLikelihoodRatioMixin, LnLRDensity
):  # type: ignore[name-defined]
    igwn_ligolw_name_suffix = "strike_lnlikelihoodratio"

    # Type annotations for attributes set by @initializer
    snr_chisq_lnpdf_noise: dict
    snr_chisq_lnpdf_signal: dict

    #
    # Default content handler for loading LnLikelihoodRatio objects from XML
    # documents
    #

    @ligolw_array.use_in
    @ligolw_param.use_in
    @lsctables.use_in
    class LIGOLWContentHandler(ligolw.LIGOLWContentHandler):
        pass

    # NOTE : this decorator automatically set all the arguments in __init__()
    # as its attributes.
    @initializer
    def __init__(
        self,
        template_ids: Optional[tuple] = None,
        instruments: frozenset = frozenset(("H1", "L1", "V1")),
        min_instruments: int = 1,
        network_snrsq_threshold: float = default_config["network_snrsq_threshold"],
        counts_by_template_id: Optional[dict] = None,
        population_model_file: Optional[str] = None,
        dtdphi_file: Optional[str] = None,
        delta_t: float = 0.005,
        snr_chisq_lnpdf_noise: Optional[dict] = None,
        snr_chisq_lnpdf_signal: Optional[dict] = None,
        triggerrates=None,
        horizon_history=None,
        horizon_factors=None,
        idq_file=None,
        **kwargs,
    ):
        if self.snr_chisq_lnpdf_noise is None:
            self.snr_chisq_lnpdf_noise = {}
        if self.snr_chisq_lnpdf_signal is None:
            self.snr_chisq_lnpdf_signal = {}
        if counts_by_template_id is None:
            if template_ids is not None:
                self.counts_by_template_id = {k: 0 for k in template_ids}
            else:
                self.counts_by_template_id = {}
        for term, term_cls in self.necessary_terms.items():
            if term not in kwargs or kwargs[term] is None:
                kwargs[term] = term_cls(**(self.__dict__))
        super().__init__(**kwargs)

        # lock
        # self.lock = get_lock()

    def __eq__(self, other):
        return (
            isinstance(other, LnLikelihoodRatio)
            and super().__eq__(other)
            and (self.template_ids == other.template_ids).all()
            and self.min_instruments == other.min_instruments
            and self.idq_file == other.idq_file
            and self.counts_by_template_id == other.counts_by_template_id
            and self.population_model_file == other.population_model_file
            and self.triggerrates == other.triggerrates
            and self.delta_t == other.delta_t
            and self.horizon_history == other.horizon_history
            and self.horizon_factors == other.horizon_factors
            and self.dtdphi_file == other.dtdphi_file
            and self.snr_chisq_lnpdf_noise == other.snr_chisq_lnpdf_noise
            and self.snr_chisq_lnpdf_signal == other.snr_chisq_lnpdf_signal
        )

    def fast_path_cut(self, snrs, chi2s_over_snr2s, **kwargs):
        """
        Return True if the candidate described by kwargs should be
        cut, False otherwise.  Used to fast-path out of the full
        likelihood evaluation, and to drop coincs from the
        coincidence engine to reduce data rate.

        NOTE:  surviving this cut is not an endorsement of the
        candidate, many candidates that survive this cut will
        subsequently be discarded for other reasons.  This code is
        only intended to achieve a computationally efficient data
        rate reduction that does not negatively impact the search
        sensitivity.
        """
        if len(snrs) < self.min_instruments:
            # remove triggers whose ifos are less than min_instrument requirement
            return True
        elif sum(snr**2.0 for snr in snrs.values()) < self.network_snrsq_threshold:
            # network SNR cut
            return True
        elif (
            any(snr > self.terms["P_of_SNR_chisq"].snr_max for snr in snrs.values())
            or any(
                chi2_over_snr2 < self.terms["P_of_SNR_chisq"].chi2_over_snr2_min
                for chi2_over_snr2 in chi2s_over_snr2s.values()
            )
            or any(
                chi2_over_snr2 > self.terms["P_of_SNR_chisq"].chi2_over_snr2_max
                for chi2_over_snr2 in chi2s_over_snr2s.values()
            )
        ):
            # check if the given trigger is outside of SNR-chisq boundaries.
            return True
        else:
            return False

    def __call__(self, terms_dict=False, **kwargs):
        """
        Evaluate the ranking statistic.
        """
        lnPs = {}
        # fast-path cut
        if self.fast_path_cut(**kwargs):
            lnPs["LR"] = {"total": NegInf}
            logger = logging.getLogger("LR_components")
            debug_msg = "\n".join(
                f"{key1}:" + "\n".join(f"{key2}:{val2}" for key2, val2 in val1.items())
                for key1, val1 in lnPs.items()
            )
            logger.debug("%s", debug_msg)
            return lnPs if terms_dict else lnPs["LR"]["total"]

        # ranking statistic is only defined for SNRs at or above
        # the threshold. Now that sgnl-inspiral generates
        # sub-threshold triggers and we need to be
        # certain they don't leak into here.
        assert all(
            snr >= self.terms["P_of_SNR_chisq"].snr_min
            for snr in kwargs["snrs"].values()
        )

        # full ln L ranking stat.  we define the ranking statistic
        # to be the largest ln L from all allowed subsets of
        # triggers. Maximizes over higher than double IFO combos.
        # LnLRDensity doesn't have a call method, so this resolves correctly.
        lnPs["numerator"] = self.numerator(terms_dict=True, **kwargs)
        lnPs["denominator"] = self.denominator(terms_dict=True, **kwargs)
        lnPs["LR"] = {
            term: lnPs["numerator"][term] - lnPs["denominator"][term]
            for term in lnPs["numerator"]
        }
        lnPs["singles_penalty"] = 0.0 if len(kwargs["snrs"]) > 1 else -13.0
        lnPs["LR"]["total"] += lnPs["singles_penalty"]
        logger = logging.getLogger("LR_components")
        logger.debug("Trigger parameters")
        debug_params = ", ".join(f"{key}:{val}" for key, val in kwargs.items())
        logger.debug("%s", debug_params)
        logger.debug("LR terms")
        debug_terms = "\n".join(f"{key}:{val}" for key, val in lnPs.items())
        logger.debug("%s", debug_terms)
        logger.debug("\n")
        # FIXME: This is already done in the __call__ method of
        # snglcoinc.LnLikelihoodRatioMixin
        # Don't repeat this here and instead call that method here
        if math.isinf(lnPs["numerator"]["total"]) and math.isinf(
            lnPs["denominator"]["total"]
        ):
            if lnPs["numerator"]["total"] < 0.0 and lnPs["denominator"]["total"] < 0.0:
                return NegInf
            if lnPs["numerator"]["total"] > 0.0 and lnPs["denominator"]["total"] > 0.0:
                warnings.warn("inf/inf encountered", stacklevel=2)
        return lnPs if terms_dict else lnPs["LR"]["total"]

    def kwargs_from_triggers(self, triggers, offsetvector):
        """
        Constructs the key-word arguments to be passed to
        .__call__() from a sequence of single-detector triggers
        constituting a coincident candidate collected with the
        given offset vector.  For internal use by the
        *_from_triggers() methods.
        """
        #
        # exclude triggers that are below the SNR threshold.  this
        # is easier to do here, when what we have is triggers, than
        # in the .__call__() method where their parameters have
        # already been mixed into the kwargs.
        #

        triggers = tuple(
            trigger for trigger in triggers if trigger["snr"] >= self.snr_min
        )

        # return ad-hoc kwargs in the case where ifos above the SNR threshold is
        # less than the min_instrument requirement so that fast_path_cut will be
        # applied during .__call__()
        if len(triggers) < self.min_instruments:
            return dict(
                instruments=frozenset(trigger["ifo"] for trigger in triggers),
                snrs=dict((trigger["ifo"], trigger["snr"]) for trigger in triggers),
                chi2s_over_snr2s=dict(
                    (trigger["ifo"], trigger["chisq"] / trigger["snr"] ** 2.0)
                    for trigger in triggers
                ),
            )

        #
        # pick a random, but reproducible, trigger to provide a
        # reference timestamp for, e.g, the \Delta t's between
        # instruments and the time spanned by the candidate.
        #
        # the trigger times are conveyed as offsets-from-epoch.
        # the trigger times are taken to be their time-shifted
        # values, the time-shifted reference trigger is used to
        # define the epoch.  the objective here is to allow the
        # trigger times to be converted to floats without loss of
        # precision, without losing knowledge of the \Delta t's
        # between triggers, and in such a way that singles always
        # have a time-shifted offset-from-epoch of 0.
        #
        # for the time spanned by the event, we need a segment for
        # every instrument whether or not it provided a trigger,
        # and reflecting the offset vector that was considered when
        # this candidate was formed (the ranking statistic needs to
        # know when it was we were looking for triggers in the
        # instruments that failed to provide them).  for
        # instruments that do not provide a trigger, we time-shift
        # the reference trigger's interval under the assumption
        # that because we use exact-match coincidence the interval
        # is the same for all instruments.
        #

        reference = min(triggers, key=lambda trigger: trigger["ifo"])
        ref_end, ref_offset = reference["time"], offsetvector[reference["ifo"]]
        ref_phi = reference["phase"]
        template_id = reference["_filter_id"]
        if template_id not in self.template_ids:
            raise ValueError(
                "event IDs %s are from the wrong template"
                % ", ".join(
                    sorted(str(trigger["__trigger_id"]) for trigger in triggers)
                )
            )
        # segment spanned by reference event
        seg = segments.segment(ref_end - reference["template_duration"], ref_end)
        # initially populate segs dictionary shifting reference
        # instrument's segment according to offset vectors
        segs = dict(
            (instrument, seg.shift(ref_offset - offsetvector[instrument]))
            for instrument in self.instruments
        )
        # for any any real triggers we have, use their true
        # intervals
        segs.update(
            (
                trigger["ifo"],
                segments.segment(
                    trigger["time"] - trigger["template_duration"], trigger["time"]
                ),
            )
            for trigger in triggers
        )

        triggers_per_second_per_template = self.compute_triggers_per_sec(segments=segs)
        # done
        return dict(
            segments=segs,
            horizons=self.terms["P_of_tref_Dh"].local_mean_horizon_distance(
                segs, template_id=template_id
            ),
            instruments=frozenset(trigger["ifo"] for trigger in triggers),
            snrs=dict((trigger["ifo"], trigger["snr"]) for trigger in triggers),
            chi2s_over_snr2s=dict(
                (trigger["ifo"], trigger["chisq"] / trigger["snr"] ** 2.0)
                for trigger in triggers
            ),
            phi_ref=ref_phi,
            dphi=dict(
                (trigger["ifo"], trigger["phase"] - ref_phi) for trigger in triggers
            ),
            t_ref=ref_end + ref_offset,
            dt=dict(
                (
                    trigger["ifo"],
                    float(trigger["time"] - ref_end)
                    + offsetvector[trigger["ifo"]]
                    - ref_offset,
                )
                for trigger in triggers
            ),
            template_id=template_id,
            triggers_per_sec=triggers_per_second_per_template,
        )

    def fast_path_cut_from_triggers(self, events, offsetvector):
        """
        Evaluate the ranking statistic's fast-path cut for a
        sequence of single-detector triggers constituting a
        coincident candidate collected with the given offset
        vector.
        """
        return self.fast_path_cut(**self.kwargs_from_triggers(events, offsetvector))

    def ln_lr_from_triggers(self, triggers, offsetvector):
        """
        Evaluate the ranking statistic for a sequence of
        single-detector triggers constituting a coincident
        candidate collected with the given offset vector.
        """
        try:
            return self(**self.kwargs_from_triggers(triggers, offsetvector))
        except (ValueError, AssertionError) as e:
            raise type(e)(
                "%s: event IDs %s, offsets %s"
                % (
                    str(e),
                    ", ".join(
                        sorted(str(trigger["__trigger_id"]) for trigger in triggers)
                    ),
                    str(offsetvector),
                )
            )

    def compute_triggers_per_sec(self, segments):
        # FIXME:  the +/-3600 s window thing is a temporary hack to
        # work around the problem of vetoes creating short segments
        # that have no triggers in them but that can have
        # injections recovered in them.  the +/- 3600 s window is
        # just a guess as to what might be sufficient to work
        # around it.  you might need to make this bigger.

        # FIXME : can we assume kwargs has segments data?
        triggers_per_second_per_template = {}
        for instrument, seg in segments.items():
            triggers_per_second_per_template[instrument] = (
                self.terms["P_of_tref_Dh"].triggerrates[instrument]
                & trigger_rate.ratebinlist(
                    [trigger_rate.ratebin(seg[1] - 3600.0, seg[1] + 3600.0, count=0)]
                )
            ).density / len(self.template_ids)
        return triggers_per_second_per_template

    def candidate_count_model(self, noise_or_signal, rate=1000.0):

        if noise_or_signal == "signal":
            """
            Compute and return a prediction for the total number of
            above-threshold signal candidates expected.  The rate
            parameter sets the nominal signal rate in units of Gpc^-3
            a^-1.
            """
            # FIXME:  this needs to understand a mass distribution
            # model and what part of the mass space this numerator PDF
            # is for
            seg = (self.horizon_history.minkey(), self.horizon_history.maxkey())
            V_times_t = self.horizon_history.functional_integral(
                seg,
                lambda horizons: sorted(horizons.values())[-self.min_instruments]
                ** 3.0,
            )
            # Mpc**3 --> Gpc**3, seconds --> years
            V_times_t *= 1e-9 / (86400.0 * 365.25)
            return V_times_t * rate * len(self.template_ids)

        elif noise_or_signal == "noise":
            """
            Compute and return a prediction for the total number of
            noise candidates expected for each instrument
            combination.
            """
            # assumes the trigger rate is uniformly distributed among
            # the templates and uniform in live time, calculates
            # coincidence rate assuming template exact-match
            # coincidence is required, then multiplies by the template
            # count to get total coincidence rate.
            return dict(
                (instruments, count * len(self.template_ids))
                for instruments, count in self.terms["P_of_tref_Dh"]
                .coinc_rates.marginalized_strict_coinc_counts(
                    self.segmentlists,
                    **dict(
                        (instrument, rate / len(self.template_ids))
                        for instrument, rate in self.terms[
                            "P_of_tref_Dh"
                        ].triggerrates.densities.items()
                    ),
                )
                .items()
            )

        else:
            raise ValueError(
                'Incompatible noise_or_signal=%s, choose "noise" or "signal"'
                % noise_or_signal
            )

    def is_healthy(self, verbose=False):
        # do we believe the PDFs are sufficiently well-defined to
        # compute ln L?  not healthy until at least one instrument
        # in the analysis has produced triggers, and until all that
        # have produced triggers have each produced at least 10
        # million.
        # NOTE:  this will go badly if a detector that has never
        # produced triggers, say because it joins an observing run
        # late, suddenly starts producing triggers between snapshot
        # cycles of an online analysis.  we're assuming, here, that
        # detectors join science runs not at random times, but at
        # scheduled times, say, during maintenance breaks, and that
        # the analysis will not be collecting any candidates for
        # approximately one snapshot interval around the addition
        # of the new detector.
        nonzero_counts = [
            count
            for count in self.terms["P_of_tref_Dh"].triggerrates.counts.values()
            if count
        ]
        health = 0.0 if not nonzero_counts else min(nonzero_counts) / 10000000.0
        with tqdm(
            desc="ranking stat. health",
            total=1.0,
            bar_format="{l_bar}{bar}",
            disable=not verbose,
        ) as pbar:
            pbar.update(health)
        return health >= 1.0

    @classmethod
    def get_xml_root(cls, xml, name=LIGOLW_BASE_NAME):
        """
        Sub-classes can use this in their overrides of the
        .from_xml() method to find the root element of the XML
        serialization.
        """
        name = f"{cls.igwn_ligolw_name_suffix}:{name}"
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

    def __iadd__(self, other):
        if type(other) is not type(self):
            raise TypeError(other)
        super(LnLikelihoodRatio, self).__iadd__(other)
        return self

    def copy(self, frankenstein=False):
        if 1:  # with self.lock:
            new = super(LnLikelihoodRatio, self).copy(frankenstein=frankenstein)
            new.template_ids = new.terms["P_of_Template"].template_ids
            new.instruments = new.terms["P_of_Template"].instruments
            new.min_instruments = new.terms["P_of_Template"].min_instruments
            new.idq_file = new.terms["P_of_Template"].idq_file
            new.counts_by_template_id = new.terms["P_of_Template"].counts_by_template_id
            new.population_model_file = new.terms["P_of_Template"].population_model_file
            new.triggerrates = new.terms["P_of_tref_Dh"].triggerrates
            new.delta_t = new.terms["P_of_tref_Dh"].delta_t
            new.horizon_history = new.terms["P_of_tref_Dh"].horizon_history
            new.horizon_factors = new.terms["P_of_tref_Dh"].horizon_factors
            new.dtdphi_file = new.terms["P_of_dt_dphi"].dtdphi_file
            new.snr_chisq_lnpdf_noise = new.terms[
                "P_of_SNR_chisq"
            ].snr_chisq_lnpdf_noise
            new.snr_chisq_lnpdf_signal = new.terms[
                "P_of_SNR_chisq"
            ].snr_chisq_lnpdf_signal
        return new

    @classmethod
    def from_xml(cls, xml, name=LIGOLW_BASE_NAME):
        """
        In the XML document tree rooted at xml, search for the
        serialized RankingStat object named name, and deserialize
        it.  The return value is a two-element tuple.  The first
        element is the deserialized RankingStat object, the second
        is the process ID recorded when it was written to XML.
        """
        xml = cls.get_xml_root(xml, name)
        self = cls.__new__(cls)
        self = super(LnLikelihoodRatio, self).from_xml(xml, name)
        self.template_ids = self.terms["P_of_Template"].template_ids
        self.instruments = self.terms["P_of_Template"].instruments
        self.min_instruments = self.terms["P_of_Template"].min_instruments
        self.counts_by_template_id = self.terms["P_of_Template"].counts_by_template_id
        self.population_model_file = self.terms["P_of_Template"].population_model_file
        self.dtdphi_file = self.terms["P_of_dt_dphi"].dtdphi_file
        self.delta_t = self.terms["P_of_tref_Dh"].delta_t
        self.snr_chisq_lnpdf_noise = self.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise
        self.snr_chisq_lnpdf_signal = self.terms[
            "P_of_SNR_chisq"
        ].snr_chisq_lnpdf_signal
        self.triggerrates = self.terms["P_of_tref_Dh"].triggerrates
        self.horizon_history = self.terms["P_of_tref_Dh"].horizon_history
        self.horizon_factors = self.terms["P_of_tref_Dh"].horizon_factors
        self.idq_file = self.terms["P_of_Template"].idq_file
        # self.zerolag = LnLRDensity.from_xml(xml, "zerolag")
        return self

    def to_xml(self, name=LIGOLW_BASE_NAME):
        """
        Serialize this RankingStat object to an XML fragment and
        return the root element of the resulting XML tree.
        """
        # Use the class's own name suffix, not the instance's
        xml = ligolw.LIGO_LW(
            {"Name": f"{LnLikelihoodRatio.igwn_ligolw_name_suffix}:{name}"}
        )
        xml.appendChild(super().to_xml(name=name))
        return xml

    @classmethod
    def from_gstlal(cls, rankingstat_gstlal):
        """
        Convert rankingstat's class format from gstlal to greg
        """
        self = cls.__new__(cls)
        self = super(LnLikelihoodRatio, self).from_gstlal(rankingstat_gstlal)
        self.template_ids = self.terms["P_of_Template"].template_ids
        self.instruments = self.terms["P_of_Template"].instruments
        self.min_instruments = self.terms["P_of_Template"].min_instruments
        self.idq_file = self.terms["P_of_Template"].idq_file
        self.population_model_file = self.terms["P_of_Template"].population_model_file
        self.triggerrates = self.terms["P_of_tref_Dh"].triggerrates
        self.delta_t = self.terms["P_of_tref_Dh"].delta_t
        self.horizon_history = self.terms["P_of_tref_Dh"].horizon_history
        self.horizon_factors = self.terms["P_of_tref_Dh"].horizon_factors
        self.dtdphi_file = self.terms["P_of_dt_dphi"].dtdphi_file
        self.snr_chisq_lnpdf_noise = self.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise
        self.snr_chisq_lnpdf_signal = self.terms[
            "P_of_SNR_chisq"
        ].snr_chisq_lnpdf_signal
        # self.zerolag = LnLRDensity.from_xml(xml, "zerolag")
        return self

    @classmethod
    def load(cls, url, gstlal=False, verbose=False):
        """
        Wrapper to "do the right thing" and load a single class from a file on disk
        """
        if gstlal:
            from gstlal import far

            xmldoc = ligolw_utils.load_url(
                url,
                verbose=verbose,
                contenthandler=far.RankingStat.LIGOLWContentHandler,
            )
            rankingstat_gstlal = far.RankingStat.from_xml(
                xmldoc, "gstlal_inspiral_likelihood"
            )
            return cls.from_gstlal(rankingstat_gstlal)
        else:
            xmldoc = ligolw_utils.load_url(
                url, verbose=verbose, contenthandler=cls.LIGOLWContentHandler
            )
            out = cls.from_xml(xmldoc, LIGOLW_BASE_NAME)
            xmldoc.unlink()
            return out

    def save(self, url, process_name=None, process_params=None, verbose=False):
        xml = self.to_xml()
        if process_name is not None and process_params is not None:
            # register_to_xmldoc requires a Document, not a LIGO_LW element
            xmldoc = ligolw.Document()
            xmldoc.appendChild(xml)
            process = ligolw_process.register_to_xmldoc(
                xmldoc, process_name, process_params
            )
            process.set_end_time_now()
            ligolw_utils.write_url(xmldoc, url, verbose=verbose)
            xmldoc.unlink()
        else:
            ligolw_utils.write_url(xml, url, verbose=verbose)
            xml.unlink()

    def save_fileobj(self, fileobj, process_name=None, process_params=None):
        xml = self.to_xml()
        if process_name is not None and process_params is not None:
            # register_to_xmldoc requires a Document, not a LIGO_LW element
            xmldoc = ligolw.Document()
            xmldoc.appendChild(xml)
            process = ligolw_process.register_to_xmldoc(
                xmldoc, process_name, process_params
            )
            process.set_end_time_now()
            ligolw_utils.write_fileobj(xmldoc, fileobj)
            xmldoc.unlink()
        else:
            ligolw_utils.write_fileobj(xml, fileobj)
            xml.unlink()

    @classmethod
    def fake(cls, instruments):
        from strike.stats import horizonhistory, trigger_rate

        template_ids_fake = numpy.arange(100)
        template_ids_fake.flags.writeable = False
        instruments_fake = frozenset(tuple(instruments))
        horizon_factors_fake = {
            instrument: {int(template_id): 1 for template_id in template_ids_fake}
            for instrument in instruments_fake
        }
        dtdphi_file = (
            data.get_data_root_path().as_posix() + "/" + "inspiral_dtdphi_pdf.h5"
        )
        delta_t_fake = 0.005

        segments_fake = (100000000, 100001000)
        triggers_per_sec = {"H1": 300, "L1": 300, "V1": 300}
        horizon_distances_fake = {"H1": 110, "L1": 140, "V1": 40}
        triggerrates_fake = trigger_rate.triggerrates()
        horizon_history_fake = horizonhistory.HorizonHistories()
        for instrument in instruments_fake:
            triggerrates_fake[instrument] = trigger_rate.ratebinlist(
                trigger_rate.ratebin(
                    (float(start), float(stop)),
                    count=int((stop - start) * triggers_per_sec[instrument]),
                )
                for (start, stop) in [segments_fake]
            )
            horizon_history_fake[instrument] = horizonhistory.NearestLeafTree(
                [
                    (gpstime, horizon_distances_fake[instrument])
                    for gpstime in range(segments_fake[0], segments_fake[1])
                ]
            )

        fake = cls(
            template_ids=template_ids_fake,
            instruments=instruments_fake,
            min_instruments=1,
            dtdphi_file=dtdphi_file,
            delta_t=delta_t_fake,
            triggerrates=triggerrates_fake,
            horizon_history=horizon_history_fake,
            horizon_factors=horizon_factors_fake,
        )

        def load_population_model_fake(*args, **kwargs):
            class population_model_fake(object):
                def lnP_template_signal(*args, **kwargs):
                    return 0

            fake.terms["P_of_Template"].population_model = population_model_fake

        fake.terms["P_of_Template"].load_population_model = load_population_model_fake

        def add_old_signal_model(*arg, **kwargs):
            # normalize to 10 *mi*llion signals.  this count makes the
            # density estimation code choose a suitable kernel size
            for chi_type in ("chi", "combochi"):
                for instrument in fake.instruments:
                    inspiral_extrinsics.NumeratorSNRCHIPDF.add_signal_model(
                        fake.snr_chisq_lnpdf_signal[f"{instrument}_snr_{chi_type}"],
                        1e12,
                        prefactors_range=(0.001, 0.30),
                        df=100,
                        inv_snr_pow=4,
                        snr_slice=slice(
                            fake.terms["P_of_SNR_chisq"].snr_min,
                            fake.terms["P_of_SNR_chisq"].snr_max,
                        ),
                        chi2_slice=slice(
                            fake.terms["P_of_SNR_chisq"].chi2_over_snr2_min,
                            fake.terms["P_of_SNR_chisq"].chi2_over_snr2_max,
                        ),
                    )
                    fake.snr_chisq_lnpdf_signal[
                        f"{instrument}_snr_{chi_type}"
                    ].normalize()

        fake.terms["P_of_SNR_chisq"].train_signal = add_old_signal_model
        return fake
