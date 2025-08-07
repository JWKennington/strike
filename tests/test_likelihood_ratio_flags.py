"""
Test module for likelihood_ratio.py flags: noise_prior_is_added and is_finished.

This module tests the behavior of these important state flags in the
P_of_Template and P_of_SNR_chisq_given_dt_dphi_tref_Template classes.

The tests verify:
1. P_of_Template.is_finished flag:
   - Initial state is False
   - Set to True by finish()
   - Prevents calling finish() twice
   - Prevents train_noise() after finish()
   - Prevents __iadd__() after finish()
   - Correct computation of lnP_template_noise

2. P_of_SNR_chisq_given_dt_dphi_tref_Template flags:
   - noise_prior_is_added initial state is False
   - Set to True by add_snr_chisq_noise_prior()
   - add_snr_chisq_noise_prior() is idempotent
   - is_finished initial state is False
   - Set to True by finish()
   - Prevents calling finish() twice
   - Prevents to_xml() after finish()
"""

import pytest
import numpy as np
import math
import pathlib

from strike.stats.likelihood_ratio import (
    P_of_Template,
    P_of_SNR_chisq_given_dt_dphi_tref_Template,
)

PATH_TEST_DATA = pathlib.Path(__file__).parent / "data"


class MockEvent:
    """Mock event class for testing"""

    def __init__(self, template_id, snr=10.0):
        self.template_id = template_id
        self.snr = snr


class MockPopulationModel:
    """Mock population model for testing"""

    def __init__(self):
        pass


class TestPOfTemplateFlags:
    """Test is_finished flag in P_of_Template class"""

    def setup_method(self):
        """Setup test data"""
        # NOTE : these template ids are taken from
        # data/H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5.
        template_ids = np.array([1331316, 2446695, 86096])
        self.default_kwargs = dict(
            template_ids=template_ids,
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
            idq_file="fake_idq.h5",
            counts_by_template_id={template_id: 1 for template_id in template_ids},
        )

        self.mock_trigger = dict(
            template_id=1331316,
            snrs={"H1": 10.0, "L1": 12.0},
        )

    def test_is_finished_initial_state(self):
        """Test that is_finished is False initially"""
        p_template = P_of_Template(**self.default_kwargs)
        assert p_template.is_finished is False

    def test_finish_sets_is_finished(self):
        """Test that finish() sets is_finished to True"""
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )

        assert p_template.is_finished is False
        p_template.finish()
        assert p_template.is_finished is True

    def test_finish_twice_raises_error(self):
        """Test that calling finish() twice raises NotImplementedError"""
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )

        p_template.finish()
        with pytest.raises(NotImplementedError, match="finishing an already finished"):
            p_template.finish()

    def test_train_noise_after_finish_raises_error(self):
        """Test that train_noise() after finish() raises NotImplementedError"""
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )

        p_template.finish()

        events = [MockEvent(1), MockEvent(2)]
        with pytest.raises(NotImplementedError, match="adding samples to a .finish"):
            p_template.train_noise(events)

    def test_iadd_after_finish_raises_error(self):
        """Test that __iadd__ after finish() raises NotImplementedError"""
        p_template1 = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )

        p_template1.finish()

        p_template2 = P_of_Template(**self.default_kwargs)

        with pytest.raises(NotImplementedError, match="adding up .finish"):
            p_template1 += p_template2

    def test_lnP_template_noise_computed_correctly(self):
        """Test that lnP_template_noise is computed correctly after finish()"""
        kwargs = self.default_kwargs.copy()
        counts = {
            template_id: i * 10
            for i, template_id in enumerate(
                self.default_kwargs["template_ids"], start=1
            )
        }
        kwargs["counts_by_template_id"] = counts
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **kwargs,
        )

        p_template.finish()

        # Check that lnP_template_noise is computed correctly
        # Each count is incremented by 1, then normalized
        total = sum(c + 1 for c in counts.values())  # 10 + 20 + 30 = 60
        expected = {
            template_id: math.log((count + 1) / total)
            for template_id, count in counts.items()
        }

        for tid, expected_lnp in expected.items():
            assert abs(p_template.lnP_template_noise[tid] - expected_lnp) < 1e-10


class TestPOfSNRChisqGivenDtDphiTrefTemplateFlags:
    """Test noise_prior_is_added flag in
    P_of_SNR_chisq_given_dt_dphi_tref_Template class"""

    def setup_method(self):
        """Setup test data"""
        self.instruments = frozenset(["H1", "L1"])
        self.template_ids = np.array([1, 2, 3, 4, 5])

    def test_noise_prior_is_added_initial_state(self):
        """Test that noise_prior_is_added is False initially"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )
        assert p_snr_chisq.noise_prior_is_added is False

    def test_add_noise_prior_sets_flag(self):
        """Test that add_snr_chisq_noise_prior() sets noise_prior_is_added to True"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )

        # Initialize the noise PDFs with the default binning
        for chi_type in ["chi", "combochi"]:
            for instrument in self.instruments:
                key = f"{instrument}_snr_{chi_type}"
                p_snr_chisq.snr_chisq_lnpdf_noise[key] = (
                    p_snr_chisq.snr_chisq_lnpdf_noise[key]
                )

        assert p_snr_chisq.noise_prior_is_added is False
        p_snr_chisq.add_snr_chisq_noise_prior(number_of_events=1000)
        assert p_snr_chisq.noise_prior_is_added is True

    def test_add_noise_prior_idempotent(self):
        """Test that add_snr_chisq_noise_prior() is idempotent when called
        multiple times"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )

        # Add noise prior once
        p_snr_chisq.add_snr_chisq_noise_prior(number_of_events=1000)

        # Get array values after first call
        first_call_arrays = {}
        for chi_type in ["chi", "combochi"]:
            for instrument in self.instruments:
                key = f"{instrument}_snr_{chi_type}"
                first_call_arrays[key] = p_snr_chisq.snr_chisq_lnpdf_noise[
                    key
                ].array.copy()

        # Call again - should return early
        p_snr_chisq.add_snr_chisq_noise_prior(number_of_events=1000)

        # Arrays should be unchanged
        for chi_type in ["chi", "combochi"]:
            for instrument in self.instruments:
                key = f"{instrument}_snr_{chi_type}"
                np.testing.assert_array_equal(
                    first_call_arrays[key], p_snr_chisq.snr_chisq_lnpdf_noise[key].array
                )

    def test_is_finished_initial_state(self):
        """Test that is_finished is False initially"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )
        assert p_snr_chisq.is_finished is False

    def test_finish_sets_is_finished(self):
        """Test that finish() sets is_finished to True"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )

        # Add some dummy data to avoid division by zero in finish()
        for chi_type in ["chi", "combochi"]:
            for instrument in self.instruments:
                noise_key = f"{instrument}_snr_{chi_type}"
                signal_key = f"{instrument}_snr_{chi_type}"
                p_snr_chisq.snr_chisq_lnpdf_noise[noise_key].array[0, 0] = 1.0
                p_snr_chisq.snr_chisq_lnpdf_signal[signal_key].array[0, 0] = 1.0

        assert p_snr_chisq.is_finished is False
        p_snr_chisq.finish()
        assert p_snr_chisq.is_finished is True

    def test_finish_twice_raises_error(self):
        """Test that calling finish() twice raises NotImplementedError"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )

        # Add some dummy data
        for chi_type in ["chi", "combochi"]:
            for instrument in self.instruments:
                key = f"{instrument}_snr_{chi_type}"
                p_snr_chisq.snr_chisq_lnpdf_noise[key].array[0, 0] = 1.0
                p_snr_chisq.snr_chisq_lnpdf_signal[key].array[0, 0] = 1.0

        p_snr_chisq.finish()

        # Calling finish() again should raise error
        with pytest.raises(NotImplementedError, match="forbidden"):
            p_snr_chisq.finish()

    def test_to_xml_after_finish_raises_error(self):
        """Test that to_xml() after finish() raises NotImplementedError"""
        p_snr_chisq = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            instruments=self.instruments, template_ids=self.template_ids
        )

        # Add some dummy data
        for chi_type in ["chi", "combochi"]:
            for instrument in self.instruments:
                key = f"{instrument}_snr_{chi_type}"
                p_snr_chisq.snr_chisq_lnpdf_noise[key].array[0, 0] = 1.0
                p_snr_chisq.snr_chisq_lnpdf_signal[key].array[0, 0] = 1.0

        p_snr_chisq.finish()

        # to_xml() should raise error after finish
        with pytest.raises(NotImplementedError, match="forbidden"):
            p_snr_chisq.to_xml()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
