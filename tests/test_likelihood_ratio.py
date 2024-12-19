"""Unit tests for likelihood ratio module
"""

from strike.stats.likelihood_ratio import LnLikelihoodRatio


class TestLikelihoodRatio:
    """Test group"""

    def test_likelihood_ratio_fake(self):
        """Test the likelihood ratio function"""
        instruments = ["H1", "L1", "V1"]
        rs_fake = LnLikelihoodRatio.fake(instruments=instruments)
        assert isinstance(rs_fake, LnLikelihoodRatio)
        assert list(sorted(rs_fake.snr_chisq_lnpdf_signal.keys())) == [
            "H1_snr_chi",
            "H1_snr_combochi",
            "L1_snr_chi",
            "L1_snr_combochi",
            "V1_snr_chi",
            "V1_snr_combochi",
        ]

    def test_train_signal_fake(self):
        """Test the train signal function"""
        instruments = ["H1", "L1", "V1"]
        rs_fake = LnLikelihoodRatio.fake(instruments=instruments)
        rs_fake.train_signal({})
        assert isinstance(rs_fake, LnLikelihoodRatio)
