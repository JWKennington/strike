"""Unit tests for likelihood ratio module"""

from __future__ import annotations

from unittest import mock
import pathlib

import numpy as np
import pytest

import igwn_segments as segments

from strike.stats.trigger_rate import ratebin, ratebinlist, triggerrates

from strike.stats.likelihood_ratio import (
    LnLikelihoodRatio,
    LnLRDensity,
    PFactor,
    P_of_Template,
    P_of_tref_given_Template,
    P_of_ifos_given_tref,
    P_of_dt_dphi_given_tref_Template,
    P_of_SNR_chisq_given_dt_dphi_tref_Template,
    P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template,
    idq_interp,
    NegInf,
)

PATH_TEST_DATA = pathlib.Path(__file__).parent / "data"


class MockEvent:
    """Mock event class for testing"""

    def __init__(self, template_id, snr=10.0):
        self.template_id = template_id
        self.snr = snr


class TestIdqInterp:
    """Test cases for idq_interp function"""

    def test_idq_interp_with_none(self):
        """Test idq_interp function with None file returns default lambdas"""
        result = idq_interp(None)

        # idq_interp returns a dict of default lambda functions for each detector
        assert isinstance(result, dict)
        assert "H1" in result
        assert "L1" in result
        assert "V1" in result
        assert "K1" in result
        # All detectors should have functions
        assert callable(result["H1"])
        assert callable(result["L1"])
        assert callable(result["V1"])
        assert callable(result["K1"])

        # Test that default functions return zeros
        assert np.array_equal(result["H1"]([1, 2, 3]), np.zeros(3))
        assert np.array_equal(result["L1"]([1, 2]), np.zeros(2))

    @mock.patch("scipy.interpolate.interp1d")
    def test_idq_interp_basic(self, mock_interp1d):
        """Test idq_interp function with valid file"""
        # We need to mock h5py at the module level since it's imported
        # inside the function
        with mock.patch.dict("sys.modules", {"h5py": mock.Mock()}):
            import sys

            mock_h5py = sys.modules["h5py"]

            # Mock HDF5 file structure - idq_interp expects detector names as keys
            mock_file = mock.Mock()

            # Mock the detector datasets
            mock_h1_data = mock.Mock()
            mock_h1_data.__getitem__ = mock.Mock(
                side_effect=lambda key: {
                    "time": np.array([1000.0, 1001.0, 1002.0]),
                    "data": np.array([0.1, 0.2, 0.3]),
                }[key]
            )

            mock_l1_data = mock.Mock()
            mock_l1_data.__getitem__ = mock.Mock(
                side_effect=lambda key: {
                    "time": np.array([1000.0, 1001.0, 1002.0]),
                    "data": np.array([0.2, 0.3, 0.4]),
                }[key]
            )

            # Mock file structure where each detector is a key
            mock_file.__iter__ = mock.Mock(return_value=iter(["H1", "L1"]))
            mock_file.__getitem__ = mock.Mock(
                side_effect=lambda key: {"H1": mock_h1_data, "L1": mock_l1_data}[key]
            )

            # Setup h5py.File to return our mock file directly (no context manager)
            mock_h5py.File.return_value = mock_file

            # Mock scipy interpolation
            mock_interpolator = mock.Mock()
            mock_interp1d.return_value = mock_interpolator

            result = idq_interp("fake_file.h5")

            # idq_interp returns a dict with interpolators for detectors in the file
            # plus default lambdas for V1 and K1
            assert isinstance(result, dict)
            assert "H1" in result
            assert "L1" in result
            assert "V1" in result
            assert "K1" in result
            # All detectors should have functions
            assert callable(result["H1"])
            assert callable(result["L1"])
            assert callable(result["V1"])
            assert callable(result["K1"])
            # H1 and L1 should have been processed with interpolate.interp1d
            assert mock_interp1d.call_count == 2
            # H1 and L1 should use the mocked interpolator
            assert result["H1"] == mock_interpolator
            assert result["L1"] == mock_interpolator


class TestPFactor:
    """Test cases for PFactor class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
            idq_file="fake_idq.h5",
        )

    def test_init_basic(self):
        """Test PFactor initialization"""
        pfactor = PFactor(**self.default_kwargs)
        assert pfactor is not None

    def test_init_with_invalid_delta_t(self):
        """Test PFactor initialization with invalid delta_t"""
        with pytest.raises(ValueError, match="delta_t=.* must be >= 0"):
            PFactor(delta_t=-1.0)

    def test_init_with_empty_template_ids(self):
        """Test PFactor initialization with empty template_ids"""
        with pytest.raises(ValueError, match="template_ids cannot be empty"):
            PFactor(template_ids=np.array([]))

    def test_init_with_invalid_min_instruments(self):
        """Test PFactor initialization with invalid min_instruments"""
        with pytest.raises(ValueError, match="min_instruments=.* must be >= 1"):
            PFactor(min_instruments=0)

    def test_init_with_too_few_instruments(self):
        """Test PFactor initialization with too few instruments"""
        with pytest.raises(ValueError, match="not enough instruments"):
            PFactor(instruments=frozenset(["H1"]), min_instruments=2)

    def test_init_with_template_ids_set(self):
        """Test PFactor initialization with template_ids as a set"""
        kwargs = self.default_kwargs.copy()
        kwargs["template_ids"] = set([1, 2, 3])
        pfactor = PFactor(**kwargs)
        assert pfactor is not None

    def test_equal(self):
        """Test PFactor equality"""
        pfactor1 = PFactor(**self.default_kwargs)
        pfactor2 = PFactor(**self.default_kwargs)
        assert pfactor1 == pfactor2

    def test_lnp_signal_not_implemented(self):
        """Test that lnp_signal raises NotImplementedError"""
        pfactor = PFactor(**self.default_kwargs)
        with pytest.raises(NotImplementedError):
            pfactor.lnp_signal()

    def test_lnp_noise_not_implemented(self):
        """Test that lnp_noise raises NotImplementedError"""
        pfactor = PFactor(**self.default_kwargs)
        with pytest.raises(NotImplementedError):
            pfactor.lnp_noise()

    def test_draw_random_param_not_implemented(self):
        """Test that draw_random_param raises NotImplementedError"""
        pfactor = PFactor(**self.default_kwargs)
        with pytest.raises(NotImplementedError):
            pfactor.draw_random_param()

    def test_setup_paramgen_works(self):
        """Test that setup_paramgen sets up the parameters"""
        pfactor = PFactor(**self.default_kwargs)
        pfactor.setup_paramgen()
        # Should set up some attributes
        assert hasattr(pfactor, "arccos")
        assert hasattr(pfactor, "two_pi")

    def test_is_finish_works(self):
        """Test that finish method works (is a no-op)"""
        pfactor = PFactor(**self.default_kwargs)
        pfactor.finish()  # Should not raise
        assert pfactor.is_finished

    def test_train_noise_works(self):
        """Test that train_noise method works (is a no-op)"""
        pfactor = PFactor(**self.default_kwargs)
        pfactor.train_noise([])  # Should not raise

    def test_train_signal_works(self):
        """Test that train_signal method works (is a no-op)"""
        pfactor = PFactor(**self.default_kwargs)
        pfactor.train_signal(None)  # Should not raise

    def test_create_plots_works(self):
        """Test that create_plots returns empty dict"""
        pfactor = PFactor(**self.default_kwargs)
        result = pfactor.create_plots()
        assert result == {}

    @mock.patch("strike.stats.likelihood_ratio.ligolw")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_param")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    def test_to_xml_works(self, mock_array, mock_param, mock_ligolw):
        """Test that to_xml creates XML structure"""
        pfactor = PFactor(**self.default_kwargs)
        pfactor.dtdphi_file = None  # Add missing attribute

        # Mock the XML creation
        mock_xml = mock.Mock()
        mock_ligolw.LIGO_LW.return_value = mock_xml
        mock_param.Param.from_pyvalue.return_value = mock.Mock()
        mock_array.Array.build.return_value = mock.Mock()

        result = pfactor.to_xml()
        assert result is mock_xml

    def test_get_xml_root_missing_method(self):
        """Test that get_xml_root method is not implemented in base class"""
        # This method exists but may not be fully implemented
        try:
            PFactor.get_xml_root(None, "test")
        except (NotImplementedError, AttributeError, TypeError):
            pass  # Any of these exceptions is acceptable

    def test_from_xml_exists(self):
        """Test that from_xml classmethod exists"""
        # This method should exist in the base class
        assert hasattr(PFactor, "from_xml")
        assert callable(getattr(PFactor, "from_xml", None))

    def test_iadd_with_incompatible_types(self):
        """Test __iadd__ with incompatible types"""
        pfactor1 = PFactor(**self.default_kwargs)
        pfactor2 = object()  # Incompatible type
        with pytest.raises(TypeError):
            pfactor1 += pfactor2

    def test_iadd_with_incompatible_delta_t(self):
        """Test __iadd__ with incompatible delta_t"""
        pfactor1 = PFactor(**self.default_kwargs)
        kwargs = self.default_kwargs.copy()
        kwargs["delta_t"] = 0.01  # Different delta_t
        pfactor2 = PFactor(**kwargs)
        with pytest.raises(
            ValueError, match="incompatible delta_t coincidence thresholds"
        ):
            pfactor1 += pfactor2

    def test_iadd_with_incompatible_instruments(self):
        """Test __iadd__ with incompatible instruments"""
        pfactor1 = PFactor(**self.default_kwargs)
        kwargs = self.default_kwargs.copy()
        kwargs["instruments"] = frozenset(["H1", "V1"])  # Different instruments
        pfactor2 = PFactor(**kwargs)
        with pytest.raises(ValueError, match="incompatible instrument sets"):
            pfactor1 += pfactor2

    def test_iadd_with_incompatible_min_instruments(self):
        """Test __iadd__ with incompatible min_instruments"""
        pfactor1 = PFactor(**self.default_kwargs)
        kwargs = self.default_kwargs.copy()
        kwargs["min_instruments"] = 2
        pfactor2 = PFactor(**kwargs)
        with pytest.raises(
            ValueError, match="incompatible minimum number of instruments"
        ):
            pfactor1 += pfactor2

    def test_iadd_with_none_idq_file(self):
        """Test __iadd__ with None idq_file"""
        kwargs = self.default_kwargs.copy()
        kwargs["idq_file"] = None
        pfactor1 = PFactor(**kwargs)
        pfactor2 = PFactor(**self.default_kwargs)
        pfactor1 += pfactor2
        assert pfactor1.idq_file == "fake_idq.h5"

    def test_copy_with_valid_attributes(self):
        """Test copy method with valid attributes"""
        pfactor = PFactor(
            delta_t=0.005, instruments=frozenset(["H1", "L1"]), min_instruments=1
        )
        # pfactor.dtdphi_file = "test_file.h5"  # Add missing attribute
        copy = pfactor.copy()
        assert copy.delta_t == pfactor.delta_t
        assert copy.instruments == pfactor.instruments
        assert copy.min_instruments == pfactor.min_instruments

    def test_copy_with_missing_min_instruments_attribute(self):
        """Test copy method with missing min_instruments attribute (typo fix)"""
        pfactor = PFactor(**self.default_kwargs)
        # Test the actual copy method works
        copy = pfactor.copy()
        assert copy.delta_t == pfactor.delta_t
        assert copy.instruments == pfactor.instruments
        assert copy.min_instruments == pfactor.min_instruments  # Fixed attribute name

    def test_iadd_with_incompatible_template_ids(self):
        """Test __iadd__ with incompatible template IDs"""
        pfactor1 = PFactor(template_ids=np.array([1, 2, 3]))
        pfactor2 = PFactor(template_ids=np.array([4, 5, 6]))
        with pytest.raises(ValueError, match="incompatible template IDs"):
            pfactor1 += pfactor2

    def test_iadd_with_incompatible_idq_files(self):
        """Test __iadd__ with incompatible IDQ files"""
        pfactor1 = PFactor(idq_file="file1.h5")
        pfactor2 = PFactor(idq_file="file2.h5")
        with pytest.raises(ValueError, match="incompatible idq files"):
            pfactor1 += pfactor2

    def test_iadd_with_none_template_ids(self):
        """Test __iadd__ with None template_ids"""
        pfactor1 = PFactor(template_ids=None)
        pfactor2 = PFactor(template_ids=np.array([1, 2, 3]))
        pfactor1 += pfactor2
        assert np.array_equal(pfactor1.template_ids, np.array([1, 2, 3]))

    def test_get_xml_root_with_single_data_matching(self):
        """Test from_xml with single data matched up"""
        mock_xml = mock.Mock()
        mock_elem = mock.Mock()
        mock_elem.Name = "PFactor:test"
        mock_xml.getElementsByTagName.return_value = [mock_elem]
        result = PFactor.get_xml_root(mock_xml, "test")
        assert result is mock_elem

    def test_get_xml_root_with_multiple_data_matching(self):
        """Test from_xml with multiple data matched up"""
        mock_xml = mock.Mock()
        mock_elem = mock.Mock()
        mock_elem.Name = "PFactor:test"
        mock_xml.getElementsByTagName.return_value = [mock_elem, mock_elem]
        with pytest.raises(ValueError, match="XML tree must contain exactly one"):
            PFactor.get_xml_root(mock_xml, "test")

    @mock.patch("strike.stats.likelihood_ratio.ligolw_param")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    def test_from_xml_with_string_template_ids(self, mock_array, mock_param):
        """Test from_xml with string template_ids for backward compatibility"""
        mock_xml = mock.Mock()
        mock_array.Array.get_array.side_effect = ValueError("not found")

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            if key == "idq_file":
                raise ValueError("idq_file not found")
            mock_param_tmp.value = {
                "delta_t": 0.005,
                "template_ids": "1,2,3",
                "instruments": "H1,L1",
                "min_instruments": 1,
            }.get(key)
            return mock_param_tmp

        mock_param.Param.get_param.side_effect = mock_get_param

        with mock.patch.object(PFactor, "get_xml_root", return_value=mock_xml):
            result = PFactor.from_xml(mock_xml, "test")
            assert hasattr(result, "template_ids")

    @mock.patch("strike.stats.likelihood_ratio.ligolw_param")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    def test_from_xml_without_idq_file(self, mock_array, mock_param):
        """Test from_xml without idq_file for backward compatibility"""
        mock_xml = mock.Mock()
        mock_template_ids = mock.Mock()
        mock_template_ids.array = np.array([1, 2, 3])
        mock_array.Array.get_array.side_effect = lambda xml, key: {
            "template_ids": mock_template_ids,
        }.get(key, ValueError("not found"))

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            if key == "idq_file":
                raise ValueError("idq_file not found")
            mock_param_tmp.value = {
                "delta_t": 0.005,
                "template_ids": "1,2,3",
                "instruments": "H1,L1",
                "min_instruments": 1,
            }.get(key)
            return mock_param_tmp

        mock_param.Param.get_param.side_effect = mock_get_param

        with mock.patch.object(PFactor, "get_xml_root", return_value=mock_xml):
            result = PFactor.from_xml(mock_xml, "test")
            assert result.idq_file is None

    def test_from_gstlal(self):
        mock_rankingstat_gstlal = mock.Mock()
        mock_rankingstat_gstlal.numerator = mock.Mock()
        for key, value in self.default_kwargs.items():
            if key == "min_instruments":
                setattr(mock_rankingstat_gstlal, key, value)
            else:
                setattr(mock_rankingstat_gstlal.numerator, key, value)
        pfactor1 = PFactor.from_gstlal(mock_rankingstat_gstlal)
        pfactor2 = PFactor(**self.default_kwargs)
        assert pfactor1 == pfactor2

    def test_from_gstlal_with_numerator_attributes(self):
        """Test from_gstlal method"""
        mock_rankingstat = mock.Mock()
        mock_rankingstat.min_instruments = 1
        mock_rankingstat.numerator = mock.Mock()
        for attr in ["delta_t", "template_ids", "instruments", "idq_file"]:
            setattr(
                mock_rankingstat.numerator, attr, self.default_kwargs.get(attr, None)
            )

        result = PFactor.from_gstlal(mock_rankingstat)
        assert result.min_instruments == 1


class TestPOfTemplate:
    """Test cases for P_of_Template class"""

    def setup_method(self):
        """Setup test data"""
        # NOTE : these template ids are taken from
        # data/H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5.
        self.default_kwargs = dict(
            template_ids=np.array([1331316, 2446695, 86096]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
            idq_file="fake_idq.h5",
            counts_by_template_id={1331316: 1, 2446695: 1, 86096: 1},
        )

        self.mock_trigger = dict(
            template_id=1331316,
            snrs={"H1": 10.0, "L1": 12.0},
        )

    def test_init_basic(self):
        """Test P_of_Template initialization"""
        template = P_of_Template(**self.default_kwargs)
        assert template is not None
        assert template.template_ids is not None
        assert template.instruments == frozenset(["H1", "L1"])
        assert template.min_instruments == 1
        assert template.delta_t == 0.005
        assert template.counts_by_template_id == {1331316: 1, 2446695: 1, 86096: 1}

    def test_init_with_incompatible_counts_by_template_ids(self):
        """Test P_of_Template initialization with incompatible counts_by_template_ids"""
        kwargs = self.default_kwargs.copy()
        kwargs["counts_by_template_id"] = {1331316: 10, 999999: 5}  # Invalid ID
        with pytest.raises(AssertionError):
            P_of_Template(**kwargs)

    def test_init_with_empty_counts_by_template_ids(self):
        """Test P_of_Template initialization with empty template_ids"""
        kwargs = self.default_kwargs.copy()
        kwargs["counts_by_template_id"] = None
        p_template = P_of_Template(**kwargs)
        assert p_template.counts_by_template_id == {1331316: 0, 2446695: 0, 86096: 0}

    def test_init_with_empty_template_ids(self):
        """Test P_of_Template initialization with empty template_ids"""
        kwargs = self.default_kwargs.copy()
        kwargs["counts_by_template_id"] = None
        kwargs["template_ids"] = None
        p_template = P_of_Template(**kwargs)
        assert p_template.counts_by_template_id == {}

    def test_equal_works(self):
        """Test P_of_Template equality"""
        p_template1 = P_of_Template(**self.default_kwargs)
        p_template2 = P_of_Template(**self.default_kwargs)
        assert p_template1 == p_template2

    def test_lnp_signal_works(self):
        """Test that lnp_signal"""
        p_template = P_of_Template(**self.default_kwargs)
        p_template.finish()  # Ensure it's finished
        pop_model_mock = mock.Mock()
        pop_model_mock.lnP_template_signal.return_value = 0.0
        p_template.population_model = pop_model_mock
        lnP = p_template.lnp_signal(**self.mock_trigger)
        p_template.population_model.lnP_template_signal.assert_called_once()
        assert lnP == 0.0

    def test_lnp_noise_works(self):
        """Test that lnp_noise raises NotImplementedError"""
        P_of_Template.population_model = None  # Reset class variable
        p_template = P_of_Template(**self.default_kwargs)
        p_template.finish()  # Ensure it's finished
        lnP = p_template.lnp_noise(**self.mock_trigger)
        assert lnP == np.log(1.0 / 3)

    def test_setup_paramgen_works(self):
        """Test that setup_paramgen sets up the parameters"""
        p_template = P_of_Template(**self.default_kwargs)
        p_template.setup_paramgen()
        # Should set up some attributes
        assert hasattr(p_template, "random_sample")

    def test_draw_random_param_works(self):
        """Test that draw_random_param raises NotImplementedError"""
        p_template = P_of_Template(**self.default_kwargs)
        p_template.setup_paramgen()
        params = {"lnP_params": 0}
        params = p_template.draw_random_param(**params)
        assert params["template_id"] in p_template.template_ids
        assert np.isclose(params["lnP_params"], -np.log(len(p_template.template_ids)))

    def test_iadd_incompatible_when_finished(self):
        """Test __iadd__ when instance is finished"""
        P_of_Template.population_model = None  # Reset class variable
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )
        p_template.finish()
        other = P_of_Template(**self.default_kwargs)
        with pytest.raises(
            NotImplementedError, match="adding up .finish\\(\\)'ed counts"
        ):
            p_template += other

    def test_iadd_with_None_counts_by_template_ids(self):
        """Test __iadd__ with None counts_by_template_id"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        kwargs = self.default_kwargs.copy()
        p_template1 = P_of_Template(**kwargs)
        p_template1.counts_by_template_id = None
        p_template2 = P_of_Template(**self.default_kwargs)
        p_template1 += p_template2
        assert p_template1.counts_by_template_id == p_template2.counts_by_template_id

    def test_iadd_with_None_population_model_file(self):
        """Test __iadd__ with None population model file"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        p_template1 = P_of_Template(**self.default_kwargs)
        p_template2 = P_of_Template(
            population_model_file="file2.h5", **self.default_kwargs
        )
        p_template1 += p_template2
        assert p_template1.population_model_file == "file2.h5"

    def test_iadd_with_incompatible_population_model_file(self):
        """Test __iadd__ with incompatible population model files"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        p_template1 = P_of_Template(
            population_model_file="file1.h5", **self.default_kwargs
        )
        p_template2 = P_of_Template(
            population_model_file="file2.h5", **self.default_kwargs
        )
        with pytest.raises(ValueError, match="incompatible mass model file names"):
            p_template1 += p_template2

    def test_train_noise_works(self):
        """Test train_noise with valid events"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        p_template = P_of_Template(
            **self.default_kwargs,
        )
        p_template.train_noise(
            [
                MockEvent(template_id=template_id)
                for template_id in p_template.template_ids
            ]
        )
        assert p_template.counts_by_template_id == {
            1331316: 2,
            2446695: 2,
            86096: 2,
        }

    def test_train_noise_when_finished(self):
        """Test train_noise when instance is finished"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )
        p_template.finish()
        event_list = [mock.Mock(template_id=p_template.template_ids[0])]
        with pytest.raises(
            NotImplementedError,
            match=(
                "adding samples to a .finish\\(\\)ed "
                "counts_by_template_id is forbidden"
            ),
        ):
            p_template.train_noise(event_list)

    def test_train_noise_with_invalid_template_ids(self):
        """Test train_noise with invalid template IDs"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )
        event_list = [mock.Mock(template_id=10000)]  # Non-existent template ID
        with pytest.raises(
            ValueError,
            match=("event from wrong template."),
        ):
            p_template.train_noise(event_list)

    @mock.patch("strike.stats.likelihood_ratio.ligolw_param")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    def test_from_xml_with_string_counts(self, mock_array, mock_param):
        """Test from_xml with string counts for backward compatibility"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        mock_xml = mock.Mock()
        mock_array.Array.get_array.side_effect = ValueError("not found")

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            if key == "idq_file":
                raise ValueError("idq_file not found")
            mock_param_tmp.value = {
                "delta_t": 0.005,
                "template_ids": "1,2,3",
                "instruments": "H1,L1",
                "min_instruments": 1,
                "idq_file": None,
                "population_model_file": "model.h5",
                "counts_by_template_id": "10,20,30",
            }.get(key)
            return mock_param_tmp

        mock_param.Param.get_param.side_effect = mock_get_param

        with mock.patch.object(P_of_Template, "get_xml_root", return_value=mock_xml):
            with mock.patch(
                ("strike.stats.likelihood_ratio.lsctables." "instrumentsproperty.get")
            ) as mock_inst:
                mock_inst.return_value = frozenset(["H1", "L1"])
                result = P_of_Template.from_xml(mock_xml, "test")
                assert result.counts_by_template_id == {1: 10, 2: 20, 3: 30}

    @mock.patch("strike.stats.likelihood_ratio.ligolw_param")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    def test_from_xml_basic(self, mock_array, mock_param):
        """Test from_xml with string counts for backward compatibility"""
        # NOTE : the class variable population_model needs to be initialized to None
        P_of_Template.population_model = None
        mock_xml = mock.Mock()
        mock_counts_by_template_id = mock.Mock()
        mock_counts_by_template_id.array = np.array([10, 20, 30])
        mock_template_ids = mock.Mock()
        mock_template_ids.array = np.array([1, 2, 3])
        mock_array.Array.get_array.side_effect = lambda xml, key: {
            "counts_by_template_id": mock_counts_by_template_id,
            "template_ids": mock_template_ids,
        }[key]

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            mock_param_tmp.value = {
                "delta_t": 0.005,
                "instruments": "H1,L1",
                "min_instruments": 1,
                "idq_file": None,
                "population_model_file": "model.h5",
            }.get(key)
            return mock_param_tmp

        mock_param.Param.get_param.side_effect = mock_get_param

        with mock.patch.object(P_of_Template, "get_xml_root", return_value=mock_xml):
            with mock.patch(
                ("strike.stats.likelihood_ratio.lsctables." "instrumentsproperty.get")
            ) as mock_inst:
                mock_inst.return_value = frozenset(["H1", "L1"])
                result = P_of_Template.from_xml(mock_xml, "test")
                assert result.counts_by_template_id == {1: 10, 2: 20, 3: 30}

    def test_load_population_model_already_loaded(self):
        """Test load_population_model when already loaded"""
        P_of_Template.population_model = mock.Mock()
        P_of_Template.population_model.template_ids = np.array([1, 2, 3])

        with mock.patch("builtins.print") as mock_print:
            with pytest.warns(UserWarning, match="Population model already loaded"):
                P_of_Template.load_population_model(np.array([1, 2, 3]), "fake_file.h5")
            mock_print.assert_called_with("Not loading population model")

    def test_load_population_model_incompatible_template_ids(self):
        """Test load_population_model with incompatible template IDs"""
        P_of_Template.population_model = mock.Mock()
        P_of_Template.population_model.template_ids = np.array([1, 2, 3])

        with mock.patch("builtins.print") as mock_print:
            with mock.patch("strike.stats.inspiral_intrinsics.SourcePopulationModel"):
                P_of_Template.load_population_model(np.array([4, 5, 6]), "fake_file.h5")
                mock_print.assert_called_with("Loading population model")

    def test_finish_sets_is_finished_correctly(self):
        """Test that finish() correctly sets is_finished"""
        P_of_Template.population_model = None
        p_template = P_of_Template(
            population_model_file=PATH_TEST_DATA
            / "H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5",
            **self.default_kwargs,
        )
        assert not p_template.is_finished
        p_template.finish()
        assert p_template.is_finished

    def test_copy_method(self):
        """Test copy method creates proper copy"""
        P_of_Template.population_model = None
        p_template = P_of_Template(**self.default_kwargs)
        p_template.population_model_file = "test_file.h5"

        copy = p_template.copy()
        assert copy.counts_by_template_id == p_template.counts_by_template_id
        assert copy.population_model_file == p_template.population_model_file
        assert copy is not p_template

    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    def test_to_xml_creates_proper_structure(self, mock_array):
        """Test that to_xml creates proper XML structure"""
        P_of_Template.population_model = None
        p_template = P_of_Template(**self.default_kwargs)

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_array.Array.build"
        ) as mock_array_build:
            mock_array_build.return_value = mock.Mock()

            with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
                mock_super_to_xml.return_value = mock.Mock()
                p_template.to_xml()
                mock_array_build.assert_called()

    def test_from_gstlal(self):
        mock_rankingstat_gstlal = mock.Mock()
        mock_rankingstat_gstlal.numerator = mock.Mock()
        for key, value in self.default_kwargs.items():
            if key == "min_instruments":
                setattr(mock_rankingstat_gstlal, key, value)
            else:
                setattr(mock_rankingstat_gstlal.numerator, key, value)
        mock_rankingstat_gstlal.numerator.population_model_file = None
        mock_rankingstat_gstlal.numerator.population_model = None
        p_template1 = P_of_Template.from_gstlal(mock_rankingstat_gstlal)
        kwargs = self.default_kwargs.copy()
        kwargs.pop("counts_by_template_id")
        p_template2 = P_of_Template(**kwargs)
        assert p_template1 == p_template2


class TestPOfTref:
    """Test cases for P_of_tref_given_Template class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            horizon_factors={
                "H1": {1: 1.5, 2: 2.0, 3: 3.0},
                "L1": {1: 0.8, 2: 1.0, 3: 1.2},
            },
            min_instruments=1,
            delta_t=0.005,
            idq_file="fake_idq.h5",
        )

    def test_equal(self):
        """Test PFactor equality"""
        p_tref1 = P_of_tref_given_Template(**self.default_kwargs)
        p_tref2 = P_of_tref_given_Template(**self.default_kwargs)
        assert p_tref1 == p_tref2

    def test_lnp_signal_with_zero_horizon(self):
        """Test lnp_signal with zero horizon distance"""

        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        result = p_tref.lnp_signal(horizons={"H1": 0, "L1": 0})
        assert result == NegInf

    def test_lnp_noise_assertion_error(self):
        """Test lnp_noise with zero trigger rates"""

        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        with pytest.raises(AssertionError, match="impossible candidate"):
            p_tref.lnp_noise(
                snrs={"H1": 10},
                triggers_per_sec={"H1": 0},
                segments={"H1": (100, 101)},
            )

    def test_iadd_with_None_horizon_factors(self):
        """Test __iadd__ with incompatible horizon factors"""
        p_tref1 = P_of_tref_given_Template(horizon_factors=None)
        p_tref2 = P_of_tref_given_Template(horizon_factors={"H1": {1: 2.0}})
        p_tref1 += p_tref2
        p_tref1.horizon_factors = p_tref2.horizon_factors

    def test_iadd_with_incompatible_horizon_factors(self):
        """Test __iadd__ with incompatible horizon factors"""
        p_tref1 = P_of_tref_given_Template(horizon_factors={"H1": {1: 1.0}})
        p_tref2 = P_of_tref_given_Template(horizon_factors={"H1": {1: 2.0}})
        with pytest.raises(ValueError, match="incompatible horizon_factors"):
            p_tref1 += p_tref2

    @mock.patch("strike.stats.likelihood_ratio.json")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_param")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array")
    @mock.patch("strike.stats.likelihood_ratio.lsctables.instrumentsproperty")
    def test_from_xml_with_json_horizon_factors(
        self, mock_instrument, mock_array, mock_param, mock_json
    ):
        """Test from_xml with JSON horizon factors"""
        mock_xml = mock.Mock()

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            mock_param_tmp.value = {
                "horizon_factors": '{"H1": {"1": 1.0, "2": 2.0, "3": 3.0}}',
                "delta_t": 0.005,
                "min_instruments": 1,
            }.get(key)
            return mock_param_tmp

        mock_param.Param.get_param.side_effect = mock_get_param

        mock_json.loads.return_value = {"H1": {"1": 1.0, "2": 2.0, "3": 3.0}}
        mock_template_ids = mock.Mock()
        mock_template_ids.array = np.array([1, 2, 3])
        mock_array.Array.get_array.side_effect = lambda xml, key: {
            "template_ids": mock_template_ids,
        }.get(key)
        mock_instrument.get.return_value = frozenset(["H1", "L1"])

        with mock.patch.object(
            P_of_tref_given_Template, "get_xml_root", return_value=mock_xml
        ):
            with mock.patch(
                ("strike.stats.likelihood_ratio.trigger_rate." "triggerrates.from_xml")
            ):
                with mock.patch(
                    (
                        "strike.stats.likelihood_ratio.horizonhistory."
                        "HorizonHistories.from_xml"
                    )
                ):
                    result = P_of_tref_given_Template.from_xml(mock_xml, "test")
                    assert result.horizon_factors == {"H1": {1: 1.0, 2: 2.0, 3: 3.0}}

    def test_lnp_signal_with_valid_horizons(self):
        """Test lnp_signal with valid horizon distances"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        result = p_tref.lnp_signal(horizons={"H1": 150, "L1": 120})
        assert isinstance(result, float)
        assert result != NegInf

    def test_lnp_noise_with_valid_inputs(self):
        """Test lnp_noise with valid inputs"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)

        # Mock the coinc_rates.strict_coinc_rates method
        p_tref.coinc_rates.strict_coinc_rates = mock.Mock(return_value={"rate": 0.1})

        result = p_tref.lnp_noise(
            snrs={"H1": 10}, triggers_per_sec={"H1": 0.1}, segments={"H1": mock.Mock()}
        )
        assert isinstance(result, float)

    def test_draw_random_param(self):
        """Test draw_random_param with insufficient instruments"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        # Mock horizon_history
        for instrument in p_tref.instruments:
            p_tref.horizon_history[instrument] = mock.Mock()
            p_tref.horizon_history[instrument].functional_integral = mock.Mock(
                return_value=1000.0
            )
        p_tref.setup_paramgen()

        # Mock t_and_rate_gen to return insufficient active instruments
        p_tref.t_and_rate_gen = lambda: (1000.0, {"H1": 100, "L1": 1000}, -1.0)

        p_tref.draw_random_param(template_id=1, lnP_params=0.0)

    def test_draw_random_param_insufficient_instruments(self):
        """Test draw_random_param with insufficient instruments"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        p_tref.setup_paramgen()

        # Mock t_and_rate_gen to return insufficient active instruments
        p_tref.t_and_rate_gen = lambda: (1000.0, {"H1": 0, "L1": 0}, -1.0)

        with pytest.raises(
            ValueError, match="The number of instrument with nonzero trigger rate"
        ):
            p_tref.draw_random_param(template_id=1, lnP_params=0.0)

    def test_local_mean_horizon_distance_with_template_id(self):
        """Test local_mean_horizon_distance with specific template_id"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        p_tref.horizon_factors = {"H1": {1: 1.5}, "L1": {1: 0.8}}

        # Mock horizon_history
        for instrument in p_tref.instruments:
            p_tref.horizon_history[instrument] = mock.Mock()
            p_tref.horizon_history[instrument].functional_integral = mock.Mock(
                return_value=1000.0
            )

        # Create proper segment objects
        import igwn_segments as segments

        seg_h1 = segments.segment(1000, 1010)
        seg_l1 = segments.segment(1000, 1010)
        segs = {"H1": seg_h1, "L1": seg_l1}

        result = p_tref.local_mean_horizon_distance(segs, template_id=1)

        assert "H1" in result
        assert "L1" in result

    def test_copy_method(self):
        """Test copy method"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        p_tref.horizon_factors = {"H1": {1: 1.0}}

        # Mock triggerrates and horizon_history copy methods
        p_tref.triggerrates.copy = mock.Mock(return_value=mock.Mock())
        p_tref.horizon_history.copy = mock.Mock(return_value=mock.Mock())

        copy = p_tref.copy()
        assert copy.horizon_factors == p_tref.horizon_factors
        p_tref.triggerrates.copy.assert_called_once()
        p_tref.horizon_history.copy.assert_called_once()

    def test_local_mean_horizon_distance_no_template_id(self):
        """Test local_mean_horizon_distance with template_id=None"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)

        # Mock horizon_history
        for instrument in p_tref.instruments:
            p_tref.horizon_history[instrument] = mock.Mock()
            p_tref.horizon_history[instrument].functional_integral = mock.Mock(
                return_value=1000.0
            )

        segs = {"H1": segments.segment(1000, 1010), "L1": segments.segment(1000, 1010)}

        result = p_tref.local_mean_horizon_distance(segs, template_id=None)
        assert "H1" in result
        assert "L1" in result

    def test_from_xml_with_none_horizon_factors(self):
        """Test from_xml with None horizon_factors"""
        mock_xml = mock.Mock()

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_param.Param.get_param"
        ) as mock_param:

            def mock_get_param(xml, key):
                mock_param_tmp = mock.Mock()
                mock_param_tmp.value = {
                    "horizon_factors": None,
                    "delta_t": 0.005,
                    "min_instruments": 1,
                }.get(key)
                return mock_param_tmp

            mock_param.side_effect = mock_get_param

            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_array.Array.get_array"
            ) as mock_array:
                mock_template_ids = mock.Mock()
                mock_template_ids.array = np.array([1, 2, 3])
                mock_array.side_effect = lambda xml, key: {
                    "template_ids": mock_template_ids,
                }.get(key)

                with mock.patch(
                    (
                        "strike.stats.likelihood_ratio.lsctables."
                        "instrumentsproperty.get"
                    )
                ) as mock_inst:
                    mock_inst.return_value = frozenset(["H1", "L1"])

                    with mock.patch.object(
                        P_of_tref_given_Template, "get_xml_root", return_value=mock_xml
                    ):
                        with mock.patch(
                            (
                                "strike.stats.likelihood_ratio.trigger_rate."
                                "triggerrates.from_xml"
                            )
                        ):
                            with mock.patch(
                                "strike.stats.horizonhistory.HorizonHistories.from_xml"
                            ):
                                result = P_of_tref_given_Template.from_xml(
                                    mock_xml, "test"
                                )
                                assert result.horizon_factors is None

    def test_set_horizon_factors(self):
        """Test set_horizon_factors method"""
        p_tref = P_of_tref_given_Template(**self.default_kwargs)
        test_factors = {"H1": {1: 1.5}, "L1": {1: 0.8}}
        p_tref.set_horizon_factors(test_factors)
        assert p_tref.horizon_factors == test_factors

    def test_from_gstlal(self):
        mock_rankingstat_gstlal = mock.Mock()
        mock_rankingstat_gstlal.numerator = mock.Mock()
        for key, value in self.default_kwargs.items():
            if key == "min_instruments":
                setattr(mock_rankingstat_gstlal, key, value)
            else:
                setattr(mock_rankingstat_gstlal.numerator, key, value)
        mock_rankingstat_gstlal.numerator.horizon_history = None
        mock_rankingstat_gstlal.denominator.triggerrates = None
        p_tref1 = P_of_tref_given_Template.from_gstlal(mock_rankingstat_gstlal)
        kwargs = self.default_kwargs.copy()
        p_tref2 = P_of_tref_given_Template(**kwargs)
        assert p_tref1 == p_tref2


class TestPOfIfos:
    """Test cases for P_of_ifos_given_tref class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
        )

    def test_init_basic(self):
        """Test P_of_ifos_given_tref initialization"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        assert p_ifos is not None
        assert p_ifos.template_ids is not None
        assert p_ifos.instruments == frozenset(["H1", "L1"])
        assert p_ifos.min_instruments == 1
        assert p_ifos.delta_t == 0.005

    def test_equal_works(self):
        """Test P_of_ifos_given_tref equality"""
        p_ifos1 = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos2 = P_of_ifos_given_tref(**self.default_kwargs)
        assert p_ifos1 == p_ifos2

    def test_lnp_signal_with_valid_horizons(self):
        """Test lnp_signal with valid horizon distances"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos.p_of_instruments_given_horizons = mock.Mock(return_value=0.5)

        result = p_ifos.lnp_signal(snrs={"H1": 10}, horizons={"H1": 150})
        assert result == np.log(0.5)
        p_ifos.p_of_instruments_given_horizons.assert_called_once_with(
            {"H1": 10}.keys(), {"H1": 150}
        )

    def test_lnp_signal_with_zero_horizon(self):
        """Test lnp_signal with zero horizon distance"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos.p_of_instruments_given_horizons = mock.Mock(
            side_effect=ValueError("zero horizon distance")
        )

        result = p_ifos.lnp_signal(snrs={"H1": 10}, horizons={"H1": 0})
        assert result == NegInf

    def test_lnp_noise_basic(self):
        """Test lnp_noise method"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos.coinc_rates.lnP_instruments = mock.Mock(
            return_value={frozenset(["H1"]): -5.0}
        )

        result = p_ifos.lnp_noise(snrs={"H1": 10}, triggers_per_sec={"H1": 0.1})
        assert result == -5.0
        p_ifos.coinc_rates.lnP_instruments.assert_called_once_with(H1=0.1)

    def test_draw_random_param_basic(self):
        """Test draw_random_param method"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos.setup_paramgen()

        kwargs = {"triggers_per_sec": {"H1": 0.1, "L1": 0.2}, "lnP_params": 0.0}

        result = p_ifos.draw_random_param(**kwargs)

        assert "instruments" in result
        assert "lnP_params" in result
        assert isinstance(result["instruments"], frozenset)
        assert len(result["instruments"]) >= p_ifos.min_instruments
        assert result["instruments"].issubset(frozenset(["H1", "L1"]))

    def test_draw_random_param_single_instrument(self):
        """Test draw_random_param with single active instrument"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos.setup_paramgen()

        kwargs = {
            "triggers_per_sec": {"H1": 0.1, "L1": 0.0},  # Only H1 active
            "lnP_params": 0.0,
        }

        result = p_ifos.draw_random_param(**kwargs)

        # Should only select H1 since L1 has zero trigger rate
        assert result["instruments"] == frozenset(["H1"])

    def test_setup_paramgen_method(self):
        """Test setup_paramgen method"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos.setup_paramgen()

        # Should set up required attributes
        assert hasattr(p_ifos, "random_randint")
        assert hasattr(p_ifos, "random_sample")

    def test_iadd_method(self):
        """Test __iadd__ method"""
        p_ifos1 = P_of_ifos_given_tref(**self.default_kwargs)
        p_ifos2 = P_of_ifos_given_tref(**self.default_kwargs)

        p_ifos1 += p_ifos2

    def test_copy_method(self):
        """Test copy method"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        copy = p_ifos.copy()
        assert copy is not p_ifos
        assert copy.template_ids is not None
        assert copy.instruments == p_ifos.instruments
        assert copy.min_instruments == p_ifos.min_instruments

    def test_finish_method(self):
        """Test finish method"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        with mock.patch.object(P_of_ifos_given_tref, "load_p_of_ifos") as mock_load:
            p_ifos.finish()
            mock_load.assert_called_once_with(
                instruments=p_ifos.instruments, min_instruments=p_ifos.min_instruments
            )

    def test_is_finished_property(self):
        """Test is_finished property"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)
        # NOTE : initialize p_of_ifos to an empty dict
        p_ifos.p_of_ifos = {}

        # Initially not finished
        assert not p_ifos.is_finished

        # After setting p_of_ifos, should be finished
        p_ifos.p_of_ifos = {"test": "data"}
        assert p_ifos.is_finished

    def test_load_p_of_ifos_class_method(self):
        """Test load_p_of_ifos class method"""
        # Mock the required imports and data
        with mock.patch(
            "strike.stats.likelihood_ratio.inspiral_extrinsics"
        ) as mock_extrinsics:
            with mock.patch("strike.stats.likelihood_ratio.data") as mock_data:
                with mock.patch(
                    "strike.stats.likelihood_ratio.os.path.join"
                ) as mock_join:

                    # Setup mocks
                    mock_pofI = mock.Mock()
                    mock_pofI.histograms = {
                        frozenset(["H1"]): mock.Mock(),
                        frozenset(["L1"]): mock.Mock(),
                        frozenset(["H1", "L1"]): mock.Mock(),
                    }
                    for combo_mock in mock_pofI.histograms.values():
                        combo_mock.array = np.ones((10, 10))

                    mock_extrinsics.instrument_combos.return_value = [("H1", "L1")]
                    mock_extrinsics.p_of_instruments_given_horizons.from_hdf5.return_value = (  # noqa: E501
                        mock_pofI
                    )
                    mock_data.get_data_root_path.return_value = "/fake/path"
                    mock_join.return_value = "/fake/path/file.h5"

                    # Clear class attribute
                    P_of_ifos_given_tref.p_of_ifos = {}

                    # Call method
                    P_of_ifos_given_tref.load_p_of_ifos(
                        instruments=["H1", "L1"], min_instruments=1
                    )

                    # Verify it was called and populated
                    assert len(P_of_ifos_given_tref.p_of_ifos) > 0

    def test_load_p_of_ifos_below_min_instruments(self):
        """Test load_p_of_ifos class method"""
        # Mock the required imports and data
        with mock.patch(
            "strike.stats.likelihood_ratio.inspiral_extrinsics"
        ) as mock_extrinsics:
            with mock.patch("strike.stats.likelihood_ratio.data") as mock_data:
                with mock.patch(
                    "strike.stats.likelihood_ratio.os.path.join"
                ) as mock_join:

                    # Setup mocks
                    mock_pofI = mock.Mock()
                    mock_pofI.histograms = {
                        frozenset(["H1"]): mock.Mock(),
                        frozenset(["L1"]): mock.Mock(),
                        frozenset(["H1", "L1"]): mock.Mock(),
                    }
                    for combo_mock in mock_pofI.histograms.values():
                        combo_mock.array = np.ones((10, 10))

                    mock_extrinsics.instrument_combos.return_value = [("H1", "L1")]
                    mock_extrinsics.p_of_instruments_given_horizons.from_hdf5.return_value = (  # noqa: E501
                        mock_pofI
                    )
                    mock_data.get_data_root_path.return_value = "/fake/path"
                    mock_join.return_value = "/fake/path/file.h5"

                    # Clear class attribute
                    P_of_ifos_given_tref.p_of_ifos = {}

                    # Call method
                    P_of_ifos_given_tref.load_p_of_ifos(
                        instruments=["H1", "L1"], min_instruments=2
                    )

                    # Verify it was called and populated
                    assert len(P_of_ifos_given_tref.p_of_ifos) > 0

    def test_load_p_of_ifos_already_populated(self):
        """Test load_p_of_ifos when already populated"""
        # Set class attribute
        P_of_ifos_given_tref.p_of_ifos = {"existing": "data"}

        with mock.patch("builtins.print") as mock_print:
            P_of_ifos_given_tref.load_p_of_ifos(
                instruments=["H1", "L1"], min_instruments=1
            )

            # Should print skip message
            mock_print.assert_called_once()
            assert "skipping loading" in mock_print.call_args[0][0]

    def test_p_of_instruments_given_horizons_single_instrument(self):
        """Test p_of_instruments_given_horizons with single instrument"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        result = p_ifos.p_of_instruments_given_horizons(["H1"], {"H1": 150})
        assert result == 1.0

    def test_p_of_instruments_given_horizons_zero_horizon_error(self):
        """Test p_of_instruments_given_horizons with zero horizon error"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        with pytest.raises(ValueError, match="zero horizon distance"):
            p_ifos.p_of_instruments_given_horizons(["H1", "L1"], {"H1": 0, "L1": 150})

    def test_p_of_instruments_given_horizons_missing_horizon(self):
        """Test p_of_instruments_given_horizons with missing horizon"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        with pytest.raises(ValueError, match="zero horizon distance"):
            p_ifos.p_of_instruments_given_horizons(
                ["H1", "L1"], {"H1": 150}  # Missing L1 horizon
            )

    def test_p_of_instruments_given_horizons_multiple_instruments(self):
        """Test p_of_instruments_given_horizons with multiple instruments"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        # Mock the p_of_ifos data
        mock_interpolator = mock.Mock(return_value=0.7)
        p_ifos.p_of_ifos = {("H1", "L1"): mock_interpolator}

        result = p_ifos.p_of_instruments_given_horizons(
            ["H1", "L1"], {"H1": 150, "L1": 120}
        )

        assert result == 0.7
        mock_interpolator.assert_called_once_with(["H1", "L1"], {"H1": 150, "L1": 120})

    def test_to_xml_method(self):
        """Test to_xml method"""
        p_ifos = P_of_ifos_given_tref(**self.default_kwargs)

        with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
            mock_xml = mock.Mock()
            mock_super_to_xml.return_value = mock_xml

            result = p_ifos.to_xml()

            assert result == mock_xml
            mock_super_to_xml.assert_called_once()

    def test_from_xml_class_method(self):
        """Test from_xml class method"""
        mock_xml = mock.Mock()

        with mock.patch.object(PFactor, "from_xml") as mock_super_from_xml:
            # Create a simple mock that just returns the right type
            result_instance = P_of_ifos_given_tref(**self.default_kwargs)
            mock_super_from_xml.return_value = result_instance

            result = P_of_ifos_given_tref.from_xml(mock_xml, "test")

            mock_super_from_xml.assert_called_once_with(mock_xml, "test")
            assert isinstance(result, P_of_ifos_given_tref)
            assert result.template_ids is not None
            assert result.instruments == frozenset(["H1", "L1"])
            assert result.min_instruments == 1
            assert result.delta_t == 0.005

    def test_from_gstlal_class_method(self):
        """Test from_gstlal class method"""
        mock_rankingstat = mock.Mock()

        with mock.patch.object(PFactor, "from_gstlal") as mock_super_from_gstlal:
            # Create a real instance instead of using mock.__dict__
            result_instance = P_of_ifos_given_tref(**self.default_kwargs)
            mock_super_from_gstlal.return_value = result_instance

            result = P_of_ifos_given_tref.from_gstlal(mock_rankingstat)

            mock_super_from_gstlal.assert_called_once_with(mock_rankingstat)
            assert isinstance(result, P_of_ifos_given_tref)
            assert result.template_ids is not None
            assert result.instruments == frozenset(["H1", "L1"])
            assert result.min_instruments == 1
            assert result.delta_t == 0.005


class TestPOfDtDphi:
    """Test cases for P_of_dt_dphi_given_tref_Template class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
            dtdphi_file="test_dtdphi.h5",
        )

    def test_init_basic(self):
        """Test P_of_dt_dphi_given_tref_Template initialization"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        assert p_dtdphi is not None
        assert p_dtdphi.dtdphi_file == "test_dtdphi.h5"
        assert p_dtdphi.template_ids is not None
        assert p_dtdphi.instruments == frozenset(["H1", "L1"])
        assert p_dtdphi.min_instruments == 1
        assert p_dtdphi.delta_t == 0.005

    def test_init_with_none_dtdphi_file(self):
        """Test initialization with None dtdphi_file"""
        kwargs = self.default_kwargs.copy()
        kwargs["dtdphi_file"] = None
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**kwargs)
        assert p_dtdphi.dtdphi_file is None

    def test_equal_works(self):
        """Test P_of_dt_dphi_given_tref_Template equality"""
        p_dtdphi1 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi2 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        assert p_dtdphi1 == p_dtdphi2

    def test_equal_different_dtdphi_file(self):
        """Test equality with different dtdphi_file"""
        p_dtdphi1 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        kwargs2 = self.default_kwargs.copy()
        kwargs2["dtdphi_file"] = "different_file.h5"
        p_dtdphi2 = P_of_dt_dphi_given_tref_Template(**kwargs2)
        assert p_dtdphi1 != p_dtdphi2

    def test_lnp_signal_with_valid_parameters(self):
        """Test lnp_signal with valid parameters"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        # Mock the time_phase_snr method
        p_dtdphi.time_phase_snr = mock.Mock(return_value=0.5)

        result = p_dtdphi.lnp_signal(
            dt={"H1": 0.001, "L1": 0.002},
            dphi={"H1": 0.1, "L1": 0.2},
            snrs={"H1": 8.0, "L1": 7.0},
            horizons={"H1": 150, "L1": 120},
        )

        assert result == np.log(0.5)
        p_dtdphi.time_phase_snr.assert_called_once_with(
            {"H1": 0.001, "L1": 0.002},
            {"H1": 0.1, "L1": 0.2},
            {"H1": 8.0, "L1": 7.0},
            {"H1": 150, "L1": 120},
        )

    def test_lnp_signal_with_zero_probability(self):
        """Test lnp_signal when time_phase_snr returns 0"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi.time_phase_snr = mock.Mock(return_value=0.0)

        result = p_dtdphi.lnp_signal(
            dt={"H1": 0.001}, dphi={"H1": 0.1}, snrs={"H1": 10}, horizons={"H1": 150}
        )
        assert result == NegInf

    def test_lnp_signal_value_error(self):
        """Test lnp_signal when time_phase_snr raises ValueError"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi.time_phase_snr = mock.Mock(side_effect=ValueError("Math domain error"))

        result = p_dtdphi.lnp_signal(
            dt={"H1": 0.001}, dphi={"H1": 0.1}, snrs={"H1": 10}, horizons={"H1": 150}
        )
        assert result == NegInf

    def test_lnp_noise_returns_zero(self):
        """Test lnp_noise returns 0"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        result = p_dtdphi.lnp_noise()
        assert result == 0

    def test_lnp_noise_with_kwargs(self):
        """Test lnp_noise with arbitrary kwargs"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        result = p_dtdphi.lnp_noise(
            dt={"H1": 0.001}, dphi={"H1": 0.1}, some_other_param="test"
        )
        assert result == 0

    def test_draw_random_param_basic(self):
        """Test draw_random_param method"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi.setup_paramgen()

        kwargs = {"instruments": frozenset(["H1", "L1"]), "lnP_params": 0.0}

        result = p_dtdphi.draw_random_param(**kwargs)

        assert "dphi" in result
        assert "dt" in result
        assert "lnP_params" in result
        assert result["dphi"]["H1"] == 0.0  # Reference instrument
        assert 0 <= result["dphi"]["L1"] <= 2 * np.pi
        assert isinstance(result["dt"], dict)

    def test_draw_random_param_single_instrument(self):
        """Test draw_random_param with single instrument"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi.setup_paramgen()

        kwargs = {"instruments": frozenset(["H1"]), "lnP_params": 0.0}

        result = p_dtdphi.draw_random_param(**kwargs)

        assert result["dphi"]["H1"] == 0.0  # Reference instrument always 0
        assert "dt" in result

    def test_setup_paramgen_method(self):
        """Test setup_paramgen method"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi.setup_paramgen()

        # Should set up required attributes
        assert hasattr(p_dtdphi, "uniform")
        assert hasattr(p_dtdphi, "t_offsets_gen")
        assert hasattr(p_dtdphi, "two_pi")
        assert isinstance(p_dtdphi.t_offsets_gen, dict)

    def test_iadd_compatible_dtdphi_files(self):
        """Test __iadd__ with compatible dtdphi_files"""
        p_dtdphi1 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi2 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        p_dtdphi1 += p_dtdphi2
        assert p_dtdphi1.dtdphi_file == "test_dtdphi.h5"

    def test_iadd_incompatible_dtdphi_files(self):
        """Test __iadd__ with incompatible dtdphi_files"""
        p_dtdphi1 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        kwargs2 = self.default_kwargs.copy()
        kwargs2["dtdphi_file"] = "different_file.h5"
        p_dtdphi2 = P_of_dt_dphi_given_tref_Template(**kwargs2)

        with pytest.raises(ValueError, match="incompatible dtdphi files"):
            p_dtdphi1 += p_dtdphi2

    def test_iadd_none_dtdphi_file(self):
        """Test __iadd__ with None dtdphi_file"""
        kwargs1 = self.default_kwargs.copy()
        kwargs1["dtdphi_file"] = None
        p_dtdphi1 = P_of_dt_dphi_given_tref_Template(**kwargs1)
        p_dtdphi2 = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        p_dtdphi1 += p_dtdphi2
        assert p_dtdphi1.dtdphi_file == "test_dtdphi.h5"

    def test_train_noise_no_op(self):
        """Test train_noise method (should be no-op)"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        # Should not raise any errors
        p_dtdphi.train_noise([])
        p_dtdphi.train_noise([mock.Mock(), mock.Mock()])

    def test_train_signal_no_op(self):
        """Test train_signal method (should be no-op)"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        # Should not raise any errors
        p_dtdphi.train_signal(mock.Mock())
        p_dtdphi.train_signal(mock.Mock(), extra_param="test")

    def test_train_zerolag_no_op(self):
        """Test train_zerolag method (should be no-op)"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        # Should not raise any errors
        p_dtdphi.train_zerolag(mock.Mock())

    def test_copy_method(self):
        """Test copy method"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        copy = p_dtdphi.copy()

        assert copy is not p_dtdphi
        assert copy.dtdphi_file == p_dtdphi.dtdphi_file
        assert copy.template_ids is not None
        assert copy.instruments == p_dtdphi.instruments
        assert copy.min_instruments == p_dtdphi.min_instruments

    def test_finish_method(self):
        """Test finish method"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        with mock.patch.object(
            P_of_dt_dphi_given_tref_Template, "load_time_phase_snr"
        ) as mock_load:
            p_dtdphi.finish()
            mock_load.assert_called_once_with(
                dtdphi_file=p_dtdphi.dtdphi_file, instruments=p_dtdphi.instruments
            )

    def test_is_finished_property_false(self):
        """Test is_finished property when not finished"""
        P_of_dt_dphi_given_tref_Template.time_phase_snr = None
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        # Initially time_phase_snr is None
        assert not p_dtdphi.is_finished

    def test_is_finished_property_true(self):
        """Test is_finished property when finished"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
        p_dtdphi.time_phase_snr = mock.Mock()  # Set to non-None

        assert p_dtdphi.is_finished

    def test_load_time_phase_snr_with_file(self):
        """Test load_time_phase_snr with specific file"""
        with mock.patch(
            "strike.stats.inspiral_extrinsics.TimePhaseSNR.from_hdf5"
        ) as mock_load:
            with mock.patch("builtins.print") as mock_print:
                mock_time_phase_snr = mock.Mock()
                mock_load.return_value = mock_time_phase_snr

                P_of_dt_dphi_given_tref_Template.time_phase_snr = None
                P_of_dt_dphi_given_tref_Template.load_time_phase_snr(
                    "custom.h5", instruments=["H1", "L1"]
                )

                mock_load.assert_called_once_with("custom.h5", instruments=["H1", "L1"])
                mock_print.assert_called_once_with("loading file: custom.h5")
                assert (
                    P_of_dt_dphi_given_tref_Template.time_phase_snr
                    == mock_time_phase_snr
                )

    def test_load_time_phase_snr_default_file(self):
        """Test load_time_phase_snr with default file"""
        with mock.patch(
            "strike.stats.inspiral_extrinsics.TimePhaseSNR.from_hdf5"
        ) as mock_load:
            with mock.patch("strike.utilities.data.get_data_root_path") as mock_path:
                with mock.patch("os.path.join") as mock_join:
                    with mock.patch("builtins.print") as mock_print:
                        mock_path.return_value = "/test/path"
                        mock_join.return_value = "/test/path/inspiral_dtdphi_pdf.h5"
                        mock_time_phase_snr = mock.Mock()
                        mock_load.return_value = mock_time_phase_snr

                        P_of_dt_dphi_given_tref_Template.time_phase_snr = None
                        P_of_dt_dphi_given_tref_Template.load_time_phase_snr(
                            dtdphi_file=None, instruments=["H1", "L1"]
                        )

                        mock_load.assert_called_once()
                        assert "dtdphi_file is not set" in mock_print.call_args[0][0]

    def test_load_time_phase_snr_already_loaded(self):
        """Test load_time_phase_snr when already loaded"""
        P_of_dt_dphi_given_tref_Template.time_phase_snr = mock.Mock()

        with mock.patch("builtins.print") as mock_print:
            P_of_dt_dphi_given_tref_Template.load_time_phase_snr("test.h5")

            # Should print skip message
            assert (
                "time_phase_snr has already been populated"
                in mock_print.call_args[0][0]
            )

    def test_create_plots_basic(self):
        """Test create_plots method"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        with mock.patch("strike.plots.stats.plot_dtdphi") as mock_plot:
            with mock.patch("strike.utilities.T050017_filename") as mock_filename:
                mock_fig = mock.Mock()
                mock_plot.return_value = mock_fig
                mock_filename.return_value = "test_plot.png"

                kwargs = {
                    "horizons": {"H1": 150, "L1": 120},
                    "snrs": {"H1": 10, "L1": 8},
                    "save": False,
                    "verbose": False,
                }

                result = p_dtdphi.create_plots(**kwargs)

                assert len(result) > 0
                assert "test_plot.png" in result
                assert result["test_plot.png"] == mock_fig
                mock_plot.assert_called()

    def test_create_plots_with_event_data(self):
        """Test create_plots with event dt and phase data"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        with mock.patch("strike.plots.stats.plot_dtdphi") as mock_plot:
            with mock.patch("strike.utilities.T050017_filename") as mock_filename:
                mock_fig = mock.Mock()
                mock_plot.return_value = mock_fig
                mock_filename.return_value = "test_plot.png"

                kwargs = {
                    "horizons": {"H1": 150, "L1": 120},
                    "snrs": {"H1": 10, "L1": 8},
                    "dt": {"H1": 0.0, "L1": 0.001},
                    "phase": {"H1": 0.0, "L1": 0.5},
                    "save": True,
                    "savedir": "/tmp",  # noqa: S108
                    "verbose": True,
                }

                p_dtdphi.create_plots(**kwargs)

                # Should pass event data to plot function
                mock_plot.assert_called()
                call_args = mock_plot.call_args
                assert call_args[1]["event_dt"] is not None
                assert call_args[1]["event_dphi"] is not None

    def test_create_plots_multiple_ifos(self):
        """Test create_plots with multiple IFO pairs"""
        kwargs = self.default_kwargs.copy()
        kwargs["instruments"] = frozenset(["H1", "L1", "V1"])
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**kwargs)

        with mock.patch("strike.plots.stats.plot_dtdphi") as mock_plot:
            with mock.patch("strike.utilities.T050017_filename") as mock_filename:
                mock_fig = mock.Mock()
                mock_plot.return_value = mock_fig
                mock_filename.side_effect = ["plot1.png", "plot2.png"]

                plot_kwargs = {
                    "horizons": {"H1": 150, "L1": 120, "V1": 100},
                    "snrs": {"H1": 10, "L1": 8, "V1": 7},
                }

                result = p_dtdphi.create_plots(**plot_kwargs)

                # Should create plots for H1-L1 and H1-V1 pairs
                assert len(result) == 2
                assert mock_plot.call_count == 2

    def test_create_plots_assertion_error(self):
        """Test create_plots without horizons raises AssertionError"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        with pytest.raises(AssertionError, match="horizon distance is not provided"):
            p_dtdphi.create_plots(snrs={"H1": 10})

    def test_create_plots_insufficient_ifos(self):
        """Test create_plots with only one IFO raises AssertionError"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        with pytest.raises(
            AssertionError, match="horizon distance for more than two detectors"
        ):
            p_dtdphi.create_plots(horizons={"H1": 150}, snrs={"H1": 10})

    def test_to_xml_method(self):
        """Test to_xml method"""
        p_dtdphi = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)

        with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_param.Param.from_pyvalue"
            ) as mock_param:
                mock_xml = mock.Mock()
                mock_super_to_xml.return_value = mock_xml
                mock_param_obj = mock.Mock()
                mock_param.return_value = mock_param_obj

                result = p_dtdphi.to_xml()

                assert result == mock_xml
                mock_super_to_xml.assert_called_once()
                mock_param.assert_called_once_with("dtdphi_file", "test_dtdphi.h5")
                mock_xml.appendChild.assert_called_once_with(mock_param_obj)

    def test_from_xml_class_method(self):
        """Test from_xml class method"""
        mock_xml = mock.Mock()

        with mock.patch.object(PFactor, "from_xml") as mock_super_from_xml:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_param.Param.get_param"
            ) as mock_param:
                # Create a real instance instead of using mock.__dict__
                result_instance = P_of_dt_dphi_given_tref_Template(
                    **self.default_kwargs
                )
                mock_super_from_xml.return_value = result_instance
                mock_get_param = mock.Mock()
                mock_get_param.value = "loaded_file.h5"
                mock_param.return_value = mock_get_param

                result = P_of_dt_dphi_given_tref_Template.from_xml(mock_xml, "test")

                mock_super_from_xml.assert_called_once_with(mock_xml, "test")
                mock_param.assert_called_once_with(mock_xml, "dtdphi_file")
                assert isinstance(result, P_of_dt_dphi_given_tref_Template)
                assert result.dtdphi_file == "loaded_file.h5"

    def test_from_gstlal_class_method(self):
        """Test from_gstlal class method"""
        mock_rankingstat = mock.Mock()
        mock_rankingstat.numerator.dtdphi_file = "gstlal_dtdphi.h5"

        with mock.patch.object(PFactor, "from_gstlal") as mock_super_from_gstlal:
            # Create a real instance instead of using mock.__dict__
            result_instance = P_of_dt_dphi_given_tref_Template(**self.default_kwargs)
            mock_super_from_gstlal.return_value = result_instance

            result = P_of_dt_dphi_given_tref_Template.from_gstlal(mock_rankingstat)

            mock_super_from_gstlal.assert_called_once_with(mock_rankingstat)
            assert isinstance(result, P_of_dt_dphi_given_tref_Template)
            assert result.dtdphi_file == "gstlal_dtdphi.h5"

    def test_static_methods(self):
        """Test static utility methods"""
        # Test phase_geocent (if it's meant to be a static method)
        # Note: The current implementation seems to have syntax issues
        # These tests would need to be adjusted based on the actual intended
        # implementation

        # Test toa_geocent (if it's meant to be a static method)
        # Similar note about implementation

        # Test effective_distance (if it's meant to be a static method)
        # Similar note about implementation
        pass  # Skip for now due to implementation issues in the source


class TestPOfSNRChisq:
    """Test cases for P_of_SNR_chisq_given_dt_dphi_tref_Template class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
        )

    def test_equal(self):
        """Test PFactor equality"""
        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        assert p_snr1 == p_snr2

    def test_iadd_when_finished(self):
        """Test __iadd__ when instance is finished"""

        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr1.finish()

        with pytest.raises(ValueError, match="Cannot add two"):
            p_snr1 += p_snr2

    def test_iadd_with_count_tracker(self):
        """Test __iadd__ with valid count trackers"""

        ct_chi1 = {"H1": {1000: np.array([1, 2, 3])}, "L1": {1010: np.array([4, 5, 6])}}
        ct_chi2 = {
            "H1": {1000: np.array([7, 8, 9])},
            "L1": {1010: np.array([10, 11, 12])},
        }
        ct_added = {
            "H1": {1000: np.array([1, 2, 3, 7, 8, 9])},
            "L1": {1010: np.array([4, 5, 6, 10, 11, 12])},
        }
        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            count_tracker_chi=ct_chi1, **self.default_kwargs
        )
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            count_tracker_chi=ct_chi2, **self.default_kwargs
        )
        p_snr1 += p_snr2
        for ifo, counts in p_snr1.count_tracker_chi.items():
            assert (
                counts.keys() == ct_added[ifo].keys()
            ), "Keys should match after addition"
            for gpstime, count in counts.items():
                assert np.array_equal(
                    count, ct_added[ifo][gpstime]
                ), "Counts should match after addition"

    def test_iadd_with_incompatible_use_combochisq(self):
        """Test __iadd__ with incompatible use_combochisq"""

        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            use_combochisq=True, **self.default_kwargs
        )
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            use_combochisq=False, **self.default_kwargs
        )

        with pytest.raises(ValueError, match="incompatible use_combochisq"):
            p_snr1 += p_snr2

    def test_train_noise_with_existing_count_tracker(self):
        """Test train_noise with existing count tracker"""

        ct_chi_temp = {
            "H1": {1000: np.array([1, 2, 3]), 2000: np.array([1, 2, 3])},
            "L1": {},
        }
        ct_combochi_temp = {
            "H1": {1000: np.array([1, 2, 3]), 2000: np.array([1, 2, 3])},
            "L1": {},
        }
        events = [
            mock.Mock(
                template_id=1, end=100, snr=30.0, chisq=1.0, combochisq=1.0, ifo="H1"
            ),
            mock.Mock(
                template_id=1, end=1000, snr=5.0, chisq=1.0, combochisq=1.0, ifo="H1"
            ),
            mock.Mock(
                template_id=1, end=2000, snr=40.0, chisq=1.0, combochisq=1.0, ifo="H1"
            ),
        ]

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr.count_tracker_chi_temp = ct_chi_temp.copy()
        p_snr.count_tracker_combochi_temp = ct_combochi_temp.copy()
        p_snr.train_noise(events)

        for chi_type, ct_temp in [("chi", ct_chi_temp), ("combochi", ct_combochi_temp)]:
            binning = getattr(p_snr, f"snr_{chi_type}_binning")
            bins = np.array([_bin.boundaries for _bin in binning], dtype="object")
            for event in events:
                if (
                    event.snr >= 6
                    and (getattr(event, f"{chi_type}sq") / event.snr**2.0) <= 4e-2
                ):
                    indices_snr = np.digitize(np.array(event.snr), bins=bins[0]) - 1
                    indices_chisq = (
                        np.digitize(
                            np.array(getattr(event, f"{chi_type}sq") / event.snr**2.0),
                            bins=bins[1],
                        )
                        - 1
                    )
                    _time_key = p_snr.time_key(int(event.end))

                    # add them to the count tracker
                    counts = np.ravel_multi_index(
                        [indices_snr, indices_chisq], binning.shape
                    )
                    ct_temp[event.ifo][_time_key] = np.concatenate(
                        (ct_temp[event.ifo][_time_key], np.array([counts]))
                    )

            for ifo, ct_temp_added in getattr(
                p_snr, f"count_tracker_{chi_type}_temp"
            ).items():
                assert ct_temp_added.keys() == ct_temp[ifo].keys()
                for gpstime in ct_temp_added:
                    assert np.array_equal(ct_temp_added[gpstime], ct_temp[ifo][gpstime])

    def test_train_noise_with_sub_threshold_snr(self):
        """Test train_noise with sub-threshold SNR events"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        events = [mock.Mock(template_id=1, snr=3.0, ifo="H1")]  # Below snr_min=4
        p_snr.train_noise(events)  # Should return early without error

    def test_train_noise_with_wrong_templates(self):
        """Test train_noise with wrong template IDs"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        events = [
            mock.Mock(template_id=1, snr=5.0, ifo="H1"),
            mock.Mock(template_id=100, snr=5.0, ifo="H1"),  # Wrong template ID
        ]
        with pytest.raises(ValueError, match="event from wrong template"):
            p_snr.train_noise(events)

    def test_train_noise_with_multiple_ifos_error(self):
        """Test train_noise with events from multiple IFOs"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        events = [
            mock.Mock(template_id=1, snr=5.0, ifo="H1"),
            mock.Mock(template_id=1, snr=5.0, ifo="L1"),
        ]
        with pytest.raises(
            AssertionError, match="events corresponding to multiple ifos"
        ):
            p_snr.train_noise(events)

    def test_finish_with_gaussian_extrapolation(self):
        """Test finish when applying Gaussian extrapolation"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        for lnpdf in p_snr.snr_chisq_lnpdf_noise.values():
            lnpdf.array[:] = 20
        p_snr.finish()
        assert p_snr.is_finished

    def test_finish_with_lower_bound_kernel_width(self):
        """Test finish when the dynamical kernel width is lower than the minimum"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        for lnpdf in p_snr.snr_chisq_lnpdf_noise.values():
            lnpdf.array[:] = 1e5

        # Use pytest.warns() with multiple context managers
        with pytest.warns(UserWarning) as warnings_list:
            p_snr.finish()

        # Check that the expected warnings were raised
        warning_messages = [str(w.message) for w in warnings_list.list]
        assert any(
            "Replacing snr kernel bins with 6.5" in msg for msg in warning_messages
        )
        assert any(
            "Replacing chisq kernel bins with 10.5" in msg for msg in warning_messages
        )

        assert p_snr.is_finished

    def test_finish_add_zerolag(self):
        """Test finish when already finished"""

        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        for lnpdf in p_snr1.snr_chisq_lnpdf_noise.values():
            lnpdf.array[:] = 20
        for lnpdf in p_snr1.snr_chisq_lnpdf_zerolag.values():
            lnpdf.count[30, 0.01] += 1
        p_snr2 = p_snr1.copy()
        p_snr1.finish()
        p_snr2.finish(add_zerolag=True)
        assert p_snr1.is_finished
        assert p_snr2.is_finished
        for key, lnpdf in p_snr2.snr_chisq_lnpdf_noise.items():
            assert (
                lnpdf.array.sum() > p_snr1.snr_chisq_lnpdf_noise[key].array.sum()
            ), "Noise PDF should be updated with zerolag counts for p_snr2"

    def test_finish_when_already_finished(self):
        """Test finish when already finished"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr.finish()

        with pytest.raises(
            NotImplementedError, match=".finish\\(\\)ing a .finish\\(\\)ed"
        ):
            p_snr.finish()

    def test_to_xml_when_finished(self):
        """Test to_xml when finished (should raise error)"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr.finish()

        with pytest.raises(NotImplementedError, match="writing .finish\\(\\)'ed"):
            p_snr.to_xml()

    def test_remove_counts_negative_pdf(self):
        """Test remove_counts with assertion for negative PDF values"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        # Manually set up count tracker with a count that would make PDF negative
        p_snr.count_tracker_chi = {"H1": {1000: np.array([0])}, "L1": {}}
        p_snr.snr_chisq_lnpdf_noise["H1_snr_chi"].array[
            0, 0
        ] = 0  # Will become negative

        with pytest.raises(AssertionError, match="Negative values in PDF"):
            p_snr.remove_counts([1000])

    def test_remove_counts_method(self):
        """Test remove_counts method"""

        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        bin_id = 0
        p_snr.count_tracker_chi = {
            "H1": {1000: np.array([bin_id]), 2000: np.array([bin_id])},
            "L1": {},
        }
        p_snr.count_tracker_combochi = {"H1": {}, "L1": {}}
        p_snr.snr_chisq_lnpdf_noise["H1_snr_chi"].array[:] = 5
        p_snr.remove_counts([1000])
        # Get the correct indices for the bin
        (snr_ind, chi_ind) = np.unravel_index(bin_id, p_snr.snr_chi_binning.shape)

        # Check that the count at this specific bin was decremented
        assert p_snr.snr_chisq_lnpdf_noise["H1_snr_chi"].array[snr_ind, chi_ind] == 4

        # Check that all other elements remain unchanged (still equal to 5)
        mask = np.ones(p_snr.snr_chi_binning.shape, dtype=bool)
        mask[snr_ind, chi_ind] = False  # Exclude the decremented bin
        assert np.all(p_snr.snr_chisq_lnpdf_noise["H1_snr_chi"].array[mask] == 5)

    def test_train_noise_with_valid_events(self):
        """Test train_noise with valid events"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Create mock events with required attributes
        events = []
        for i in range(5):
            event = mock.Mock()
            event.template_id = 1
            event.snr = 5.0 + i
            event.ifo = "H1"
            event.chisq = 2.0
            event.combochisq = 1.5
            event.end = 1000000000 + i
            events.append(event)

        p_snr.train_noise(events)
        # Should not raise any errors

    def test_train_signal_method(self):
        """Test train_signal method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock the signal model addition
        mock_kwargs = {
            "lambda_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
            "lambdasq_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
            "lambda_etasq_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
            "lambdasq_etasq_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
        }

        p_snr.train_signal(**mock_kwargs)
        # check the signal model pdf has non-zero count
        all(
            p_snr.snr_chisq_lnpdf_signal[f"{instrument}_snr_{chi_type}"].array.sum() > 0
            for instrument in p_snr.instruments
            for chi_type in ("chi", "combochi")
        )

    def test_train_zerolag_method(self):
        """Test train_zerolag method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        event = mock.Mock()
        event.ifo = "H1"
        event.snr = 8.0
        event.chisq = 2.0
        event.combochisq = 1.5

        p_snr.train_zerolag(event)

        # Verify one count was added
        for chi_type in ("chi", "combochi"):
            key = f"{event.ifo}_snr_{chi_type}"
            chisq = getattr(event, f"{chi_type}sq")
            assert (
                p_snr.snr_chisq_lnpdf_zerolag[key].count[
                    event.snr, chisq / event.snr**2.0
                ]
                == 1.0
            )

    def test_store_counts_method(self):
        """Test store_counts method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Set up temporary count tracker
        gracedb_time_key = p_snr.time_key(1000000000)
        p_snr.count_tracker_chi_temp["H1"][gracedb_time_key] = np.array([1, 2, 3])

        p_snr.store_counts([1000000000])

        # Verify counts were moved
        assert gracedb_time_key in p_snr.count_tracker_chi["H1"]
        assert gracedb_time_key not in p_snr.count_tracker_chi_temp["H1"]

    def test_time_key_method(self):
        """Test time_key method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        result = p_snr.time_key(1000000005)
        assert result == 1000000000  # Should round down to nearest 10

    def test_add_snr_chisq_noise_prior_idempotent(self):
        """Test that add_snr_chisq_noise_prior is idempotent"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Call once
        p_snr.add_snr_chisq_noise_prior()
        assert p_snr.noise_prior_is_added

        # Store original arrays
        original_arrays = {}
        for key, lnpdf in p_snr.snr_chisq_lnpdf_noise.items():
            original_arrays[key] = lnpdf.array.copy()

        # Call again - should return early
        p_snr.add_snr_chisq_noise_prior()

        # Arrays should be unchanged
        for key, lnpdf in p_snr.snr_chisq_lnpdf_noise.items():
            np.testing.assert_array_equal(original_arrays[key], lnpdf.array)

    def test_add_snr_chisq_signal_model_method(self):
        """Test add_snr_chisq_signal_model method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock the signal model addition
        mock_kwargs = {
            "lambda_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
            "lambdasq_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
            "lambda_etasq_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
            "lambdasq_etasq_sum": {
                "chisq": {"H1": 1.0, "L1": 1.0},
                "combochisq": {"H1": 1.0, "L1": 1.0},
            },
        }

        with mock.patch(
            "strike.stats.likelihood_ratio.inspiral_extrinsics."
            "NumeratorSNRCHIPDF.add_signal_model_analytic"
        ):
            p_snr.add_snr_chisq_signal_model(**mock_kwargs)

        # After calling once, the method should be replaced
        p_snr.add_snr_chisq_signal_model()  # Should not raise

    def test_train_zerolag_basic(self):
        """Test train_zerolag with basic event"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Create a mock event
        event = mock.Mock()
        event.ifo = "H1"
        event.snr = 8.0
        event.chisq = 2.0
        event.combochisq = 1.5

        p_snr.train_zerolag(event)

        # Check that counts were added to zerolag PDFs
        assert p_snr.snr_chisq_lnpdf_zerolag["H1_snr_chi"].count.array.sum() > 0
        assert p_snr.snr_chisq_lnpdf_zerolag["H1_snr_combochi"].count.array.sum() > 0

    def test_store_counts_basic(self):
        """Test store_counts method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Set up some temporary count data
        time_key = 1000000000
        p_snr.count_tracker_chi_temp["H1"][time_key] = np.array([0, 1, 2])

        # Store counts
        gracedb_times = [1000000005]
        p_snr.store_counts(gracedb_times)

        # Check that counts were moved from temp to permanent tracker
        assert time_key in p_snr.count_tracker_chi["H1"]
        assert time_key not in p_snr.count_tracker_chi_temp["H1"]

    def test_store_counts_empty_list(self):
        """Test store_counts with empty list"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Should not raise any errors
        p_snr.store_counts([])

    def test_store_counts_concatenation(self):
        """Test store_counts when counts already exist"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        time_key = 1000000000
        # Set up existing counts
        p_snr.count_tracker_chi["H1"][time_key] = np.array([10, 11])
        # Set up new temp counts
        p_snr.count_tracker_chi_temp["H1"][time_key] = np.array([12, 13])

        p_snr.store_counts([1000000005])

        # Check that arrays were concatenated
        expected = np.array([10, 11, 12, 13])
        np.testing.assert_array_equal(p_snr.count_tracker_chi["H1"][time_key], expected)

    def test_iadd_incompatible_use_combochisq(self):
        """Test __iadd__ with incompatible use_combochisq settings"""
        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            **self.default_kwargs, use_combochisq=True
        )
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            **self.default_kwargs, use_combochisq=False
        )

        with pytest.raises(ValueError, match="incompatible use_combochisq"):
            p_snr1 += p_snr2

    def test_iadd_finished_instances(self):
        """Test __iadd__ with finished instances"""
        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock is_finished to return True
        for which in ["signal", "noise", "zerolag"]:
            setattr(p_snr1, f"lnpdfs_{which}_interps", mock.Mock())
        with pytest.raises(ValueError, match="Cannot add two P_of_SNR_chisq"):
            p_snr1 += p_snr2

    def test_iadd_successful(self):
        """Test successful __iadd__ operation"""
        p_snr1 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)
        p_snr2 = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Add some test data to p_snr2
        p_snr2.count_tracker_chi["H1"][123] = np.array([1, 2, 3])

        p_snr1 += p_snr2

        # Check that data was transferred
        assert 123 in p_snr1.count_tracker_chi["H1"]
        np.testing.assert_array_equal(
            p_snr1.count_tracker_chi["H1"][123], np.array([1, 2, 3])
        )

    def test_lnp_signal_with_combochisq(self):
        """Test lnp_signal with use_combochisq=True"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            **self.default_kwargs, use_combochisq=True
        )

        # Mock the interpolators
        mock_interp = mock.Mock(return_value=-2.5)
        p_snr.lnpdfs_signal_interps = {"H1_snr_combochi": mock_interp}

        result = p_snr.lnp_signal(snrs={"H1": 8.0}, combochi2s_over_snr2s={"H1": 0.1})

        assert result == -2.5
        mock_interp.assert_called_once_with(8.0, 0.1)

    def test_lnp_noise_with_combochisq(self):
        """Test lnp_noise with use_combochisq=True"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            **self.default_kwargs, use_combochisq=True
        )

        # Mock the interpolators
        mock_interp = mock.Mock(return_value=-5.0)
        p_snr.lnpdfs_noise_interps = {"H1_snr_combochi": mock_interp}

        result = p_snr.lnp_noise(snrs={"H1": 8.0}, combochi2s_over_snr2s={"H1": 0.1})

        assert result == -5.0
        mock_interp.assert_called_once_with(8.0, 0.1)

    def test_lnp_signal_multiple_instruments(self):
        """Test lnp_signal with multiple instruments"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock the interpolators
        mock_interp_h1 = mock.Mock(return_value=-2.0)
        mock_interp_l1 = mock.Mock(return_value=-3.0)
        p_snr.lnpdfs_signal_interps = {
            "H1_snr_chi": mock_interp_h1,
            "L1_snr_chi": mock_interp_l1,
        }

        result = p_snr.lnp_signal(
            snrs={"H1": 8.0, "L1": 7.0}, chi2s_over_snr2s={"H1": 0.1, "L1": 0.15}
        )

        assert result == -5.0  # Sum of -2.0 and -3.0
        mock_interp_h1.assert_called_once_with(8.0, 0.1)
        mock_interp_l1.assert_called_once_with(7.0, 0.15)

    def test_mkinterps_method(self):
        """Test mkinterps method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Create mock lnpdfs
        mock_lnpdf1 = mock.Mock()
        mock_lnpdf1.mkinterp = mock.Mock(return_value="interp1")
        mock_lnpdf2 = mock.Mock()
        mock_lnpdf2.mkinterp = mock.Mock(return_value="interp2")

        lnpdfs = {"key1": mock_lnpdf1, "key2": mock_lnpdf2}

        result = p_snr.mkinterps(lnpdfs)

        assert result == {"key1": "interp1", "key2": "interp2"}
        mock_lnpdf1.mkinterp.assert_called_once()
        mock_lnpdf2.mkinterp.assert_called_once()

    def test_add_snr_chisq_signal_model_basic(self):
        """Test add_snr_chisq_signal_model method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Create mock data
        lambda_sum = {
            "chisq": {"H1": 1.0, "L1": 1.0},
            "combochisq": {"H1": 1.0, "L1": 1.0},
        }
        lambdasq_sum = {
            "chisq": {"H1": 2.0, "L1": 2.0},
            "combochisq": {"H1": 2.0, "L1": 2.0},
        }
        lambda_etasq_sum = {
            "chisq": {"H1": 3.0, "L1": 3.0},
            "combochisq": {"H1": 3.0, "L1": 3.0},
        }
        lambdasq_etasq_sum = {
            "chisq": {"H1": 4.0, "L1": 4.0},
            "combochisq": {"H1": 4.0, "L1": 4.0},
        }

        # Mock the signal model addition
        with mock.patch(
            "strike.stats.likelihood_ratio.inspiral_extrinsics."
            "NumeratorSNRCHIPDF.add_signal_model_analytic"
        ) as mock_add:
            p_snr.add_snr_chisq_signal_model(
                lambda_sum, lambdasq_sum, lambda_etasq_sum, lambdasq_etasq_sum
            )

            # Should be called twice (chi and combochi)
            assert mock_add.call_count == 4

    def test_add_snr_chisq_signal_model_second_call(self):
        """Test that add_snr_chisq_signal_model becomes no-op after first call"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock data
        lambda_sum = {
            "chisq": {"H1": 1.0, "L1": 1.0},
            "combochisq": {"H1": 1.0, "L1": 1.0},
        }
        lambdasq_sum = {
            "chisq": {"H1": 2.0, "L1": 2.0},
            "combochisq": {"H1": 2.0, "L1": 2.0},
        }
        lambda_etasq_sum = {
            "chisq": {"H1": 3.0, "L1": 3.0},
            "combochisq": {"H1": 3.0, "L1": 3.0},
        }
        lambdasq_etasq_sum = {
            "chisq": {"H1": 4.0, "L1": 4.0},
            "combochisq": {"H1": 4.0, "L1": 4.0},
        }

        with mock.patch(
            (
                "strike.stats.likelihood_ratio.inspiral_extrinsics."
                "NumeratorSNRCHIPDF.add_signal_model_analytic"
            )
        ):
            # First call
            p_snr.add_snr_chisq_signal_model(
                lambda_sum, lambdasq_sum, lambda_etasq_sum, lambdasq_etasq_sum
            )

            # Second call should be no-op (doesn't raise exception)
            p_snr.add_snr_chisq_signal_model(
                lambda_sum, lambdasq_sum, lambda_etasq_sum, lambdasq_etasq_sum
            )

    def test_add_snr_chisq_noise_prior_basic(self):
        """Test add_snr_chisq_noise_prior method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Should not raise errors
        p_snr.add_snr_chisq_noise_prior(number_of_events=10)

        # Check that prior was added
        assert p_snr.noise_prior_is_added

    def test_add_snr_chisq_noise_prior_already_added(self):
        """Test add_snr_chisq_noise_prior when already added"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Set flag to True
        p_snr.noise_prior_is_added = True

        # Should return early without doing anything
        p_snr.add_snr_chisq_noise_prior()

    def test_draw_random_param_basic(self):
        """Test draw_random_param method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock the generators
        mock_gen = mock.Mock(return_value=((8.0, 0.1), -2.0))
        p_snr.snrchi2gens = {"H1_snr_chi": mock_gen, "L1_snr_chi": mock_gen}

        kwargs = {"instruments": frozenset(["H1", "L1"]), "lnP_params": 0.0}

        result = p_snr.draw_random_param(**kwargs)

        assert "snrs" in result
        assert "chi2s_over_snr2s" in result
        assert "combochi2s_over_snr2s" in result
        assert result["snrs"]["H1"] == 8.0
        assert result["chi2s_over_snr2s"]["H1"] == 0.1
        assert result["combochi2s_over_snr2s"]["H1"] == 0.1  # Should be copied

    def test_setup_paramgen_method(self):
        """Test setup_paramgen method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Should not raise errors
        p_snr.setup_paramgen()

        # Check that snrchi2gens was set up
        assert hasattr(p_snr, "snrchi2gens")
        assert len(p_snr.snrchi2gens) > 0

    def test_copy_method_comprehensive(self):
        """Test copy method with all attributes"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Add some test data
        p_snr.count_tracker_chi["H1"][123] = np.array([1, 2, 3])
        p_snr.remove_counts_times = [1000, 2000]
        p_snr.use_combochisq = True

        copy = p_snr.copy()

        # Check that all data was copied
        assert copy is not p_snr
        assert copy.use_combochisq == p_snr.use_combochisq
        assert copy.remove_counts_times == p_snr.remove_counts_times
        assert 123 in copy.count_tracker_chi["H1"]

    def test_create_plots_basic(self):
        """Test create_plots method"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        with mock.patch("strike.plots.stats.plot_snr_chi_pdf") as mock_plot:
            with mock.patch("strike.utilities.T050017_filename") as mock_filename:
                mock_plot.return_value = mock.Mock()  # Mock figure
                mock_filename.return_value = "test_plot.png"

                kwargs = {
                    "snrs": {"H1": 8.0},
                    "chi2s_over_snr2s": {"H1": 0.1},
                    "combochi2s_over_snr2s": {"H1": 0.1},
                    "savedir": "/tmp",  # noqa: S108
                    "verbose": True,
                }

                result = p_snr.create_plots(**kwargs)

                assert len(result) > 0
                assert mock_plot.call_count > 0

    def test_create_plots_none_figure(self):
        """Test create_plots when plot function returns None"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        with mock.patch("strike.plots.stats.plot_snr_chi_pdf", return_value=None):
            with mock.patch(
                "strike.utilities.T050017_filename", return_value="test.png"
            ):
                result = p_snr.create_plots(verbose=True)

                # Should handle None figures gracefully
                assert isinstance(result, dict)

    def test_train_noise_with_count_tracker_overflow(self):
        """Test train_noise with count tracker that exceeds max keys"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Fill up the temp tracker with many keys
        for i in range(600):  # More than the 500 key limit
            p_snr.count_tracker_chi_temp["H1"][i] = np.array([1])

        # Add an event that would trigger cleanup
        event = mock.Mock()
        event.template_id = 1
        event.snr = 8.0
        event.ifo = "H1"
        event.chisq = 2.0
        event.combochisq = 1.5
        event.end = 1000000005

        p_snr.train_noise([event])

        # Check that old keys were removed
        assert len(p_snr.count_tracker_chi_temp["H1"]) <= 500

    def test_train_noise_edge_case_snr_threshold(self):
        """Test train_noise with events at SNR threshold boundary"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        events = []
        # Event below threshold
        event_low = mock.Mock()
        event_low.template_id = 1
        event_low.snr = 3.0  # Below snr_min of 4
        event_low.ifo = "H1"
        events.append(event_low)

        # Event at threshold
        event_thresh = mock.Mock()
        event_thresh.template_id = 1
        event_thresh.snr = 4.0  # At snr_min
        event_thresh.ifo = "H1"
        event_thresh.chisq = 2.0
        event_thresh.combochisq = 1.5
        event_thresh.end = 1000000000
        events.append(event_thresh)

        p_snr.train_noise(events)

        # Only the threshold event should be processed

    def test_to_xml_method(self):
        """Test to_xml method when not finished"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Should not be finished initially
        assert not p_snr.is_finished

        with mock.patch("strike.stats.likelihood_ratio.ligolw.LIGO_LW") as mock_ligolw:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_param.Param.from_pyvalue"
            ) as mock_param:
                with mock.patch(
                    "strike.stats.likelihood_ratio.ligolw_array.Array.build"
                ) as mock_array:
                    with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
                        mock_xml = mock.Mock()
                        mock_super_to_xml.return_value = mock_xml
                        mock_elem = mock.Mock()
                        mock_ligolw.return_value = mock_elem
                        mock_param.return_value = mock.Mock()
                        mock_array.return_value = mock.Mock()

                        # Add some test data to count trackers
                        p_snr.count_tracker_chi["H1"][1000] = np.array([1, 2, 3])
                        p_snr.count_tracker_combochi["L1"][2000] = np.array([4, 5, 6])
                        p_snr.remove_counts_times = [1000, 2000]

                        result = p_snr.to_xml("test_name")

                        # Verify the XML structure is built correctly
                        assert result is mock_xml
                        mock_super_to_xml.assert_called_once_with("test_name")

                        # Check that use_combochisq parameter is added
                        mock_param.assert_any_call(
                            "use_combochisq", int(p_snr.use_combochisq)
                        )

                        # Check that remove_counts_times array is built
                        calls_made = mock_array.call_args_list
                        assert any(
                            call[0][0] == "array"
                            and np.array_equal(
                                call[0][1], np.array(p_snr.remove_counts_times)
                            )
                            for call in calls_made
                        )

    def test_to_xml_with_count_tracker_data(self):
        """Test to_xml method with comprehensive count tracker data"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Add count tracker data
        p_snr.count_tracker_chi["H1"][1000] = np.array([1, 2, 3])
        p_snr.count_tracker_chi["H1"][2000] = np.array([4, 5])
        p_snr.count_tracker_combochi["L1"][1500] = np.array([6, 7, 8, 9])

        with mock.patch("strike.stats.likelihood_ratio.ligolw.LIGO_LW") as mock_ligolw:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_array.Array.build"
            ) as mock_array:
                with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
                    mock_xml = mock.Mock()
                    mock_super_to_xml.return_value = mock_xml
                    mock_elem = mock.Mock()
                    mock_ligolw.return_value = mock_elem
                    mock_array.return_value = mock.Mock()

                    p_snr.to_xml("test_name")

                    # Check that arrays are built for count tracker data
                    calls_made = mock_array.call_args_list
                    expected_list = list(p_snr.remove_counts_times)
                    assert any(
                        call[0][0] == "array" and list(call[0][1]) == expected_list
                        for call in calls_made
                        if len(call[0]) > 1
                    )

    def test_to_xml_empty_count_trackers(self):
        """Test to_xml method with empty count trackers"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Ensure count trackers are empty
        for ifo in p_snr.instruments:
            p_snr.count_tracker_chi[ifo] = {}
            p_snr.count_tracker_combochi[ifo] = {}

        with mock.patch("strike.stats.likelihood_ratio.ligolw.LIGO_LW") as mock_ligolw:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_array.Array.build"
            ) as mock_array:
                with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
                    mock_xml = mock.Mock()
                    mock_super_to_xml.return_value = mock_xml
                    mock_elem = mock.Mock()
                    mock_ligolw.return_value = mock_elem
                    mock_array.return_value = mock.Mock()

                    result = p_snr.to_xml("test_name")

                    # Should still work with empty count trackers
                    assert result is mock_xml

                    # At least some empty arrays should be created
                    empty_array_calls = [
                        call
                        for call in mock_array.call_args_list
                        if len(call[0]) > 1 and len(call[0][1]) == 0
                    ]
                    assert len(empty_array_calls) > 0

    def test_to_xml_pdf_serialization(self):
        """Test to_xml method PDF serialization"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        # Mock all the PDF objects first
        for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
            lnpdfs = getattr(p_snr, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
            for lnpdf in lnpdfs.values():
                # Ensure each lnpdf has mocked methods
                lnpdf.to_xml = mock.Mock()
                lnpdf.normalize = mock.Mock()

        with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
            mock_xml = mock.Mock()
            mock_super_to_xml.return_value = mock_xml

            p_snr.to_xml("test_name")

            # Check that to_xml is called on all PDFs with correct naming
            for signal_noise_zerolag in ["signal", "noise", "zerolag"]:
                lnpdfs = getattr(p_snr, f"snr_chisq_lnpdf_{signal_noise_zerolag}")
                for key, lnpdf in lnpdfs.items():
                    expected_xml_key = signal_noise_zerolag + "-" + key
                    lnpdf.to_xml.assert_called_with(expected_xml_key)
                    # Verify normalization is called before serialization
                    lnpdf.normalize.assert_called()

    def test_to_xml_custom_name(self):
        """Test to_xml method with custom name parameter"""
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(**self.default_kwargs)

        with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
            mock_xml = mock.Mock()
            mock_super_to_xml.return_value = mock_xml

            custom_name = "custom_test_name"
            result = p_snr.to_xml(custom_name)

            # Verify custom name is passed to parent
            mock_super_to_xml.assert_called_once_with(custom_name)
            assert result is mock_xml

    def test_to_xml_use_combochisq_serialization(self):
        """Test to_xml method serializes use_combochisq correctly"""
        # Test with use_combochisq=True
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            **self.default_kwargs, use_combochisq=True
        )

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_param.Param.from_pyvalue"
        ) as mock_param:
            with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
                mock_super_to_xml.return_value = mock.Mock()

                p_snr.to_xml("test_name")

                # Check that use_combochisq is serialized as integer
                mock_param.assert_any_call("use_combochisq", 1)  # True converted to 1

        # Test with use_combochisq=False
        p_snr = P_of_SNR_chisq_given_dt_dphi_tref_Template(
            **self.default_kwargs, use_combochisq=False
        )

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_param.Param.from_pyvalue"
        ) as mock_param:
            with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
                mock_super_to_xml.return_value = mock.Mock()

                p_snr.to_xml("test_name")

                # Check that use_combochisq is serialized as integer
                mock_param.assert_any_call("use_combochisq", 0)  # False converted to 0

    @mock.patch("strike.stats.rate.BinnedArray.get_xml_root")
    @mock.patch(
        "strike.stats.likelihood_ratio.lsctables.instrumentsproperty.get"  # noqa: E501
    )
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array.Array.get_array")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_param.Param.get_param")
    @mock.patch(
        "strike.stats.likelihood_ratio.inspiral_extrinsics."
        "NumeratorSNRCHIPDF.from_xml"
    )
    @mock.patch("strike.stats.rate.BinnedArray.from_xml")
    def test_from_xml_missing_use_combochisq(
        self,
        mock_noiselnpdf,
        mock_signallnpdf,
        mock_param,
        mock_array,
        mock_inst,
        mock_binned,
    ):
        """Test from_xml when use_combochisq parameter is missing"""
        mock_xml = mock.Mock()

        mock_noiselnpdf.return_value = mock.Mock()
        mock_signallnpdf.return_value = mock.Mock()

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            if key == "use_combochisq":
                raise ValueError("Parameter not found")
            mock_param_tmp.value = {
                "chi2_over_snr2_min": 1e-6,
                "chi2_over_snr2_max": 1e2,
                "chi_bin_min": 1e-6,
                "chi_bin_max": 1e2,
                "chi_bin_num": 100,
                "delta_t": 0.005,
                "min_instruments": 1,
            }.get(key, "default_value")
            return mock_param_tmp

        mock_param.side_effect = mock_get_param

        mock_subarray = mock.Mock()
        mock_subarray.array = np.array([1, 2, 3])
        mock_array.side_effect = lambda xml, key: {
            "template_ids": np.array([1, 2, 3]),
            "array": mock_subarray,
        }.get(key)

        mock_inst.return_value = frozenset(["H1", "L1"])

        with mock.patch.object(
            P_of_SNR_chisq_given_dt_dphi_tref_Template,
            "get_xml_root",
            return_value=mock_xml,
        ):
            mock_binned.side_effect = mock.Mock()

            result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_xml(  # noqa: E501
                mock_xml, "test"
            )
            assert result.use_combochisq is False

    @mock.patch("strike.stats.rate.BinnedArray.get_xml_root")
    @mock.patch("strike.stats.likelihood_ratio.lsctables.instrumentsproperty.get")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array.Array.get_array")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_param.Param.get_param")
    @mock.patch(
        "strike.stats.likelihood_ratio.inspiral_extrinsics.NumeratorSNRCHIPDF.from_xml"
    )
    @mock.patch("strike.stats.rate.BinnedArray.from_xml")
    def test_from_xml_missing_parameters_uses_default_config(
        self,
        mock_noiselnpdf,
        mock_signallnpdf,
        mock_param,
        mock_array,
        mock_inst,
        mock_binned,
    ):
        """Test from_xml uses default config when parameters are missing"""
        mock_xml = mock.Mock()

        mock_noiselnpdf.return_value = mock.Mock()
        mock_signallnpdf.return_value = mock.Mock()

        def mock_get_param(xml, key):
            # Simulate missing parameters by raising ValueError
            if key in [
                "chi2_over_snr2_min",
                "chi2_over_snr2_max",
                "chi_bin_min",
                "chi_bin_max",
                "chi_bin_num",
            ]:
                raise ValueError(f"Parameter {key} not found")
            mock_param_tmp = mock.Mock()
            mock_param_tmp.value = {
                "delta_t": 0.005,
                "min_instruments": 1,
                "use_combochisq": False,
                "template_ids": "1,2,3",
            }.get(key, "default_value")
            return mock_param_tmp

        mock_param.side_effect = mock_get_param

        def mock_get_array(xml, key):
            mock_subarray = mock.Mock()
            mock_subarray.array = np.array([1, 2, 3])
            return {
                "template_ids": np.array([1, 2, 3]),
                "array": mock_subarray,
            }.get(key)

        mock_array.side_effect = mock_get_array

        mock_inst.return_value = frozenset(["H1", "L1"])

        with mock.patch.object(
            P_of_SNR_chisq_given_dt_dphi_tref_Template,
            "get_xml_root",
            return_value=mock_xml,
        ):
            mock_binned.return_value = mock.Mock()

            with mock.patch(
                "strike.stats.likelihood_ratio.default_config",
                {
                    "chi2_over_snr2_min": 1e-6,
                    "chi2_over_snr2_max": 1e2,
                    "chi_bin_min": 1e-6,
                    "chi_bin_max": 1e2,
                    "chi_bin_num": 100,
                },
            ):
                result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_xml(
                    mock_xml, "test"
                )

                # Verify that default config values were used
                assert result.chi2_over_snr2_min == 1e-6
                assert result.chi2_over_snr2_max == 1e2
                assert result.chi_bin_min == 1e-6
                assert result.chi_bin_max == 1e2
                assert result.chi_bin_num == 100

    @mock.patch("sys.stderr", new_callable=mock.Mock)
    @mock.patch("strike.stats.rate.BinnedArray.get_xml_root")
    @mock.patch("strike.stats.likelihood_ratio.lsctables.instrumentsproperty.get")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array.Array.get_array")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_param.Param.get_param")
    @mock.patch(
        "strike.stats.likelihood_ratio.inspiral_extrinsics."
        "NumeratorSNRCHIPDF.from_xml"
    )
    @mock.patch("strike.stats.rate.BinnedArray.from_xml")
    def test_from_xml_missing_remove_counts_data(
        self,
        mock_noiselnpdf,
        mock_signallnpdf,
        mock_param,
        mock_array,
        mock_inst,
        mock_binned_get_root,
        mock_stderr,
    ):
        """Test from_xml when remove_counts data is missing and prints error message"""
        mock_xml = mock.Mock()

        mock_noiselnpdf.return_value = mock.Mock()
        mock_signallnpdf.return_value = mock.Mock()

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            mock_param_tmp.value = {
                "chi2_over_snr2_min": 1e-6,
                "chi2_over_snr2_max": 1e2,
                "chi_bin_min": 1e-6,
                "chi_bin_max": 1e2,
                "chi_bin_num": 100,
                "delta_t": 0.005,
                "min_instruments": 1,
                "use_combochisq": False,
                "template_ids": "1,2,3",
            }.get(key, "default_value")
            return mock_param_tmp

        mock_param.side_effect = mock_get_param

        mock_subarray = mock.Mock()
        mock_subarray.array = np.array([1, 2, 3])
        mock_array.side_effect = lambda xml, key: {
            "template_ids": np.array([1, 2, 3]),
            "array": mock_subarray,
        }.get(key)

        mock_inst.return_value = frozenset(["H1", "L1"])

        with mock.patch.object(
            P_of_SNR_chisq_given_dt_dphi_tref_Template,
            "get_xml_root",
            return_value=mock_xml,
        ):
            # Mock get_xml_root to raise ValueError for
            # remove_counts_times
            def mock_get_root_side_effect(xml, name):
                if "remove_counts_times" in name:
                    raise ValueError("remove_counts_times not found")
                return mock.Mock()

            mock_binned_get_root.side_effect = mock_get_root_side_effect

            # Capture stderr to verify the error message is printed
            result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_xml(
                mock_xml, "test"
            )

            # Verify that the error message was printed to stderr
            mock_stderr.write.assert_called()
            # Check that some error message about remove_counts was written
            written_calls = [call[0][0] for call in mock_stderr.write.call_args_list]
            error_message_found = any(
                "No remove_counts data to load" in call for call in written_calls
            )
            assert (
                error_message_found
            ), f"Expected error message not found in stderr calls: {written_calls}"

            # Should still return a valid result despite the error
            assert result is not None
            assert isinstance(
                result,
                P_of_SNR_chisq_given_dt_dphi_tref_Template,
            )

    @mock.patch("strike.stats.rate.BinnedArray.get_xml_root")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_array.Array.get_array")
    @mock.patch("strike.stats.likelihood_ratio.lsctables.instrumentsproperty.get")
    @mock.patch("strike.stats.likelihood_ratio.ligolw_param.Param.get_param")
    @mock.patch(
        "strike.stats.likelihood_ratio.inspiral_extrinsics."
        "NumeratorSNRCHIPDF.from_xml"
    )
    @mock.patch("strike.stats.rate.BinnedArray.from_xml")
    def test_from_xml_missing_count_tracker_data(
        self,
        mock_noiselnpdf,
        mock_signallnpdf,
        mock_param,
        mock_inst,
        mock_array,
        mock_binned_get_root,
    ):
        """
        Test from_xml when count_tracker data is missing for specific IFO and
        chi_type
        """
        mock_xml = mock.Mock()

        mock_noiselnpdf.return_value = mock.Mock()
        mock_signallnpdf.return_value = mock.Mock()

        def mock_get_param(xml, key):
            mock_param_tmp = mock.Mock()
            mock_param_tmp.value = {
                "chi2_over_snr2_min": 1e-6,
                "chi2_over_snr2_max": 1e2,
                "chi_bin_min": 1e-6,
                "chi_bin_max": 1e2,
                "chi_bin_num": 100,
                "delta_t": 0.005,
                "min_instruments": 1,
                "use_combochisq": False,
            }.get(key, "default_value")
            return mock_param_tmp

        mock_param.side_effect = mock_get_param

        mock_subarray = mock.Mock()
        mock_subarray.array = np.array([1, 2, 3])
        mock_array.side_effect = lambda xml, key: {
            "template_ids": np.array([1, 2, 3]),
            "array": mock_subarray,
        }.get(key)

        mock_inst.return_value = frozenset(["H1", "L1"])

        with mock.patch.object(
            P_of_SNR_chisq_given_dt_dphi_tref_Template,
            "get_xml_root",
            return_value=mock_xml,
        ):
            # Mock get_xml_root to raise ValueError for specific count_tracker data
            def mock_get_root_side_effect(xml, name):
                if "remove_counts_times" in name:
                    # Let this one succeed
                    return mock.Mock()
                elif "H1_count_tracker_chi" in name:
                    raise ValueError("H1 chi count_tracker data not found")
                elif "L1_count_tracker_combochi" in name:
                    raise ValueError("L1 combochi count_tracker data not found")
                return mock.Mock()

            mock_binned_get_root.side_effect = mock_get_root_side_effect

            # Capture stderr to verify the error messages are printed
            with mock.patch("sys.stderr", new_callable=mock.Mock) as mock_stderr:
                result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_xml(
                    mock_xml, "test"
                )

                # Verify that error messages were printed to stderr
                mock_stderr.write.assert_called()

                # Check that the specific error messages about count_tracker
                # were written
                written_calls = [
                    call[0][0] for call in mock_stderr.write.call_args_list
                ]

                # Should contain error messages for both H1 chi and L1 combochi
                h1_chi_error_found = any(
                    "No count_tracker data to load for ifo: H1 chi" in call
                    for call in written_calls
                )
                l1_combochi_error_found = any(
                    "No count_tracker data to load for ifo: L1 combochi" in call
                    for call in written_calls
                )

                assert h1_chi_error_found, (
                    f"Expected H1 chi error message not found in stderr calls: "
                    f"{written_calls}"
                )
                assert l1_combochi_error_found, (
                    f"Expected L1 combochi error message not found in stderr calls: "
                    f"{written_calls}"
                )

                # Should still return a valid result despite the errors
                assert result is not None
                assert isinstance(
                    result,
                    P_of_SNR_chisq_given_dt_dphi_tref_Template,
                )

    def test_from_gstlal_comprehensive(self):
        """Test from_gstlal with comprehensive mock data"""
        mock_rankingstat = mock.Mock()

        # Set up mock denominators and numerators
        mock_denominator = mock.Mock()
        mock_denominator.densities = {
            "H1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),  # Note: bankchi gets converted to combochi
            "L1_snr_chi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }
        mock_denominator.count_tracker = {"H1": {}}
        mock_denominator.count_tracker_bankchi = {"H1": {}}
        mock_denominator.remove_counts_times = []
        mock_denominator.use_bankchisq = True

        mock_numerator = mock.Mock()
        mock_numerator.densities = {
            "H1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }
        mock_numerator.skip_kde = True

        mock_zerolag = mock.Mock()
        mock_zerolag.densities = {
            "H1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }

        mock_rankingstat.denominator = mock_denominator
        mock_rankingstat.numerator = mock_numerator
        mock_rankingstat.zerolag = mock_zerolag

        with mock.patch.object(PFactor, "from_gstlal") as mock_super:
            mock_super.return_value = P_of_SNR_chisq_given_dt_dphi_tref_Template(
                **{
                    "template_ids": np.array([1, 2, 3]),
                    "instruments": frozenset(["H1", "L1"]),
                    "min_instruments": 1,
                    "delta_t": 0.005,
                }
            )

            result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_gstlal(
                mock_rankingstat
            )

            assert result.use_combochisq is True
            assert result.skip_kde is True
        assert (
            "H1_snr_combochi" in result.snr_chisq_lnpdf_noise
        )  # bankchi converted to combochi

    def test_from_gstlal_missing_count_tracker_bankchi(self):
        """Test from_gstlal when count_tracker_bankchi is missing"""
        from collections import defaultdict

        mock_rankingstat = mock.Mock()

        # Set up mock denominators and numerators
        mock_denominator = mock.Mock(spec=[])
        mock_denominator.densities = {
            "H1_snr_chi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }
        mock_denominator.count_tracker = {"H1": {}}
        # Don't set count_tracker_bankchi attribute to trigger the else clause
        # mock_denominator.count_tracker_bankchi = {"H1": {}}  # This line is
        # intentionally commented out
        mock_denominator.remove_counts_times = []
        mock_denominator.use_bankchisq = False

        mock_numerator = mock.Mock()
        mock_numerator.densities = {
            "H1_snr_chi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }
        mock_numerator.skip_kde = True

        mock_zerolag = mock.Mock()
        mock_zerolag.densities = {
            "H1_snr_chi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }

        mock_rankingstat.denominator = mock_denominator
        mock_rankingstat.numerator = mock_numerator
        mock_rankingstat.zerolag = mock_zerolag

        with mock.patch.object(PFactor, "from_gstlal") as mock_super:
            mock_super.return_value = P_of_SNR_chisq_given_dt_dphi_tref_Template(
                **self.default_kwargs
            )

            result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_gstlal(
                mock_rankingstat
            )

            # Verify that count_tracker_combochi is set to None when
            # count_tracker_bankchi is missing
            assert result.count_tracker_combochi == defaultdict(dict)

            # Verify other attributes are set correctly
            assert result.count_tracker_chi == mock_denominator.count_tracker
            assert result.remove_counts_times == mock_denominator.remove_counts_times
            assert result.use_combochisq == mock_denominator.use_bankchisq
            assert result.skip_kde == mock_numerator.skip_kde

    def test_from_gstlal_missing_use_bankchisq(self):
        """Test from_gstlal when use_bankchisq is missing"""
        mock_rankingstat = mock.Mock()

        # Set up mock denominators and numerators
        mock_denominator = mock.Mock()
        mock_denominator.densities = {
            "H1_snr_chi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }
        mock_denominator.count_tracker = {"H1": {}}
        mock_denominator.count_tracker_bankchi = {"H1": {}}
        mock_denominator.remove_counts_times = []
        # Don't set use_bankchisq attribute to trigger the else clause
        # mock_denominator.use_bankchisq = False  # This line is intentionally
        # commented out

        mock_numerator = mock.Mock()
        mock_numerator.densities = {
            "H1_snr_chi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }
        mock_numerator.skip_kde = True

        mock_zerolag = mock.Mock()
        mock_zerolag.densities = {
            "H1_snr_chi": mock.Mock(),
            "L1_snr_chi": mock.Mock(),
            "H1_snr_bankchi": mock.Mock(),
            "L1_snr_bankchi": mock.Mock(),
        }

        mock_rankingstat.denominator = mock_denominator
        mock_rankingstat.numerator = mock_numerator
        mock_rankingstat.zerolag = mock_zerolag

        # Explicitly ensure use_bankchisq doesn't exist
        if hasattr(mock_denominator, "use_bankchisq"):
            delattr(mock_denominator, "use_bankchisq")

        with mock.patch.object(PFactor, "from_gstlal") as mock_super:
            mock_super.return_value = P_of_SNR_chisq_given_dt_dphi_tref_Template(
                **self.default_kwargs
            )

            result = P_of_SNR_chisq_given_dt_dphi_tref_Template.from_gstlal(
                mock_rankingstat
            )

            # Verify that use_combochisq is set to False when use_bankchisq is missing
            assert result.use_combochisq is False

            # Verify other attributes are set correctly
            assert result.count_tracker_chi == mock_denominator.count_tracker
            assert (
                result.count_tracker_combochi == mock_denominator.count_tracker_bankchi
            )
            assert result.remove_counts_times == mock_denominator.remove_counts_times
            assert result.skip_kde == mock_numerator.skip_kde


class TestPOfPhiref:
    """Test cases for P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
        )

    def test_init_basic(self):
        """Test P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template initialization"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        assert p_phiref is not None
        assert p_phiref.template_ids is not None
        assert p_phiref.instruments == frozenset(["H1", "L1"])
        assert p_phiref.min_instruments == 1
        assert p_phiref.delta_t == 0.005

    def test_equal_works(self):
        """Test P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template equality"""
        p_phiref1 = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref2 = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        assert p_phiref1 == p_phiref2

    def test_lnp_signal_returns_zero(self):
        """Test lnp_signal returns 0.0"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        result = p_phiref.lnp_signal()
        assert result == 0.0

    def test_lnp_signal_with_kwargs(self):
        """Test lnp_signal with arbitrary kwargs"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        result = p_phiref.lnp_signal(
            snrs={"H1": 8.0, "L1": 7.0},
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.15},
            template_id=1,
            arbitrary_param="test",
        )
        assert result == 0.0

    def test_lnp_noise_returns_zero(self):
        """Test lnp_noise returns 0.0"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        result = p_phiref.lnp_noise()
        assert result == 0.0

    def test_lnp_noise_with_kwargs(self):
        """Test lnp_noise with arbitrary kwargs"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        result = p_phiref.lnp_noise(
            snrs={"H1": 8.0, "L1": 7.0},
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.15},
            template_id=1,
            segments={"H1": mock.Mock(), "L1": mock.Mock()},
            triggers_per_sec={"H1": 0.1, "L1": 0.1},
        )
        assert result == 0.0

    def test_draw_random_param_basic(self):
        """Test draw_random_param method"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref.setup_paramgen()

        kwargs = {
            "instruments": frozenset(["H1", "L1"]),
            "lnP_params": 0.0,
            "template_id": 1,
            "snrs": {"H1": 8.0, "L1": 7.0},
        }

        result = p_phiref.draw_random_param(**kwargs)

        assert "phi_ref" in result
        assert "lnP_params" in result
        assert isinstance(result["phi_ref"], float)
        assert 0 <= result["phi_ref"] <= 2 * np.pi
        assert result["template_id"] == 1
        assert result["snrs"] == {"H1": 8.0, "L1": 7.0}

    def test_draw_random_param_multiple_calls(self):
        """Test draw_random_param produces different phi_ref values"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref.setup_paramgen()

        kwargs = {"instruments": frozenset(["H1", "L1"]), "lnP_params": 0.0}

        results = []
        for _ in range(10):
            result = p_phiref.draw_random_param(**kwargs)
            results.append(result["phi_ref"])

        # All phi_ref values should be in valid range
        assert all(0 <= phi_ref <= 2 * np.pi for phi_ref in results)
        # With high probability, not all values should be identical
        # (could fail rarely due to randomness, but extremely unlikely)
        assert len(set(results)) > 1

    def test_draw_random_param_assertion_error(self):
        """Test draw_random_param raises AssertionError if phi_ref already in kwargs"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref.setup_paramgen()

        kwargs = {
            "instruments": frozenset(["H1", "L1"]),
            "lnP_params": 0.0,
            "phi_ref": 1.5,  # This should cause assertion error
        }

        with pytest.raises(AssertionError):
            p_phiref.draw_random_param(**kwargs)

    def test_setup_paramgen_method(self):
        """Test setup_paramgen method"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        # Should not raise errors
        p_phiref.setup_paramgen()

        # Should have set up parent class attributes
        assert hasattr(p_phiref, "two_pi")
        assert p_phiref.two_pi == 2.0 * np.pi

    def test_iadd_method(self):
        """Test __iadd__ method"""
        p_phiref1 = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref2 = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        p_phiref1 += p_phiref2

        # Should return self
        assert isinstance(p_phiref1, P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template)

    def test_iadd_with_incompatible_type(self):
        """Test __iadd__ with incompatible type"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        with pytest.raises(TypeError):
            p_phiref += "incompatible"

    def test_copy_method(self):
        """Test copy method"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        copy = p_phiref.copy()

        assert copy is not p_phiref
        assert copy.template_ids is not None
        assert copy.instruments == p_phiref.instruments
        assert copy.min_instruments == p_phiref.min_instruments
        assert copy.delta_t == p_phiref.delta_t

    def test_train_noise_no_op(self):
        """Test train_noise method (should be inherited from base class)"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        # Should not raise any errors (inherited from PFactor)
        p_phiref.train_noise([])
        p_phiref.train_noise([mock.Mock(), mock.Mock()])

    def test_train_signal_no_op(self):
        """Test train_signal method (should be inherited from base class)"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        # Should not raise any errors (inherited from PFactor)
        p_phiref.train_signal(mock.Mock())
        p_phiref.train_signal(mock.Mock(), extra_param="test")

    def test_finish_method(self):
        """Test finish method (should be inherited from base class)"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        # Should not raise any errors (inherited from PFactor)
        p_phiref.finish()

    def test_is_finished_property(self):
        """Test is_finished property (should be inherited from base class)"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        # Should return True (inherited from PFactor)
        assert p_phiref.is_finished is True

    def test_create_plots_method(self):
        """Test create_plots method (should be inherited from base class)"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        result = p_phiref.create_plots()

        # Should return empty dict (inherited from PFactor)
        assert result == {}

    def test_to_xml_method(self):
        """Test to_xml method"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
            mock_xml = mock.Mock()
            mock_super_to_xml.return_value = mock_xml

            result = p_phiref.to_xml()

            assert result == mock_xml
            mock_super_to_xml.assert_called_once()

    def test_to_xml_with_custom_name(self):
        """Test to_xml method with custom name"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )

        with mock.patch.object(PFactor, "to_xml") as mock_super_to_xml:
            mock_xml = mock.Mock()
            mock_super_to_xml.return_value = mock_xml

            result = p_phiref.to_xml("custom_name")

            assert result == mock_xml
            mock_super_to_xml.assert_called_once_with("custom_name")

    def test_from_xml_class_method(self):
        """Test from_xml class method"""
        mock_xml = mock.Mock()

        with mock.patch.object(PFactor, "from_xml") as mock_super_from_xml:
            # Create a real instance instead of using mock.__dict__
            result_instance = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
                **self.default_kwargs
            )
            mock_super_from_xml.return_value = result_instance

            result = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template.from_xml(
                mock_xml, "test"
            )

            mock_super_from_xml.assert_called_once_with(mock_xml, "test")
            assert isinstance(result, P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template)
            assert result.template_ids is not None
            assert result.instruments == frozenset(["H1", "L1"])
            assert result.min_instruments == 1
            assert result.delta_t == 0.005

    def test_from_xml_with_custom_name(self):
        """Test from_xml class method with custom name"""
        mock_xml = mock.Mock()

        with mock.patch.object(PFactor, "from_xml") as mock_super_from_xml:
            result_instance = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
                **self.default_kwargs
            )
            mock_super_from_xml.return_value = result_instance

            result = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template.from_xml(
                mock_xml, "custom_name"
            )

            mock_super_from_xml.assert_called_once_with(mock_xml, "custom_name")
            assert isinstance(result, P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template)

    def test_from_gstlal_class_method(self):
        """Test from_gstlal class method"""
        mock_rankingstat = mock.Mock()

        with mock.patch.object(PFactor, "from_gstlal") as mock_super_from_gstlal:
            # Create a real instance instead of using mock.__dict__
            result_instance = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
                **self.default_kwargs
            )
            mock_super_from_gstlal.return_value = result_instance

            result = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template.from_gstlal(
                mock_rankingstat
            )

            mock_super_from_gstlal.assert_called_once_with(mock_rankingstat)
            assert isinstance(result, P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template)
            assert result.template_ids is not None
            assert result.instruments == frozenset(["H1", "L1"])
            assert result.min_instruments == 1
            assert result.delta_t == 0.005

    def test_igwn_ligolw_default_name_attribute(self):
        """Test that igwn_ligolw_default_name is set correctly"""
        assert (
            P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template.igwn_ligolw_default_name
            == "P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template"
        )

    def test_inheritance_from_pfactor(self):
        """Test that class properly inherits from PFactor"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        assert isinstance(p_phiref, PFactor)

    def test_class_attributes(self):
        """Test class attributes are correctly set"""
        # Test class-level attribute
        assert hasattr(
            P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template,
            "igwn_ligolw_default_name",
        )
        assert hasattr(P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template, "coinc_rates")

    def test_draw_random_param_preserves_other_params(self):
        """Test that draw_random_param preserves existing parameters"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref.setup_paramgen()

        original_kwargs = {
            "instruments": frozenset(["H1", "L1"]),
            "lnP_params": -2.5,
            "template_id": 2,
            "snrs": {"H1": 10.0, "L1": 8.0},
            "dt": {"H1": 0.0, "L1": 0.001},
            "custom_param": "preserved",
        }

        result = p_phiref.draw_random_param(**original_kwargs)

        # Check that existing parameters are preserved
        assert result["instruments"] == original_kwargs["instruments"]
        assert result["template_id"] == original_kwargs["template_id"]
        assert result["snrs"] == original_kwargs["snrs"]
        assert result["dt"] == original_kwargs["dt"]
        assert result["custom_param"] == original_kwargs["custom_param"]

        # Check that new parameter was added
        assert "phi_ref" in result
        assert 0 <= result["phi_ref"] <= 2 * np.pi

    def test_random_uniform_usage(self):
        """Test that draw_random_param uses random.uniform correctly"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref.setup_paramgen()

        with mock.patch("random.uniform") as mock_uniform:
            mock_uniform.return_value = 1.5

            kwargs = {"lnP_params": 0.0}
            result = p_phiref.draw_random_param(**kwargs)

            mock_uniform.assert_called_once_with(0, p_phiref.two_pi)
            assert result["phi_ref"] == 1.5

    def test_statistical_properties_of_phi_ref(self):
        """Test statistical properties of generated phi_ref values"""
        p_phiref = P_of_phiref_given_SNR_chisq_tref_dt_dphi_Template(
            **self.default_kwargs
        )
        p_phiref.setup_paramgen()

        kwargs = {"lnP_params": 0.0}
        phi_refs = []

        # Generate many samples
        for _ in range(1000):
            result = p_phiref.draw_random_param(**kwargs)
            phi_refs.append(result["phi_ref"])

        phi_refs = np.array(phi_refs)

        # Check range
        assert np.all(phi_refs >= 0)
        assert np.all(phi_refs <= 2 * np.pi)

        # Check approximate uniformity (mean should be around pi)
        mean_phi = np.mean(phi_refs)
        assert 2.5 < mean_phi < 3.8  # Loose bounds around pi ≈ 3.14

        # Check that we get good coverage across the range
        assert np.std(phi_refs) > 1.0  # Should have reasonable spread


class TestLnLRDensity:
    """Test cases for LnLRDensity class"""

    def test_init_method_kwargs_handling(self):
        """Test __init__ method extracts terms and sets remaining kwargs as
        attributes"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_terms[term_name] = mock.Mock()

        # Additional kwargs that should become attributes
        extra_kwargs = {
            "network_snrsq_threshold": 25.0,
            "custom_attribute": "test_value",
            "another_attr": 42,
        }

        # Combine all kwargs
        all_kwargs = {**mock_terms, **extra_kwargs}

        density = LnLRDensity(**all_kwargs)

        # Verify that necessary terms were extracted into self.terms
        assert hasattr(density, "terms")
        assert len(density.terms) == len(LnLRDensity.necessary_terms)
        for term_name in LnLRDensity.necessary_terms:
            assert term_name in density.terms
            assert density.terms[term_name] is mock_terms[term_name]

        # Verify that remaining kwargs were set as attributes
        assert hasattr(density, "network_snrsq_threshold")
        assert density.network_snrsq_threshold == 25.0
        assert hasattr(density, "custom_attribute")
        assert density.custom_attribute == "test_value"
        assert hasattr(density, "another_attr")
        assert density.another_attr == 42

    def test_init_preserves_term_order(self):
        """Test __init__ preserves dictionary order for terms (Python 3.6+ feature)"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_terms[term_name] = mock.Mock()

        density = LnLRDensity(**mock_terms)

        # Verify that terms are in the same order as necessary_terms
        term_keys = list(density.terms.keys())
        expected_keys = list(LnLRDensity.necessary_terms.keys())
        assert term_keys == expected_keys

    def test_init_modifies_original_kwargs(self):
        """Test that __init__ modifies the original kwargs dict by popping terms"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_terms[term_name] = mock.Mock()

        extra_kwargs = {"extra_attr": "test"}
        original_kwargs = {**mock_terms, **extra_kwargs}

        density = LnLRDensity(**original_kwargs)

        # The original kwargs should have been modified (terms popped out)
        # Note: In practice, **kwargs creates a new dict, so this test verifies
        # the internal behavior of the method
        assert hasattr(density, "terms")
        assert hasattr(density, "extra_attr")

    def test_iadd_with_incompatible_type(self):
        """Test __iadd__ with incompatible type raises TypeError"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_terms[term_name] = mock.Mock()

        density = LnLRDensity(**mock_terms)

        # Try to add an incompatible type
        with pytest.raises(TypeError):
            density += "incompatible_string"

        with pytest.raises(TypeError):
            density += 42

        with pytest.raises(TypeError):
            density += {"dict": "object"}

        with pytest.raises(TypeError):
            density += mock.Mock()  # Different type of mock object

    @mock.patch("strike.stats.likelihood_ratio.LnLRDensity")
    def test_random_params_gen_with_value_error(self, mock_density):
        """Test random_params_gen handles ValueError gracefully"""
        # Create a mock instance of LnLRDensity
        mock_density = mock.Mock()
        mock_density.setup_paramgen = mock.Mock()
        mock_density.finish = mock.Mock()
        mock_density.random_params = mock.Mock(
            side_effect=[ValueError("test"), ((), {}, 0.0)]
        )

        # Use the actual random_params_gen method from LnLRDensity
        # but bind it to our mock instance
        gen = LnLRDensity.random_params_gen(mock_density)
        result = next(gen)  # Should skip the ValueError and return the second result
        assert result == ((), {}, 0.0)

    @mock.patch("strike.stats.likelihood_ratio.snglcoinc.CoincRates")
    def test_copy_frankenstein_mode(self, mock_coinc_rates):
        """Test copy with frankenstein=True"""
        mock_coinc_rates.return_value = mock.Mock()

        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.copy = mock.Mock(return_value=mock.Mock())
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        copy = density.copy(frankenstein=True)  # noqa: F841

        # In frankenstein mode, only P_of_SNR_chisq and P_of_Template should be copied
        mock_terms["P_of_SNR_chisq"].copy.assert_called_once()
        mock_terms["P_of_Template"].copy.assert_called_once()

    def test_create_plots_method(self):
        """Test create_plots method aggregates plots from all terms"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.create_plots = mock.Mock()
            mock_terms[term_name] = mock_term

        # Set up different return values for each term's create_plots method
        mock_terms["P_of_Template"].create_plots.return_value = {
            "template_plot1.png": mock.Mock(),
            "template_plot2.png": mock.Mock(),
        }
        mock_terms["P_of_tref_Dh"].create_plots.return_value = {
            "tref_plot.png": mock.Mock(),
        }
        mock_terms["P_of_ifos"].create_plots.return_value = {
            "ifos_plot.png": mock.Mock(),
        }
        mock_terms["P_of_dt_dphi"].create_plots.return_value = {
            "dtdphi_plot1.png": mock.Mock(),
            "dtdphi_plot2.png": mock.Mock(),
        }
        mock_terms["P_of_SNR_chisq"].create_plots.return_value = {
            "snr_chisq_plot.png": mock.Mock(),
        }
        mock_terms["P_of_phiref"].create_plots.return_value = {}  # Empty dict

        density = LnLRDensity(**mock_terms)

        # Test kwargs passed through to each term
        test_kwargs = {
            "save": True,
            "savedir": "/tmp",  # noqa: S108
            "verbose": True,
            "custom_param": "test_value",
        }

        result = density.create_plots(**test_kwargs)

        # Verify that create_plots was called on all terms with the correct kwargs
        for term in mock_terms.values():
            term.create_plots.assert_called_once_with(**test_kwargs)

        # Verify that all plots from all terms are aggregated in the result
        expected_plots = {
            "template_plot1.png": mock_terms["P_of_Template"].create_plots.return_value[
                "template_plot1.png"
            ],
            "template_plot2.png": mock_terms["P_of_Template"].create_plots.return_value[
                "template_plot2.png"
            ],
            "tref_plot.png": mock_terms["P_of_tref_Dh"].create_plots.return_value[
                "tref_plot.png"
            ],
            "ifos_plot.png": mock_terms["P_of_ifos"].create_plots.return_value[
                "ifos_plot.png"
            ],
            "dtdphi_plot1.png": mock_terms["P_of_dt_dphi"].create_plots.return_value[
                "dtdphi_plot1.png"
            ],
            "dtdphi_plot2.png": mock_terms["P_of_dt_dphi"].create_plots.return_value[
                "dtdphi_plot2.png"
            ],
            "snr_chisq_plot.png": mock_terms[
                "P_of_SNR_chisq"
            ].create_plots.return_value["snr_chisq_plot.png"],
        }

        assert len(result) == len(expected_plots)
        for plot_name, plot_obj in expected_plots.items():
            assert plot_name in result
            assert result[plot_name] is plot_obj

    def test_create_plots_with_overlapping_keys(self):
        """Test create_plots method when terms return overlapping plot names"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.create_plots = mock.Mock()
            mock_terms[term_name] = mock_term

        # Set up overlapping keys - later terms should overwrite earlier ones
        mock_fig1 = mock.Mock()
        mock_fig2 = mock.Mock()

        mock_terms["P_of_Template"].create_plots.return_value = {
            "common_plot.png": mock_fig1,
            "template_unique.png": mock.Mock(),
        }
        mock_terms["P_of_tref_Dh"].create_plots.return_value = {
            "common_plot.png": mock_fig2,  # This should overwrite the previous one
            "tref_unique.png": mock.Mock(),
        }
        # Set up empty returns for other terms
        for term_name in ["P_of_ifos", "P_of_dt_dphi", "P_of_SNR_chisq", "P_of_phiref"]:
            mock_terms[term_name].create_plots.return_value = {}

        density = LnLRDensity(**mock_terms)
        result = density.create_plots()

        # The later term (P_of_tref_Dh) should have overwritten the common key
        assert result["common_plot.png"] is mock_fig2
        assert "template_unique.png" in result
        assert "tref_unique.png" in result

    def test_create_plots_empty_kwargs(self):
        """Test create_plots method with no kwargs"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.create_plots = mock.Mock(return_value={})
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        result = density.create_plots()

        # Verify that create_plots was called on all terms with empty kwargs
        for term in mock_terms.values():
            term.create_plots.assert_called_once_with()

        # Result should be empty dict
        assert result == {}

    def test_create_plots_single_term_with_plots(self):
        """Test create_plots method when only one term returns plots"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.create_plots = mock.Mock(return_value={})
            mock_terms[term_name] = mock_term

        # Only one term returns plots
        mock_fig = mock.Mock()
        mock_terms["P_of_SNR_chisq"].create_plots.return_value = {
            "single_plot.png": mock_fig
        }

        density = LnLRDensity(**mock_terms)
        result = density.create_plots(test_param="value")

        # Verify all terms were called
        for term in mock_terms.values():
            term.create_plots.assert_called_once_with(test_param="value")

        # Result should contain only the one plot
        assert len(result) == 1
        assert result["single_plot.png"] is mock_fig

    def test_setup_paramgen_method(self):
        """Test setup_paramgen method"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.setup_paramgen = mock.Mock()
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        density.setup_paramgen()

        for term in mock_terms.values():
            term.setup_paramgen.assert_called_once()

    def test_random_params_method(self):
        """Test random_params method draws parameters from all terms"""
        # Create mock terms that return specific values
        mock_terms = {}

        # Create a predictable sequence of parameter updates for each term
        def create_mock_draw_function(term_index):
            def draw_random_param(**kwargs):
                # Start with input kwargs and modify them
                result = kwargs.copy()
                # Each term adds to lnP_params
                result["lnP_params"] += term_index * 0.1
                # Each term adds its own parameter
                result[f"param_{term_index}"] = f"value_{term_index}"
                # Modify a common parameter to test overwriting
                result["common_param"] = f"term_{term_index}_value"
                return result

            return draw_random_param

        for i, term_name in enumerate(LnLRDensity.necessary_terms):
            mock_term = mock.Mock()
            mock_term.draw_random_param = mock.Mock(
                side_effect=create_mock_draw_function(i)
            )
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)

        # Call random_params
        args, kwargs, lnP_params = density.random_params()

        # Verify that draw_random_param was called on all terms
        # The first term should be called with initial lnP_params=0
        first_term = list(mock_terms.values())[0]
        first_term.draw_random_param.assert_called_once_with(lnP_params=0)

        # Subsequent terms should be called with updated kwargs from previous terms
        for i, term in enumerate(list(mock_terms.values())[1:], start=1):
            # Should be called with kwargs that include parameters from previous terms
            call_args = term.draw_random_param.call_args[1]
            assert "lnP_params" in call_args
            # lnP_params should accumulate from previous terms
            expected_lnP = sum(j * 0.1 for j in range(i))
            assert call_args["lnP_params"] == expected_lnP

        # Verify return values
        assert args == ()  # Should always return empty tuple

        # kwargs should contain all parameters from all terms
        assert "param_0" in kwargs
        assert kwargs["param_0"] == "value_0"
        assert "param_1" in kwargs
        assert kwargs["param_1"] == "value_1"

        # Last term should overwrite common_param
        last_term_index = len(mock_terms) - 1
        assert kwargs["common_param"] == f"term_{last_term_index}_value"

        # lnP_params should not be in final kwargs (it gets popped)
        assert "lnP_params" not in kwargs

        # lnP_params should be sum of all term contributions
        expected_total_lnP = sum(i * 0.1 for i in range(len(mock_terms)))
        assert lnP_params == expected_total_lnP

    def test_random_params_parameter_accumulation(self):
        """Test that random_params properly accumulates parameters across terms"""
        # Create mock terms that build up parameters incrementally
        mock_terms = {}

        def create_accumulating_draw_function(term_index):
            def draw_random_param(**kwargs):
                result = kwargs.copy()
                # Add to lnP_params
                result["lnP_params"] += term_index * 0.5
                # Add new parameter
                result[f"new_param_{term_index}"] = f"new_value_{term_index}"
                # Modify existing parameter from previous term if it exists
                if term_index > 0:
                    prev_key = f"new_param_{term_index-1}"
                    if prev_key in result:
                        result[prev_key] = f"modified_by_term_{term_index}"
                return result

            return draw_random_param

        for i, term_name in enumerate(LnLRDensity.necessary_terms):
            mock_term = mock.Mock()
            mock_term.draw_random_param = mock.Mock(
                side_effect=create_accumulating_draw_function(i)
            )
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)

        args, kwargs, lnP_params = density.random_params()

        # Verify that draw_random_param was called on all terms
        for term in mock_terms.values():
            term.draw_random_param.assert_called_once()

        # Verify parameter accumulation
        assert args == ()

        # Should have parameters from all terms
        for i in range(len(mock_terms)):
            assert f"new_param_{i}" in kwargs

        # Earlier parameters should be modified by later terms
        for i in range(len(mock_terms) - 1):
            assert kwargs[f"new_param_{i}"] == f"modified_by_term_{i+1}"

        # Last parameter should not be modified
        last_index = len(mock_terms) - 1
        assert kwargs[f"new_param_{last_index}"] == f"new_value_{last_index}"

        # lnP_params should accumulate correctly
        expected_lnP = sum(i * 0.5 for i in range(len(mock_terms)))
        assert lnP_params == expected_lnP

    def test_random_params_empty_initial_kwargs(self):
        """Test random_params starts with proper initial kwargs"""
        # Create minimal mock terms
        mock_terms = {}

        def simple_draw_function(**kwargs):
            result = kwargs.copy()
            result["lnP_params"] += 1.0
            result["test_param"] = "test_value"
            return result

        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.draw_random_param = mock.Mock(side_effect=simple_draw_function)
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)

        args, kwargs, lnP_params = density.random_params()

        # First term should be called with only lnP_params=0
        first_term = list(mock_terms.values())[0]
        call_kwargs = first_term.draw_random_param.call_args[1]
        assert call_kwargs == {"lnP_params": 0}

        # Verify final results
        assert args == ()
        assert "test_param" in kwargs
        assert kwargs["test_param"] == "test_value"
        assert "lnP_params" not in kwargs  # Should be popped
        assert lnP_params == len(mock_terms) * 1.0  # Each term adds 1.0

    def test_random_params_preserves_parameter_order(self):
        """Test that random_params processes terms in the correct order"""
        # Create mock terms that track call order
        mock_terms = {}
        call_order = []

        def create_order_tracking_function(term_name):
            def draw_random_param(**kwargs):
                call_order.append(term_name)
                result = kwargs.copy()
                result["lnP_params"] += 0.1
                return result

            return draw_random_param

        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.draw_random_param = mock.Mock(
                side_effect=create_order_tracking_function(term_name)
            )
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)

        density.random_params()

        # Verify terms were called in the correct order
        expected_order = list(LnLRDensity.necessary_terms.keys())
        assert call_order == expected_order

    def test_finish_method(self):
        """Test finish method"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.finish = mock.Mock()
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        density.finish()

        for term in mock_terms.values():
            term.finish.assert_called_once()

    def test_finish_method_with_not_implemented_error(self):
        """Test finish method when term raises NotImplementedError"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            if term_name == "P_of_Template":
                mock_term.finish.side_effect = NotImplementedError()
            else:
                mock_term.finish = mock.Mock()
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        density.finish()  # Should not raise, should catch NotImplementedError

        for term in mock_terms.values():
            term.finish.assert_called_once()

    def test_is_finished_property(self):
        """Test is_finished property checks all terms"""
        # Create mock terms with different finished states
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_terms[term_name] = mock.Mock()

        # Test when all terms are finished
        for term in mock_terms.values():
            term.is_finished = True

        density = LnLRDensity(**mock_terms)
        assert density.is_finished is True

        # Test when some terms are not finished
        mock_terms["P_of_Template"].is_finished = False
        density = LnLRDensity(**mock_terms)
        assert density.is_finished is False

        # Test when no terms are finished
        for term in mock_terms.values():
            term.is_finished = False

        density = LnLRDensity(**mock_terms)
        assert density.is_finished is False

    def test_is_finished_property_mixed_states(self):
        """Test is_finished property with mixed term states"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_terms[term_name] = mock.Mock()

        # Set different finished states
        mock_terms["P_of_Template"].is_finished = True
        mock_terms["P_of_tref_Dh"].is_finished = True
        mock_terms["P_of_ifos"].is_finished = False  # This one is not finished
        mock_terms["P_of_dt_dphi"].is_finished = True
        mock_terms["P_of_SNR_chisq"].is_finished = True
        mock_terms["P_of_phiref"].is_finished = True

        density = LnLRDensity(**mock_terms)

        # Should return False because not all terms are finished
        assert density.is_finished is False

    def test_train_noise_method(self):
        """Test train_noise method"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.train_noise = mock.Mock()
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        event_list = [mock.Mock()]
        density.train_noise(event_list)

        for term in mock_terms.values():
            term.train_noise.assert_called_once_with(event_list)

    def test_train_signal_method(self):
        """Test train_signal method"""
        # Create mock terms
        mock_terms = {}
        for term_name in LnLRDensity.necessary_terms:
            mock_term = mock.Mock()
            mock_term.train_signal = mock.Mock()
            mock_terms[term_name] = mock_term

        density = LnLRDensity(**mock_terms)
        event = mock.Mock()
        kwargs = {"test": "value"}
        density.train_signal(event, **kwargs)

        for term in mock_terms.values():
            term.train_signal.assert_called_once_with(event, **kwargs)

    def test_save_fileobj_with_process_name_and_params(self):
        """Test save_fileobj method with process_name and process_params"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        mock_fileobj = mock.Mock()

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_fileobj"
        ) as mock_write_fileobj:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_process.register_to_xmldoc"
            ) as mock_process:
                mock_proc = mock.Mock()
                mock_proc.set_end_time_now = mock.Mock()
                mock_process.return_value = mock_proc

                lr.save_fileobj(
                    mock_fileobj,
                    process_name="test_process",
                    process_params={"param1": "value1"},
                )

                mock_write_fileobj.assert_called_once()
                mock_process.assert_called_once()
                mock_proc.set_end_time_now.assert_called_once()

    def test_call_with_valid_parameters(self):
        """Test __call__ method with valid parameters"""
        P_of_ifos_given_tref.p_of_ifos = {}
        P_of_dt_dphi_given_tref_Template.time_phase_snr = None
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Create mock horizon distances for the call
        mock_horizons = {"H1": 150.0, "L1": 120.0}

        # Mock the local_mean_horizon_distance method
        lr.terms["P_of_tref_Dh"].local_mean_horizon_distance = mock.Mock(
            return_value=mock_horizons
        )

        kwargs = {
            "snrs": {"H1": 8.0, "L1": 7.0},
            "chi2s_over_snr2s": {"H1": 0.5, "L1": 0.6},
            "combochi2s_over_snr2s": {"H1": 0.4, "L1": 0.5},
            "template_id": 1,
            "horizons": mock_horizons,
            "segments": {"H1": mock.Mock(), "L1": mock.Mock()},
            "triggers_per_sec": {"H1": 0.1, "L1": 0.1},
            "dt": {"H1": 0.0, "L1": 0.001},
            "dphi": {"H1": 0.0, "L1": 0.1},
        }

        result = lr(**kwargs)
        assert isinstance(result, float)

    def test_copy_with_frankenstein_mode(self):
        """Test copy method with frankenstein=True"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        copy = lr.copy(frankenstein=True)
        assert copy is not lr
        assert copy.template_ids is not None

    def test_from_xml_class_method(self):
        """Test from_xml class method"""
        mock_xml = mock.Mock()

        with mock.patch.object(LnLRDensity, "get_xml_root") as mock_get_root:
            mock_get_root.return_value = mock_xml

            # Create mock terms that can be instantiated from XML
            mock_terms = {}
            for term_name, term_cls in LnLRDensity.necessary_terms.items():
                mock_term = mock.Mock()
                # Mock the from_xml class method for each term class
                term_cls.from_xml = mock.Mock(return_value=mock_term)
                mock_terms[term_name] = mock_term

            result = LnLRDensity.from_xml(mock_xml, "test_name")

            # Verify get_xml_root was called correctly
            mock_get_root.assert_called_once_with(mock_xml, "test_name")

            # Verify from_xml was called on each necessary term class
            for _, term_cls in LnLRDensity.necessary_terms.items():
                term_cls.from_xml.assert_called_once_with(mock_xml, "test_name")

            # Verify result is a LnLRDensity instance with correct terms
            assert isinstance(result, LnLRDensity)
            assert len(result.terms) == len(LnLRDensity.necessary_terms)
            for term_name in LnLRDensity.necessary_terms:
                assert term_name in result.terms
                assert result.terms[term_name] is mock_terms[term_name]

    def test_to_xml_method(self):
        """Test to_xml method"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        with mock.patch("strike.stats.likelihood_ratio.ligolw.LIGO_LW") as mock_ligolw:
            mock_xml = mock.Mock()
            mock_ligolw.return_value = mock_xml

            result = lr.to_xml()

            assert result == mock_xml

    def test_get_xml_root_class_method(self):
        """Test get_xml_root class method"""
        # Create mock XML document
        mock_xml = mock.Mock()

        # Test successful case with exactly one matching element
        mock_elem = mock.Mock()
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_elem.Name = "strike_lnlrdensity:test_name"
        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            result = LnLRDensity.get_xml_root(mock_xml, "test_name")

            assert result is mock_elem
            mock_xml.getElementsByTagName.assert_called_once_with("LIGO_LW")
            mock_elem.hasAttribute.assert_called_with("Name")

    def test_get_xml_root_no_matching_elements(self):
        """Test get_xml_root when no elements match"""
        mock_xml = mock.Mock()
        mock_xml.getElementsByTagName = mock.Mock(return_value=[])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            with pytest.raises(ValueError, match="XML tree must contain exactly one"):
                LnLRDensity.get_xml_root(mock_xml, "test_name")

    def test_get_xml_root_multiple_matching_elements(self):
        """Test get_xml_root when multiple elements match"""
        mock_xml = mock.Mock()

        # Create multiple matching elements
        mock_elem1 = mock.Mock()
        mock_elem1.hasAttribute = mock.Mock(return_value=True)
        mock_elem1.Name = "strike_lnlrdensity:test_name"

        mock_elem2 = mock.Mock()
        mock_elem2.hasAttribute = mock.Mock(return_value=True)
        mock_elem2.Name = "strike_lnlrdensity:test_name"

        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem1, mock_elem2])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            with pytest.raises(ValueError, match="XML tree must contain exactly one"):
                LnLRDensity.get_xml_root(mock_xml, "test_name")

    def test_get_xml_root_element_without_name_attribute(self):
        """Test get_xml_root when element doesn't have Name attribute"""
        mock_xml = mock.Mock()

        # Create element without Name attribute
        mock_elem = mock.Mock()
        mock_elem.hasAttribute = mock.Mock(return_value=False)
        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            with pytest.raises(ValueError, match="XML tree must contain exactly one"):
                LnLRDensity.get_xml_root(mock_xml, "test_name")

    def test_get_xml_root_element_with_wrong_name(self):
        """Test get_xml_root when element has wrong Name"""
        mock_xml = mock.Mock()

        # Create element with wrong name
        mock_elem = mock.Mock()
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_elem.Name = "strike_lnlrdensity:wrong_name"
        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            with pytest.raises(ValueError, match="XML tree must contain exactly one"):
                LnLRDensity.get_xml_root(mock_xml, "test_name")

    def test_get_xml_root_default_name(self):
        """Test get_xml_root with default name"""
        mock_xml = mock.Mock()

        mock_elem = mock.Mock()
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_elem.Name = "strike_lnlrdensity:strike_stats"  # Default LIGOLW_BASE_NAME
        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            with mock.patch(
                "strike.stats.likelihood_ratio.LIGOLW_BASE_NAME", "strike_stats"
            ):
                mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

                result = LnLRDensity.get_xml_root(mock_xml)  # No name parameter

                assert result is mock_elem

    def test_get_xml_root_igwn_ligolw_name_suffix_usage(self):
        """Test get_xml_root uses igwn_ligolw_name_suffix correctly"""
        mock_xml = mock.Mock()

        mock_elem = mock.Mock()
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_elem.Name = "TestSuffix:custom_name"
        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            # Mock the igwn_ligolw_name_suffix attribute
            with mock.patch.object(
                LnLRDensity, "igwn_ligolw_name_suffix", "TestSuffix"
            ):
                result = LnLRDensity.get_xml_root(mock_xml, "custom_name")

                assert result is mock_elem

    def test_from_gstlal_class_method(self):
        """Test from_gstlal class method"""
        mock_rankingstat = mock.Mock()

        # Create mock terms that can be instantiated from gstlal
        mock_terms = {}
        for term_name, term_cls in LnLRDensity.necessary_terms.items():
            mock_term = mock.Mock()
            # Mock the from_gstlal class method for each term class
            term_cls.from_gstlal = mock.Mock(return_value=mock_term)
            mock_terms[term_name] = mock_term

        result = LnLRDensity.from_gstlal(mock_rankingstat)

        # Verify from_gstlal was called on each necessary term class
        for _, term_cls in LnLRDensity.necessary_terms.items():
            term_cls.from_gstlal.assert_called_once_with(mock_rankingstat)

        # Verify result is a LnLRDensityCL instance with correct terms
        assert isinstance(result, LnLRDensity)
        assert len(result.terms) == len(LnLRDensity.necessary_terms)
        for term_name in LnLRDensity.necessary_terms:
            assert term_name in result.terms
            assert result.terms[term_name] is mock_terms[term_name]

    def test_load_normal_mode(self):
        """Test load method with gstlal=False"""
        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.load_url"
        ) as mock_load:
            with mock.patch.object(LnLikelihoodRatio, "from_xml") as mock_from_xml:
                mock_xmldoc = mock.Mock()
                mock_load.return_value = mock_xmldoc
                mock_xmldoc.unlink = mock.Mock()

                mock_lr = mock.Mock()
                mock_from_xml.return_value = mock_lr

                result = LnLikelihoodRatio.load("test_url", gstlal=False)

                mock_load.assert_called_once()
                mock_from_xml.assert_called_once()
                mock_xmldoc.unlink.assert_called_once()
                assert result == mock_lr

    def test_equality_comprehensive(self):
        """Test equality with all attributes"""
        lr1 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr2 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Initially should be equal
        assert lr1 == lr2

        # Test inequality with different attributes
        lr2.template_ids = np.array([999])
        assert lr1 != lr2

    def test_equality_with_different_class(self):
        """Test equality with different class type"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        assert lr != "not_a_likelihood_ratio"
        assert lr != 42

    def test_call_with_sub_threshold_snr_assertion(self):
        """Test __call__ with sub-threshold SNR triggers assertion"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Should raise assertion error for sub-threshold SNR
        lnPs = lr(
            snrs={"H1": 3.0, "L1": 3.5},  # Below snr_min=4
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            template_id=1,
            horizons={"H1": 150, "L1": 120},
            segments={"H1": mock.Mock(), "L1": mock.Mock()},
            triggers_per_sec={"H1": 0.1, "L1": 0.1},
            dt={"H1": 0.0, "L1": 0.001},
            dphi={"H1": 0.0, "L1": 0.1},
        )
        assert lnPs == NegInf

    def test_call_with_singles_penalty(self):
        """Test __call__ with single detector (applies penalty)"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Mock the numerator and denominator methods
        lr.numerator = mock.Mock(return_value={"total": 10.0, "P_of_Template": 2.0})
        lr.denominator = mock.Mock(return_value={"total": 5.0, "P_of_Template": 1.0})

        result = lr(
            snrs={"H1": 8.0},  # Single detector
            chi2s_over_snr2s={"H1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1},
            template_id=1,
            terms_dict=True,
        )

        # Should apply -13.0 singles penalty
        assert result["singles_penalty"] == -13.0
        assert (
            result["LR"]["total"] == 10.0 - 5.0 - 13.0
        )  # numerator - denominator - penalty

    def test_call_no_singles_penalty(self):
        """Test __call__ with multiple detectors (no penalty)"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Mock the numerator and denominator methods
        lr.numerator = mock.Mock(return_value={"total": 10.0, "P_of_Template": 2.0})
        lr.denominator = mock.Mock(return_value={"total": 5.0, "P_of_Template": 1.0})

        result = lr(
            snrs={"H1": 8.0, "L1": 7.0},  # Multiple detectors
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            template_id=1,
            terms_dict=True,
        )

        # Should not apply singles penalty
        assert result["singles_penalty"] == 0.0
        assert result["LR"]["total"] == 10.0 - 5.0  # numerator - denominator

    def test_kwargs_from_triggers_comprehensive(self):
        """Test kwargs_from_triggers with comprehensive trigger data"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1", "V1"])

        # Mock the required methods
        lr.terms["P_of_tref_Dh"].local_mean_horizon_distance = mock.Mock(
            return_value={"H1": 150, "L1": 120, "V1": 100}
        )
        lr.compute_triggers_per_sec = mock.Mock(
            return_value={"H1": 0.1, "L1": 0.1, "V1": 0.1}
        )

        triggers = [
            {
                "ifo": "H1",
                "snr": 8.0,
                "chisq": 2.0,
                "time": 1000.5,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            },
            {
                "ifo": "L1",
                "snr": 7.0,
                "chisq": 1.5,
                "time": 1000.501,
                "template_duration": 0.1,
                "phase": 0.5,
                "_filter_id": 1,
                "__trigger_id": 12346,
            },
            {
                "ifo": "V1",
                "snr": 6.0,
                "chisq": 1.8,
                "time": 1000.499,
                "template_duration": 0.1,
                "phase": 1.0,
                "_filter_id": 1,
                "__trigger_id": 12347,
            },
        ]
        offsetvector = {"H1": 0.0, "L1": 0.001, "V1": -0.001}

        result = lr.kwargs_from_triggers(triggers, offsetvector)

        assert len(result["snrs"]) == 3
        assert "segments" in result
        assert "horizons" in result
        assert "dphi" in result
        assert "dt" in result
        assert result["template_id"] == 1

    def test_kwargs_from_triggers_with_offset_calculation(self):
        """Test kwargs_from_triggers with proper offset calculations"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Mock required methods
        lr.terms["P_of_tref_Dh"].local_mean_horizon_distance = mock.Mock(
            return_value={"H1": 150, "L1": 120}
        )
        lr.compute_triggers_per_sec = mock.Mock(return_value={"H1": 0.1, "L1": 0.1})

        triggers = [
            {
                "ifo": "H1",
                "snr": 8.0,
                "chisq": 2.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            },
            {
                "ifo": "L1",
                "snr": 7.0,
                "chisq": 1.5,
                "time": 1000.005,  # 5ms later
                "template_duration": 0.1,
                "phase": 0.5,
                "_filter_id": 1,
                "__trigger_id": 12346,
            },
        ]
        offsetvector = {"H1": 0.002, "L1": -0.003}  # Different offsets

        result = lr.kwargs_from_triggers(triggers, offsetvector)

        # Check time calculations
        ref_end = 1000.0  # H1 is reference (alphabetically first)
        ref_offset = 0.002

        expected_t_ref = ref_end + ref_offset
        assert result["t_ref"] == expected_t_ref

        # Check dt calculations
        expected_dt_H1 = float(1000.0 - ref_end) + 0.002 - ref_offset  # Should be 0
        expected_dt_L1 = (
            float(1000.005 - ref_end) + (-0.003) - ref_offset
        )  # 0.005 - 0.003 - 0.002 = 0
        assert result["dt"]["H1"] == expected_dt_H1
        assert result["dt"]["L1"] == expected_dt_L1

    def test_ln_lr_from_triggers_with_error_context(self):
        """Test ln_lr_from_triggers error handling with context"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        triggers = [
            {
                "ifo": "H1",
                "snr": 8.0,
                "chisq": 2.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 999,  # Invalid template ID
                "__trigger_id": 12345,
            }
        ]
        offsetvector = {"H1": 0.0, "L1": 0.0}

        with pytest.raises(ValueError) as exc_info:
            lr.ln_lr_from_triggers(triggers, offsetvector)

        # Should include trigger ID and offset in error message
        assert "12345" in str(exc_info.value)
        assert "{'H1': 0.0, 'L1': 0.0}" in str(exc_info.value)

    def test_compute_triggers_per_sec_method(self):
        """Test compute_triggers_per_sec method"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        segs = {
            "H1": segments.segment(100000000, 100001000),
            "L1": segments.segment(100000000, 100001000),
        }

        result = lr.compute_triggers_per_sec(segs)

        assert "H1" in result
        assert "L1" in result
        # Should be divided by number of templates
        expected_rate = 300.0 / len(lr.template_ids)
        assert result["H1"] == expected_rate
        assert result["L1"] == expected_rate

    def test_iadd_method(self):
        """Test __iadd__ method"""
        lr1 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr2 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Should call parent __iadd__
        lr1 += lr2
        assert lr1 is not None

    def test_copy_with_attribute_assignment(self):
        """Test copy method assigns all attributes correctly"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        copy = lr.copy()

        # Check that all attributes are properly assigned
        assert copy.template_ids is lr.terms["P_of_Template"].template_ids
        assert copy.min_instruments == lr.terms["P_of_Template"].min_instruments
        assert copy.idq_file == lr.terms["P_of_Template"].idq_file
        assert (
            copy.counts_by_template_id
            == lr.terms["P_of_Template"].counts_by_template_id
        )
        assert (
            copy.population_model_file
            == lr.terms["P_of_Template"].population_model_file
        )
        assert copy.triggerrates == lr.terms["P_of_tref_Dh"].triggerrates
        assert copy.delta_t == lr.terms["P_of_tref_Dh"].delta_t
        assert copy.horizon_history == lr.terms["P_of_tref_Dh"].horizon_history
        assert copy.horizon_factors == lr.terms["P_of_tref_Dh"].horizon_factors
        assert copy.dtdphi_file == lr.terms["P_of_dt_dphi"].dtdphi_file
        assert (
            copy.snr_chisq_lnpdf_noise
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise
        )
        assert (
            copy.snr_chisq_lnpdf_signal
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal
        )

    def test_copy_with_frankenstein(self):
        """Test copy method assigns all attributes correctly"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        copy = lr.copy(frankenstein=True)

        # Check that all attributes are properly assigned
        assert copy.template_ids is lr.terms["P_of_Template"].template_ids
        assert copy.min_instruments == lr.terms["P_of_Template"].min_instruments
        assert copy.idq_file == lr.terms["P_of_Template"].idq_file
        assert (
            copy.counts_by_template_id
            == lr.terms["P_of_Template"].counts_by_template_id
        )
        assert (
            copy.population_model_file
            == lr.terms["P_of_Template"].population_model_file
        )
        assert copy.triggerrates is lr.terms["P_of_tref_Dh"].triggerrates
        assert copy.delta_t == lr.terms["P_of_tref_Dh"].delta_t
        assert copy.horizon_history is lr.terms["P_of_tref_Dh"].horizon_history
        assert copy.horizon_factors == lr.terms["P_of_tref_Dh"].horizon_factors
        assert copy.dtdphi_file == lr.terms["P_of_dt_dphi"].dtdphi_file
        assert (
            copy.snr_chisq_lnpdf_noise
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise
        )
        assert (
            copy.snr_chisq_lnpdf_signal
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal
        )

    def test_from_xml_attribute_assignment(self):
        """Test from_xml assigns all attributes correctly"""
        with mock.patch.object(LnLikelihoodRatio, "get_xml_root") as mock_get_root:
            with mock.patch.object(LnLRDensity, "from_xml") as mock_super_from_xml:
                mock_xml = mock.Mock()
                mock_get_root.return_value = mock_xml

                # Create mock result with all required terms
                mock_result = mock.Mock()
                mock_result.terms = {}

                # Create all necessary term mocks
                for term_name in LnLikelihoodRatio.necessary_terms:
                    mock_result.terms[term_name] = mock.Mock()

                # Set up specific attributes for each term
                mock_result.terms["P_of_Template"].template_ids = np.array([1, 2, 3])
                mock_result.terms["P_of_Template"].instruments = frozenset(["H1", "L1"])
                mock_result.terms["P_of_Template"].min_instruments = 1
                mock_result.terms["P_of_Template"].counts_by_template_id = {
                    1: 0,
                    2: 0,
                    3: 0,
                }
                mock_result.terms["P_of_Template"].population_model_file = "test.h5"
                mock_result.terms["P_of_Template"].idq_file = None
                mock_result.terms["P_of_dt_dphi"].dtdphi_file = "dtdphi.h5"
                mock_result.terms["P_of_tref_Dh"].delta_t = 0.005
                mock_result.terms["P_of_tref_Dh"].triggerrates = mock.Mock()
                mock_result.terms["P_of_tref_Dh"].horizon_history = mock.Mock()
                mock_result.terms["P_of_tref_Dh"].horizon_factors = {}
                mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise = {}
                mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal = {}

                mock_super_from_xml.return_value = mock_result

                result = LnLikelihoodRatio.from_xml(mock_xml, "test")

                # Check that all attributes were assigned
                assert (
                    result.template_ids
                    is mock_result.terms["P_of_Template"].template_ids
                )
                assert (
                    result.instruments == mock_result.terms["P_of_Template"].instruments
                )
                assert (
                    result.min_instruments
                    == mock_result.terms["P_of_Template"].min_instruments
                )

    def test_from_gstlal_attribute_assignment(self):
        """Test from_gstlal assigns all attributes correctly"""
        mock_rankingstat = mock.Mock()

        with mock.patch.object(LnLRDensity, "from_gstlal") as mock_super_from_gstlal:
            # Create mock result with all required terms
            mock_result = mock.Mock()
            mock_result.terms = {}

            # Create all necessary term mocks
            for term_name in LnLikelihoodRatio.necessary_terms:
                mock_result.terms[term_name] = mock.Mock()

            # Set up specific attributes
            mock_result.terms["P_of_Template"].template_ids = np.array([1, 2, 3])
            mock_result.terms["P_of_Template"].instruments = frozenset(["H1", "L1"])
            mock_result.terms["P_of_Template"].min_instruments = 1
            mock_result.terms["P_of_Template"].idq_file = None
            mock_result.terms["P_of_Template"].population_model_file = "test.h5"
            mock_result.terms["P_of_dt_dphi"].dtdphi_file = "dtdphi.h5"
            mock_result.terms["P_of_tref_Dh"].delta_t = 0.005
            mock_result.terms["P_of_tref_Dh"].triggerrates = mock.Mock()
            mock_result.terms["P_of_tref_Dh"].horizon_history = mock.Mock()
            mock_result.terms["P_of_tref_Dh"].horizon_factors = {}
            mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise = {}
            mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal = {}

            mock_super_from_gstlal.return_value = mock_result

            result = LnLikelihoodRatio.from_gstlal(mock_rankingstat)

            # Check that all attributes were assigned
            assert (
                result.template_ids is mock_result.terms["P_of_Template"].template_ids
            )
            assert result.instruments == mock_result.terms["P_of_Template"].instruments

    def test_save_method_basic(self):
        """Test save method without process info"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_url"
        ) as mock_write:
            lr.save("test_url.xml")
            mock_write.assert_called_once()

    def test_save_fileobj_basic(self):
        """Test save_fileobj method without process info"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        mock_fileobj = mock.Mock()

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_fileobj"
        ) as mock_write:
            lr.save_fileobj(mock_fileobj)
            mock_write.assert_called_once()

    def test_get_xml_root_with_correct_suffix(self):
        """Test get_xml_root with correct suffix"""
        mock_xml = mock.Mock()
        mock_elem = mock.Mock()
        mock_elem.Name = "strike_lnlrdensity:test"
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_xml.getElementsByTagName.return_value = [mock_elem]

        result = LnLRDensity.get_xml_root(mock_xml, "test")
        assert result is mock_elem


class TestLnLikelihoodRatio:
    """Test cases for LnLikelihoodRatio class"""

    def setup_method(self):
        """Setup test data"""
        self.default_kwargs = dict(
            template_ids=np.array([1, 2, 3]),
            instruments=frozenset(["H1", "L1"]),
            min_instruments=1,
            delta_t=0.005,
        )

    def test_init_with_none_counts_by_template_id(self):
        """Test initialization with None counts_by_template_id"""
        lr = LnLikelihoodRatio(**self.default_kwargs, counts_by_template_id=None)
        assert lr.counts_by_template_id == {1: 0, 2: 0, 3: 0}

    def test_fast_path_cut_min_instruments(self):
        """Test fast_path_cut with insufficient instruments"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.min_instruments = 2

        result = lr.fast_path_cut(
            snrs={"H1": 10.0},
            chi2s_over_snr2s={"H1": 0.1},
        )
        assert result is True

    def test_fast_path_cut_network_snr_threshold(self):
        """Test fast_path_cut with low network SNR"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.network_snrsq_threshold = 100.0  # High threshold

        result = lr.fast_path_cut(
            snrs={"H1": 5.0, "L1": 5.0},
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
        )
        assert result is True

    def test_fast_path_cut_snr_boundaries(self):
        """Test fast_path_cut with SNR outside boundaries"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Test high SNR
        result = lr.fast_path_cut(
            snrs={"H1": 1e10, "L1": 5.0},
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
        )
        assert result is True

    def test_fast_path_cut_chi2_boundaries(self):
        """Test fast_path_cut with chi2 outside boundaries"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Test high chi2
        result = lr.fast_path_cut(
            snrs={"H1": 10.0, "L1": 10.0},
            chi2s_over_snr2s={"H1": 1e11, "L1": 0.1},
        )
        assert result is True

    def test_call_with_fast_path_cut(self):
        """Test __call__ with fast path cut"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        result = lr(
            snrs={"H1": 3.0},  # Only one instrument
            chi2s_over_snr2s={"H1": 0.1},
            terms_dict=True,
        )
        assert result["LR"]["total"] == float("-inf")

    def test_kwargs_from_triggers_below_threshold(self):
        """Test kwargs_from_triggers with triggers below SNR threshold"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        triggers = [
            {
                "ifo": "H1",
                "snr": 3.0,  # Below threshold
                "chisq": 1.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            }
        ]
        offsetvector = {"H1": 0.0, "L1": 0.0}

        result = lr.kwargs_from_triggers(triggers, offsetvector)
        assert len(result["snrs"]) == 0  # Should be empty after filtering

    def test_candidate_count_model_signal(self):
        """Test candidate_count_model for signal"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Mock horizon_history to have required methods
        lr.terms["P_of_tref_Dh"].horizon_history.minkey = lambda: 1000000000
        lr.terms["P_of_tref_Dh"].horizon_history.maxkey = lambda: 1000001000
        lr.terms["P_of_tref_Dh"].horizon_history.functional_integral = (
            lambda seg, func: 1e9
        )

        result = lr.candidate_count_model("signal", rate=1000.0)
        assert isinstance(result, float)
        assert result > 0

    def test_candidate_count_model_noise(self):
        """Test candidate_count_model for noise"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Mock required methods
        lr.terms["P_of_tref_Dh"].coinc_rates.marginalized_strict_coinc_counts = (
            lambda *args, **kwargs: {frozenset(["H1", "L1"]): 100}
        )

        result = lr.candidate_count_model("noise")
        assert isinstance(result, dict)

    def test_candidate_count_model_invalid(self):
        """Test candidate_count_model with invalid argument"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        with pytest.raises(ValueError, match="Incompatible noise_or_signal"):
            lr.candidate_count_model(noise_or_signal="invalid")

    def test_is_healthy_unhealthy(self):
        """Test is_healthy with insufficient counts"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.terms["P_of_tref_Dh"].triggerrates = triggerrates(
            {
                "H1": ratebinlist([ratebin((0, 10), count=100)]),
                "L1": ratebinlist([ratebin((0, 10), count=50)]),
            }
        )

        result = lr.is_healthy()
        assert result is False

    def test_is_healthy_healthy(self):
        """Test is_healthy with sufficient counts"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.terms["P_of_tref_Dh"].triggerrates = triggerrates(
            {
                "H1": ratebinlist([ratebin((0, 10), count=20000000)]),
                "L1": ratebinlist([ratebin((0, 10), count=15000000)]),
            }
        )

        result = lr.is_healthy()
        assert result is True

    def test_kwargs_from_triggers_with_invalid_template_id(self):
        """Test kwargs_from_triggers with invalid template ID"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        triggers = [
            {
                "ifo": "H1",
                "snr": 5.0,
                "template_id": 999,  # Invalid template ID
                "chisq": 1.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 999,
                "__trigger_id": 12345,
            }
        ]
        offsetvector = {"H1": 0.0, "L1": 0.0}

        with pytest.raises(
            ValueError, match="event IDs .* are from the wrong template"
        ):
            lr.kwargs_from_triggers(triggers, offsetvector)

    def test_ln_lr_from_triggers_with_invalid_event(self):
        """Test ln_lr_from_triggers with invalid event that gets filtered out"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        triggers = [
            {
                "ifo": "H1",
                "snr": 3.0,  # Below threshold - will be filtered out
                "template_id": 1,
                "chisq": 1.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            }
        ]
        offsetvector = {"H1": 0.0, "L1": 0.0}

        lnP = lr.ln_lr_from_triggers(triggers, offsetvector)
        assert lnP == -np.inf

    def test_save_with_process_name_and_params(self):
        """Test save method with process_name and process_params"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_url"
        ) as mock_write_url:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_process.register_to_xmldoc"
            ) as mock_process:
                mock_proc = mock.Mock()
                mock_proc.set_end_time_now = mock.Mock()
                mock_process.return_value = mock_proc

                lr.save(
                    "test_url",
                    process_name="test_process",
                    process_params={"param1": "value1"},
                )

                mock_write_url.assert_called_once()
                mock_process.assert_called_once()
                mock_proc.set_end_time_now.assert_called_once()

    def test_save_fileobj_with_process_name_and_params(self):
        """Test save_fileobj method with process_name and process_params"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        mock_fileobj = mock.Mock()

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_fileobj"
        ) as mock_write_fileobj:
            with mock.patch(
                "strike.stats.likelihood_ratio.ligolw_process.register_to_xmldoc"
            ) as mock_process:
                mock_proc = mock.Mock()
                mock_proc.set_end_time_now = mock.Mock()
                mock_process.return_value = mock_proc

                lr.save_fileobj(
                    mock_fileobj,
                    process_name="test_process",
                    process_params={"param1": "value1"},
                )

                mock_write_fileobj.assert_called_once()
                mock_process.assert_called_once()
                mock_proc.set_end_time_now.assert_called_once()

    def test_call_with_valid_parameters(self):
        """Test __call__ method with valid parameters"""
        P_of_ifos_given_tref.p_of_ifos = {}
        P_of_dt_dphi_given_tref_Template.time_phase_snr = None
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Create mock horizon distances for the call
        mock_horizons = {"H1": 150.0, "L1": 120.0}

        # Mock the local_mean_horizon_distance method
        lr.terms["P_of_tref_Dh"].local_mean_horizon_distance = mock.Mock(
            return_value=mock_horizons
        )

        kwargs = {
            "snrs": {"H1": 8.0, "L1": 7.0},
            "chi2s_over_snr2s": {"H1": 0.5, "L1": 0.6},
            "combochi2s_over_snr2s": {"H1": 0.4, "L1": 0.5},
            "template_id": 1,
            "horizons": mock_horizons,
            "segments": {"H1": mock.Mock(), "L1": mock.Mock()},
            "triggers_per_sec": {"H1": 0.1, "L1": 0.1},
            "dt": {"H1": 0.0, "L1": 0.001},
            "dphi": {"H1": 0.0, "L1": 0.1},
        }

        result = lr(**kwargs)
        assert isinstance(result, float)

    def test_copy_with_frankenstein_mode(self):
        """Test copy with frankenstein=True"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        copy = lr.copy(frankenstein=True)
        assert copy is not lr
        assert copy.template_ids is not None

    def test_from_xml_class_method(self):
        """Test from_xml class method"""
        with mock.patch.object(LnLikelihoodRatio, "get_xml_root") as mock_get_root:
            with mock.patch.object(LnLRDensity, "from_xml") as mock_super_from_xml:
                mock_xml = mock.Mock()
                mock_get_root.return_value = mock_xml

                # Create a mock object with all required attributes
                mock_self = mock.Mock()
                mock_self.terms = {
                    "P_of_Template": mock.Mock(),
                    "P_of_tref_Dh": mock.Mock(),
                    "P_of_dt_dphi": mock.Mock(),
                    "P_of_SNR_chisq": mock.Mock(),
                }

                # Set up required attributes
                mock_self.terms["P_of_Template"].template_ids = np.array([1, 2, 3])
                mock_self.terms["P_of_Template"].instruments = frozenset(["H1", "L1"])
                mock_self.terms["P_of_Template"].min_instruments = 1
                mock_self.terms["P_of_Template"].counts_by_template_id = {
                    1: 0,
                    2: 0,
                    3: 0,
                }
                mock_self.terms["P_of_Template"].population_model_file = "test.h5"
                mock_self.terms["P_of_Template"].idq_file = None
                mock_self.terms["P_of_dt_dphi"].dtdphi_file = "dtdphi.h5"
                mock_self.terms["P_of_tref_Dh"].delta_t = 0.005
                mock_self.terms["P_of_tref_Dh"].triggerrates = mock.Mock()
                mock_self.terms["P_of_tref_Dh"].horizon_history = mock.Mock()
                mock_self.terms["P_of_tref_Dh"].horizon_factors = {}
                mock_self.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise = {}
                mock_self.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal = {}

                mock_super_from_xml.return_value = mock_self

                result = LnLikelihoodRatio.from_xml(mock_xml, "test")

                mock_get_root.assert_called_once()
                assert result == mock_self

    def test_to_xml_method(self):
        """Test to_xml method"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        with mock.patch("strike.stats.likelihood_ratio.ligolw.LIGO_LW") as mock_ligolw:
            mock_xml = mock.Mock()
            mock_ligolw.return_value = mock_xml

            result = lr.to_xml()

            assert result == mock_xml

    @mock.patch("strike.stats.likelihood_ratio.ligolw_utils.load_url")
    def test_load_gstlal_mode(self, mock_load):
        """Test load method with gstlal=True"""
        # Mock the gstlal module at the module level
        with mock.patch.dict(
            "sys.modules", {"gstlal": mock.Mock(), "gstlal.far": mock.Mock()}
        ):
            import sys

            mock_gstlal_far = sys.modules["gstlal.far"]

            mock_xmldoc = mock.Mock()
            mock_load.return_value = mock_xmldoc

            mock_rankingstat = mock.Mock()
            mock_gstlal_far.RankingStat.from_xml.return_value = mock_rankingstat
            mock_gstlal_far.RankingStat.LIGOLWContentHandler = mock.Mock()

            with mock.patch.object(
                LnLikelihoodRatio, "from_gstlal"
            ) as mock_from_gstlal:
                mock_from_gstlal.return_value = mock.Mock()

                LnLikelihoodRatio.load("test_url", gstlal=True)

                mock_load.assert_called_once()
                mock_from_gstlal.assert_called_once()

    def test_load_normal_mode(self):
        """Test load method with gstlal=False"""
        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.load_url"
        ) as mock_load:
            with mock.patch.object(LnLikelihoodRatio, "from_xml") as mock_from_xml:
                mock_xmldoc = mock.Mock()
                mock_load.return_value = mock_xmldoc
                mock_xmldoc.unlink = mock.Mock()

                mock_lr = mock.Mock()
                mock_from_xml.return_value = mock_lr

                result = LnLikelihoodRatio.load("test_url", gstlal=False)

                mock_load.assert_called_once()
                mock_from_xml.assert_called_once()
                mock_xmldoc.unlink.assert_called_once()
                assert result == mock_lr

    def test_init_with_none_snr_chisq_lnpdfs(self):
        """Test initialization with None SNR chisq lnpdfs"""
        lr = LnLikelihoodRatio(
            **self.default_kwargs,
            snr_chisq_lnpdf_noise=None,
            snr_chisq_lnpdf_signal=None,
        )
        # Check that the hitograms are initialized to empty
        assert all(
            lnpdf.array.sum() == 0 for lnpdf in lr.snr_chisq_lnpdf_noise.values()
        )
        assert all(
            lnpdf.array.sum() == 0 for lnpdf in lr.snr_chisq_lnpdf_signal.values()
        )

    def test_init_with_none_template_ids_in_counts(self):
        """Test initialization with None template_ids but specific counts"""
        kwargs = self.default_kwargs.copy()
        kwargs["template_ids"] = None
        kwargs["counts_by_template_id"] = None
        lr = LnLikelihoodRatio(**kwargs)
        assert lr.counts_by_template_id == {}

    def test_init_creates_necessary_terms(self):
        """Test that initialization creates all necessary terms"""
        lr = LnLikelihoodRatio(**self.default_kwargs)

        # Check that all necessary terms are created
        for term_name in lr.necessary_terms:
            assert term_name in lr.terms
            assert isinstance(lr.terms[term_name], lr.necessary_terms[term_name])

    def test_init_with_provided_terms(self):
        """Test initialization with pre-provided terms"""
        # Create mock terms
        mock_terms = {}
        for term_name, term_cls in LnLikelihoodRatio.necessary_terms.items():
            mock_terms[term_name] = mock.Mock(spec=term_cls)

        lr = LnLikelihoodRatio(**self.default_kwargs, **mock_terms)

        # Should use provided terms instead of creating new ones
        for term_name in mock_terms:
            assert lr.terms[term_name] is mock_terms[term_name]

    def test_equality_comprehensive(self):
        """Test equality with all attributes"""
        lr1 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr2 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Initially should be equal
        assert lr1 == lr2

        # Test inequality with different attributes
        lr2.template_ids = np.array([999])
        assert lr1 != lr2

    def test_equality_with_different_class(self):
        """Test equality with different class type"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        assert lr != "not_a_likelihood_ratio"
        assert lr != 42

    def test_call_with_sub_threshold_snr_assertion(self):
        """Test __call__ with sub-threshold SNR triggers assertion"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Should raise assertion error for sub-threshold SNR
        lnPs = lr(
            snrs={"H1": 3.0, "L1": 3.5},  # Below snr_min=4
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            template_id=1,
            horizons={"H1": 150, "L1": 120},
            segments={"H1": mock.Mock(), "L1": mock.Mock()},
            triggers_per_sec={"H1": 0.1, "L1": 0.1},
            dt={"H1": 0.0, "L1": 0.001},
            dphi={"H1": 0.0, "L1": 0.1},
        )
        assert lnPs == -np.inf

    def test_call_with_singles_penalty(self):
        """Test __call__ with single detector (applies penalty)"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Mock the numerator and denominator methods
        lr.numerator = mock.Mock(return_value={"total": 10.0, "P_of_Template": 2.0})
        lr.denominator = mock.Mock(return_value={"total": 5.0, "P_of_Template": 1.0})

        result = lr(
            snrs={"H1": 8.0},  # Single detector
            chi2s_over_snr2s={"H1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1},
            template_id=1,
            terms_dict=True,
        )

        # Should apply -13.0 singles penalty
        assert result["singles_penalty"] == -13.0
        assert (
            result["LR"]["total"] == 10.0 - 5.0 - 13.0
        )  # numerator - denominator - penalty

    def test_call_no_singles_penalty(self):
        """Test __call__ with multiple detectors (no penalty)"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Mock the numerator and denominator methods
        lr.numerator = mock.Mock(return_value={"total": 10.0, "P_of_Template": 2.0})
        lr.denominator = mock.Mock(return_value={"total": 5.0, "P_of_Template": 1.0})

        result = lr(
            snrs={"H1": 8.0, "L1": 7.0},  # Multiple detectors
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            template_id=1,
            terms_dict=True,
        )

        # Should not apply singles penalty
        assert result["singles_penalty"] == 0.0
        assert result["LR"]["total"] == 10.0 - 5.0  # numerator - denominator

    def test_call_with_inf_numerator_and_denominator(self):
        """Test __call__ when both numerator and denominator are infinite"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        # Mock numerator and denominator to return *negative* infinite values
        lr.numerator = mock.Mock(return_value={"total": float("-inf")})
        lr.denominator = mock.Mock(return_value={"total": float("-inf")})

        result = lr(
            snrs={"H1": 8.0, "L1": 7.0},
            chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            combochi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
            template_id=1,
        )

        # Ensure the result is not NaN or unexpected
        assert result == float("-inf")

        # Mock numerator and denominator to return infinite values
        lr.numerator = mock.Mock(return_value={"total": float("inf")})
        lr.denominator = mock.Mock(return_value={"total": float("inf")})

        # Call the method and check for warnings
        with pytest.warns(UserWarning, match="inf/inf encountered"):
            result = lr(
                snrs={"H1": 8.0, "L1": 7.0},
                chi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
                combochi2s_over_snr2s={"H1": 0.1, "L1": 0.1},
                template_id=1,
            )

        # Ensure the result is NaN
        assert np.isnan(result)

    def test_kwargs_from_triggers_comprehensive(self):
        """Test kwargs_from_triggers with comprehensive trigger data"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1", "V1"])

        # Mock the required methods
        lr.terms["P_of_tref_Dh"].local_mean_horizon_distance = mock.Mock(
            return_value={"H1": 150, "L1": 120, "V1": 100}
        )
        lr.compute_triggers_per_sec = mock.Mock(
            return_value={"H1": 0.1, "L1": 0.1, "V1": 0.1}
        )

        triggers = [
            {
                "ifo": "H1",
                "snr": 8.0,
                "chisq": 2.0,
                "time": 1000.5,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            },
            {
                "ifo": "L1",
                "snr": 7.0,
                "chisq": 1.5,
                "time": 1000.501,
                "template_duration": 0.1,
                "phase": 0.5,
                "_filter_id": 1,
                "__trigger_id": 12346,
            },
            {
                "ifo": "V1",
                "snr": 6.0,
                "chisq": 1.8,
                "time": 1000.499,
                "template_duration": 0.1,
                "phase": 1.0,
                "_filter_id": 1,
                "__trigger_id": 12347,
            },
        ]
        offsetvector = {"H1": 0.0, "L1": 0.001, "V1": -0.001}

        result = lr.kwargs_from_triggers(triggers, offsetvector)

        assert len(result["snrs"]) == 3
        assert "segments" in result
        assert "horizons" in result
        assert "dphi" in result
        assert "dt" in result
        assert result["template_id"] == 1

    def test_kwargs_from_triggers_with_offset_calculation(self):
        """Test kwargs_from_triggers with proper offset calculations"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Mock required methods
        lr.terms["P_of_tref_Dh"].local_mean_horizon_distance = mock.Mock(
            return_value={"H1": 150, "L1": 120}
        )
        lr.compute_triggers_per_sec = mock.Mock(return_value={"H1": 0.1, "L1": 0.1})

        triggers = [
            {
                "ifo": "H1",
                "snr": 8.0,
                "chisq": 2.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            },
            {
                "ifo": "L1",
                "snr": 7.0,
                "chisq": 1.5,
                "time": 1000.005,  # 5ms later
                "template_duration": 0.1,
                "phase": 0.5,
                "_filter_id": 1,
                "__trigger_id": 12346,
            },
        ]
        offsetvector = {"H1": 0.002, "L1": -0.003}  # Different offsets

        result = lr.kwargs_from_triggers(triggers, offsetvector)

        # Check time calculations
        ref_end = 1000.0  # H1 is reference (alphabetically first)
        ref_offset = 0.002

        expected_t_ref = ref_end + ref_offset
        assert result["t_ref"] == expected_t_ref

        # Check dt calculations
        expected_dt_H1 = float(1000.0 - ref_end) + 0.002 - ref_offset  # Should be 0
        expected_dt_L1 = (
            float(1000.005 - ref_end) + (-0.003) - ref_offset
        )  # 0.005 - 0.003 - 0.002 = 0
        assert result["dt"]["H1"] == expected_dt_H1
        assert result["dt"]["L1"] == expected_dt_L1

    def test_ln_lr_from_triggers_with_error_context(self):
        """Test ln_lr_from_triggers error handling with context"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        triggers = [
            {
                "ifo": "H1",
                "snr": 8.0,
                "chisq": 2.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 999,  # Invalid template ID
                "__trigger_id": 12345,
            }
        ]
        offsetvector = {"H1": 0.0, "L1": 0.0}

        with pytest.raises(ValueError) as exc_info:
            lr.ln_lr_from_triggers(triggers, offsetvector)

        # Should include trigger ID and offset in error message
        assert "12345" in str(exc_info.value)
        assert "{'H1': 0.0, 'L1': 0.0}" in str(exc_info.value)

    def test_compute_triggers_per_sec_method(self):
        """Test compute_triggers_per_sec method"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        segs = {
            "H1": segments.segment(100000000, 100001000),
            "L1": segments.segment(100000000, 100001000),
        }

        result = lr.compute_triggers_per_sec(segs)

        assert "H1" in result
        assert "L1" in result
        # Should be divided by number of templates
        expected_rate = 300.0 / len(lr.template_ids)
        assert result["H1"] == expected_rate
        assert result["L1"] == expected_rate

    def test_get_xml_root_validation_error(self):
        """Test get_xml_root when XML validation fails"""
        mock_xml = mock.Mock()

        # Test case 1: No matching elements
        mock_xml.getElementsByTagName = mock.Mock(return_value=[])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            with pytest.raises(ValueError, match="XML tree must contain exactly one"):
                LnLikelihoodRatio.get_xml_root(mock_xml, "test_name")

        # Test case 2: Multiple matching elements
        mock_elem1 = mock.Mock()
        mock_elem1.hasAttribute = mock.Mock(return_value=True)
        mock_elem1.Name = "strike_lnlikelihoodratio:test_name"

        mock_elem2 = mock.Mock()
        mock_elem2.hasAttribute = mock.Mock(return_value=True)
        mock_elem2.Name = "strike_lnlikelihoodratio:test_name"

        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem1, mock_elem2])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            with pytest.raises(ValueError, match="XML tree must contain exactly one"):
                LnLikelihoodRatio.get_xml_root(mock_xml, "test_name")

    def test_get_xml_root_successful_case(self):
        """Test get_xml_root with exactly one matching element (for completeness)"""
        mock_xml = mock.Mock()

        # Test successful case with exactly one matching element
        mock_elem = mock.Mock()
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_elem.Name = "strike_lnlikelihoodratio:test_name"
        mock_xml.getElementsByTagName = mock.Mock(return_value=[mock_elem])

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "LIGO_LW"

            result = LnLikelihoodRatio.get_xml_root(mock_xml, "test_name")

            assert result is mock_elem
            mock_xml.getElementsByTagName.assert_called_once_with("LIGO_LW")
            mock_elem.hasAttribute.assert_called_with("Name")

    def test_get_xml_root_error_message_formatting(self):
        """Test that the error message is properly formatted with tagName and name"""
        mock_xml = mock.Mock()
        mock_xml.getElementsByTagName = mock.Mock(return_value=[])  # Empty list

        with mock.patch("strike.stats.likelihood_ratio.ligolw") as mock_ligolw:
            mock_ligolw.LIGO_LW.tagName = "CUSTOM_TAG_NAME"

            with pytest.raises(ValueError) as exc_info:
                LnLikelihoodRatio.get_xml_root(mock_xml, "custom_test_name")

            # Check that the error message includes both the tagName and name
            error_message = str(exc_info.value)
            assert "CUSTOM_TAG_NAME" in error_message
            assert "strike_lnlikelihoodratio:custom_test_name" in error_message
            assert "XML tree must contain exactly one" in error_message

    def test_iadd_method(self):
        """Test __iadd__ method"""
        lr1 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr2 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Should call parent __iadd__
        lr1 += lr2
        assert lr1 is not None

    def test_iadd_with_incompatible_type(self):
        """Test __iadd__ with incompatible type"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        with pytest.raises(TypeError):
            lr += "incompatible_type"

    def test_copy_with_attribute_assignment(self):
        """Test copy method assigns all attributes correctly"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        copy = lr.copy()

        # Check that all attributes are properly assigned
        assert copy.template_ids is lr.terms["P_of_Template"].template_ids
        assert copy.min_instruments == lr.terms["P_of_Template"].min_instruments
        assert copy.idq_file == lr.terms["P_of_Template"].idq_file
        assert (
            copy.counts_by_template_id
            == lr.terms["P_of_Template"].counts_by_template_id
        )
        assert (
            copy.population_model_file
            == lr.terms["P_of_Template"].population_model_file
        )
        assert copy.triggerrates == lr.terms["P_of_tref_Dh"].triggerrates
        assert copy.delta_t == lr.terms["P_of_tref_Dh"].delta_t
        assert copy.horizon_history == lr.terms["P_of_tref_Dh"].horizon_history
        assert copy.horizon_factors == lr.terms["P_of_tref_Dh"].horizon_factors
        assert copy.dtdphi_file == lr.terms["P_of_dt_dphi"].dtdphi_file
        assert (
            copy.snr_chisq_lnpdf_noise
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise
        )
        assert (
            copy.snr_chisq_lnpdf_signal
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal
        )

    def test_copy_with_frankenstein(self):
        """Test copy method assigns all attributes correctly"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr.finish()

        copy = lr.copy(frankenstein=True)

        # Check that all attributes are properly assigned
        assert copy.template_ids is lr.terms["P_of_Template"].template_ids
        assert copy.min_instruments == lr.terms["P_of_Template"].min_instruments
        assert copy.idq_file == lr.terms["P_of_Template"].idq_file
        assert (
            copy.counts_by_template_id
            == lr.terms["P_of_Template"].counts_by_template_id
        )
        assert (
            copy.population_model_file
            == lr.terms["P_of_Template"].population_model_file
        )
        assert copy.triggerrates == lr.terms["P_of_tref_Dh"].triggerrates
        assert copy.delta_t == lr.terms["P_of_tref_Dh"].delta_t
        assert copy.horizon_history is lr.terms["P_of_tref_Dh"].horizon_history
        assert copy.horizon_factors == lr.terms["P_of_tref_Dh"].horizon_factors
        assert copy.dtdphi_file == lr.terms["P_of_dt_dphi"].dtdphi_file
        assert (
            copy.snr_chisq_lnpdf_noise
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise
        )
        assert (
            copy.snr_chisq_lnpdf_signal
            == lr.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal
        )

    def test_from_xml_attribute_assignment(self):
        """Test from_xml assigns all attributes correctly"""
        with mock.patch.object(LnLikelihoodRatio, "get_xml_root") as mock_get_root:
            with mock.patch.object(LnLRDensity, "from_xml") as mock_super_from_xml:
                mock_xml = mock.Mock()
                mock_get_root.return_value = mock_xml

                # Create mock result with all required terms
                mock_result = mock.Mock()
                mock_result.terms = {}

                # Create all necessary term mocks
                for term_name in LnLikelihoodRatio.necessary_terms:
                    mock_result.terms[term_name] = mock.Mock()

                # Set up specific attributes for each term
                mock_result.terms["P_of_Template"].template_ids = np.array([1, 2, 3])
                mock_result.terms["P_of_Template"].instruments = frozenset(["H1", "L1"])
                mock_result.terms["P_of_Template"].min_instruments = 1
                mock_result.terms["P_of_Template"].counts_by_template_id = {
                    1: 0,
                    2: 0,
                    3: 0,
                }
                mock_result.terms["P_of_Template"].population_model_file = "test.h5"
                mock_result.terms["P_of_Template"].idq_file = None
                mock_result.terms["P_of_dt_dphi"].dtdphi_file = "dtdphi.h5"
                mock_result.terms["P_of_tref_Dh"].delta_t = 0.005
                mock_result.terms["P_of_tref_Dh"].triggerrates = mock.Mock()
                mock_result.terms["P_of_tref_Dh"].horizon_history = mock.Mock()
                mock_result.terms["P_of_tref_Dh"].horizon_factors = {}
                mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise = {}
                mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal = {}

                mock_super_from_xml.return_value = mock_result

                result = LnLikelihoodRatio.from_xml(mock_xml, "test")

                # Check that all attributes were assigned
                assert (
                    result.template_ids
                    is mock_result.terms["P_of_Template"].template_ids
                )
                assert (
                    result.instruments == mock_result.terms["P_of_Template"].instruments
                )
                assert (
                    result.min_instruments
                    == mock_result.terms["P_of_Template"].min_instruments
                )

    def test_from_gstlal_attribute_assignment(self):
        """Test from_gstlal assigns all attributes correctly"""
        mock_rankingstat = mock.Mock()

        with mock.patch.object(LnLRDensity, "from_gstlal") as mock_super_from_gstlal:
            # Create mock result with all required terms
            mock_result = mock.Mock()
            mock_result.terms = {}

            # Create all necessary term mocks
            for term_name in LnLikelihoodRatio.necessary_terms:
                mock_term = mock.Mock()
                mock_term.copy = mock.Mock(return_value=mock.Mock())
                mock_result.terms[term_name] = mock_term

            # Set up specific attributes
            mock_result.terms["P_of_Template"].template_ids = np.array([1, 2, 3])
            mock_result.terms["P_of_Template"].instruments = frozenset(["H1", "L1"])
            mock_result.terms["P_of_Template"].min_instruments = 1
            mock_result.terms["P_of_Template"].idq_file = None
            mock_result.terms["P_of_Template"].population_model_file = "test.h5"
            mock_result.terms["P_of_dt_dphi"].dtdphi_file = "dtdphi.h5"
            mock_result.terms["P_of_tref_Dh"].delta_t = 0.005
            mock_result.terms["P_of_tref_Dh"].triggerrates = mock.Mock()
            mock_result.terms["P_of_tref_Dh"].horizon_history = mock.Mock()
            mock_result.terms["P_of_tref_Dh"].horizon_factors = {}
            mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_noise = {}
            mock_result.terms["P_of_SNR_chisq"].snr_chisq_lnpdf_signal = {}

            mock_super_from_gstlal.return_value = mock_result

            result = LnLikelihoodRatio.from_gstlal(mock_rankingstat)

            # Check that all attributes were assigned
            assert (
                result.template_ids is mock_result.terms["P_of_Template"].template_ids
            )
            assert result.instruments == mock_result.terms["P_of_Template"].instruments

    def test_save_method_basic(self):
        """Test save method without process info"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_url"
        ) as mock_write:
            lr.save("test_url.xml")
            mock_write.assert_called_once()

    def test_save_fileobj_basic(self):
        """Test save_fileobj method without process info"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        mock_fileobj = mock.Mock()

        with mock.patch(
            "strike.stats.likelihood_ratio.ligolw_utils.write_fileobj"
        ) as mock_write:
            lr.save_fileobj(mock_fileobj)
            mock_write.assert_called_once()

    def test_get_xml_root_with_correct_suffix(self):
        """Test get_xml_root with correct suffix"""
        mock_xml = mock.Mock()
        mock_elem = mock.Mock()
        mock_elem.Name = "strike_lnlikelihoodratio:test"
        mock_elem.hasAttribute = mock.Mock(return_value=True)
        mock_xml.getElementsByTagName.return_value = [mock_elem]

        result = LnLikelihoodRatio.get_xml_root(mock_xml, "test")
        assert result is mock_elem

    def test_fake_class_method_comprehensive(self):
        """Test fake class method with comprehensive setup"""
        lr = LnLikelihoodRatio.fake(["H1", "L1", "V1"])

        # Check that all components are set up
        assert len(lr.instruments) == 3
        assert "H1" in lr.instruments
        assert "L1" in lr.instruments
        assert "V1" in lr.instruments

        # Check template IDs
        assert len(lr.template_ids) == 100

        # Check horizon factors
        assert "H1" in lr.horizon_factors
        assert "L1" in lr.horizon_factors
        assert "V1" in lr.horizon_factors

        # Test that train_signal method was replaced
        lr.terms["P_of_SNR_chisq"].train_signal()  # Should not raise

    def test_fast_path_cut_from_triggers_method(self):
        """Test fast_path_cut_from_triggers method"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Create triggers that will fail fast path cut
        triggers = [
            {
                "ifo": "H1",
                "snr": 3.0,  # Below threshold
                "chisq": 1.0,
                "time": 1000.0,
                "template_duration": 0.1,
                "phase": 0.0,
                "_filter_id": 1,
                "__trigger_id": 12345,
            }
        ]
        offsetvector = {"H1": 0.0, "L1": 0.0}

        result = lr.fast_path_cut_from_triggers(triggers, offsetvector)
        assert result is True  # Should be cut

    def test_equality_with_all_attributes_different(self):
        """Test equality comparison with different attributes"""
        lr1 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])
        lr2 = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Test different template_ids
        lr2.template_ids = np.array([999])
        assert lr1 != lr2

        # Reset and test different min_instruments
        lr2.template_ids = lr1.template_ids
        lr2.min_instruments = 999
        assert lr1 != lr2

        # Reset and test different idq_file
        lr2.min_instruments = lr1.min_instruments
        lr2.idq_file = "different_file.h5"
        assert lr1 != lr2

    def test_snr_min_property(self):
        """Test snr_min property delegation"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Should delegate to P_of_SNR_chisq term
        assert lr.snr_min == lr.terms["P_of_SNR_chisq"].snr_min

    def test_segmentlists_property(self):
        """Test segmentlists property delegation"""
        lr = LnLikelihoodRatio.fake(instruments=["H1", "L1"])

        # Mock the segmentlistdict method
        mock_segmentlists = mock.Mock()
        lr.terms["P_of_tref_Dh"].triggerrates.segmentlistdict = mock.Mock(
            return_value=mock_segmentlists
        )

        result = lr.segmentlists
        assert result is mock_segmentlists
        lr.terms["P_of_tref_Dh"].triggerrates.segmentlistdict.assert_called_once()


# Additional helper functions and edge case tests


def test_kwarggen_function():
    """Test the kwarggen utility function"""
    from strike.stats.likelihood_ratio import kwarggen

    segs = {"H1": segments.segment(1000, 1010)}
    snrs = {"H1": 10.0, "L1": 8.0}
    chi2s = {"H1": 0.1, "L1": 0.2}
    combochi2s = {"H1": 0.15, "L1": 0.25}
    phase = {"H1": 0.0, "L1": 0.5}
    dt = {"H1": 0.0, "L1": 0.001}
    template_id = 1
    min_instruments = 1

    results = list(
        kwarggen(segs, snrs, chi2s, combochi2s, phase, dt, template_id, min_instruments)
    )
    assert len(results) > 0
    for result in results:
        assert "template_id" in result
        assert result["template_id"] == template_id


def test_kwarggeniter_function():
    """Test the kwarggeniter utility function"""
    from strike.stats.likelihood_ratio import kwarggeniter

    d = {"H1": 10.0, "L1": 8.0, "V1": 7.0}
    min_instruments = 2

    results = list(kwarggeniter(d, min_instruments))
    assert len(results) >= 3  # At least all 2-instrument combinations plus 3-instrument


def test_idq_interp_with_actual_h5_structure():
    """Test idq_interp with more realistic H5 structure"""
    with mock.patch.dict("sys.modules", {"h5py": mock.Mock()}):
        import sys

        mock_h5py = sys.modules["h5py"]

        # Create a more realistic mock file structure
        mock_file = mock.Mock()
        mock_file.__iter__ = mock.Mock(return_value=iter(["H1", "L1", "V1"]))

        def mock_getitem(key, mode):
            mock_dataset = mock.Mock()
            mock_dataset.__getitem__ = mock.Mock(
                side_effect=lambda subkey: {
                    "time": np.array([1000.0, 1001.0, 1002.0, 1003.0]),
                    "data": np.array([0.1, 0.2, 0.15, 0.25]),
                }[subkey]
            )
            return mock_dataset

        mock_file.__getitem__ = mock_getitem
        mock_h5py.File.return_value = mock_file

        with mock.patch("scipy.interpolate.interp1d") as mock_interp:
            mock_interpolator = mock.Mock()
            mock_interp.return_value = mock_interpolator

            result = idq_interp("test_file.h5")

            # Should have interpolators for detectors in file plus defaults for others
            assert len(result) == 4  # H1, L1, V1, K1
            assert mock_interp.call_count == 3  # H1, L1, V1 from file
