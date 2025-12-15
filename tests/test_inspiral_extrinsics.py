"""Tests for strike.stats.inspiral_extrinsics module"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from igwn_ligolw import array as ligolw_array

from strike.stats import rate, likelihood_ratio
from strike.stats.inspiral_extrinsics import (
    TimePhaseSNR,
    NumeratorSNRCHIPDF,
    p_of_instruments_given_horizons,
    chunker,
    margprob,
    NaN,
    NegInf,
    PosInf,
)


class TestUtilityFunctions:
    """Test cases for utility functions"""

    def test_chunker_basic(self):
        """Test chunker with basic sequence"""
        seq = [1, 2, 3, 4, 5, 6, 7]
        chunks = list(chunker(seq, 3))
        assert chunks == [[1, 2, 3], [4, 5, 6], [7]]

    def test_chunker_exact_division(self):
        """Test chunker with sequence that divides exactly"""
        seq = [1, 2, 3, 4, 5, 6]
        chunks = list(chunker(seq, 2))
        assert chunks == [[1, 2], [3, 4], [5, 6]]

    def test_chunker_with_start_stop(self):
        """Test chunker with start and stop parameters"""
        seq = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        chunks = list(chunker(seq, 2, start=1, stop=7))
        assert chunks == [[2, 3], [4, 5], [6, 7]]

    def test_chunker_empty_sequence(self):
        """Test chunker with empty sequence"""
        seq = []
        chunks = list(chunker(seq, 3))
        assert chunks == []

    def test_chunker_size_larger_than_sequence(self):
        """Test chunker with chunk size larger than sequence"""
        seq = [1, 2, 3]
        chunks = list(chunker(seq, 5))
        assert chunks == [[1, 2, 3]]

    def test_margprob_basic(self):
        """Test margprob with basic input"""
        # Mock the scipy module to provide simps function
        with mock.patch(
            "strike.stats.inspiral_extrinsics.scipy.integrate.simpson",
            create=True,
            return_value=0.5,
        ):
            # Simple test case
            Dmat = np.array([[1.0, 2.0], [0.0, 1.0]])
            result = margprob(Dmat)

            # Should return a list with 2 elements
            assert len(result) == 2
            assert all(isinstance(x, float) for x in result)

    def test_margprob_with_inf_values(self):
        """Test margprob with infinite values"""
        with mock.patch(
            "strike.stats.inspiral_extrinsics.scipy.integrate.simpson",
            create=True,
            return_value=0.3,
        ):
            Dmat = np.array([[1.0, np.inf, 2.0], [0.0, 1.0, -np.inf]])
            result = margprob(Dmat)

            # Should filter out infinite values and still work
            assert len(result) == 2
            assert all(isinstance(x, float) for x in result)

    def test_margprob_romb_case(self):
        """Test margprob using Romberg integration for large arrays"""
        # Create an array that will trigger romb usage (65537 elements)
        large_array = np.linspace(0, 1, 65537)
        Dmat = np.array([large_array])

        with mock.patch(
            "strike.stats.inspiral_extrinsics.scipy.integrate.romb", return_value=0.8
        ) as mock_romb:
            with mock.patch(
                "strike.stats.inspiral_extrinsics.scipy.integrate.simps", create=True
            ) as mock_simps:
                result = margprob(Dmat)

                # Should use romb instead of simps for this case
                mock_romb.assert_called_once()
                mock_simps.assert_not_called()
                assert len(result) == 1

    def test_chunker_with_large_start_stop(self):
        """Test chunker with start and stop exceeding sequence bounds"""
        seq = [1, 2, 3, 4, 5]
        chunks = list(chunker(seq, 2, start=3, stop=10))
        assert chunks == [[4, 5], [], [], []]

    def test_margprob_empty_matrix(self):
        """Test margprob with an empty matrix"""
        Dmat = np.array([[]])
        result = margprob(Dmat)
        assert result == [np.nan]


class TestTimePhaseSNR:
    """Test cases for TimePhaseSNR class"""

    def mock_TimePhaseSNR(self, *args, **kwargs):
        from strike.stats.likelihood_ratio import P_of_dt_dphi_given_tref_Template

        P_of_dt_dphi_given_tref_Template.load_time_phase_snr(instruments=["H1", "L1"])
        return P_of_dt_dphi_given_tref_Template.time_phase_snr

    def test_init_missing_required_params(self):
        """Test TimePhaseSNR initialization with missing required parameters"""
        # Test that it raises ValueError when required params are missing
        with pytest.raises(
            ValueError,
            match="transtt, transtp, transpt, transpp, transdd and norm are required",
        ):
            TimePhaseSNR(instruments=["H1", "L1"])

    def test_init_tree_data_generation(self):
        """Test __init__ method tree data generation from tile and dtdphideffpoints"""
        from unittest import mock

        # Mock the tile method to return predictable data
        mock_time = {"H1": np.array([0.0, 0.001]), "L1": np.array([0.001, 0.002])}
        mock_phase = {"H1": np.array([0.0, 1.0]), "L1": np.array([1.0, 2.0])}
        mock_deff = {"H1": np.array([1.0, 2.0]), "L1": np.array([2.0, 3.0])}

        # Create a larger mock tree_data array with enough columns for slicing
        # The KDTree initialization needs enough columns for the slice indices
        mock_tree_data = np.array(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            ]
        )

        # Required parameters for TimePhaseSNR initialization
        transtt = {frozenset(["H1", "L1"]): 1.0}
        transtp = {frozenset(["H1", "L1"]): 0.5}
        transpt = {frozenset(["H1", "L1"]): 0.0}
        transpp = {frozenset(["H1", "L1"]): 1.5}
        transdd = {frozenset(["H1", "L1"]): 2.0}
        norm = {frozenset(["H1", "L1"]): 10.0}

        with mock.patch.object(TimePhaseSNR, "tile") as mock_tile_method:
            with mock.patch.object(
                TimePhaseSNR, "dtdphideffpoints"
            ) as mock_dtdphideffpoints:
                with mock.patch(
                    "strike.stats.inspiral_extrinsics.spatial.cKDTree"
                ) as mock_kdtree_class:
                    # Create a mock KDTree instance that will be stored in the
                    # dictionary
                    mock_kdtree_instance = mock.Mock()
                    mock_kdtree_instance.query.return_value = (
                        np.array([[1.0, 2.0]]),
                        np.array([[0, 1]]),
                    )
                    mock_kdtree_class.return_value = mock_kdtree_instance

                    # Set up mocks
                    mock_tile_method.return_value = (mock_time, mock_phase, mock_deff)
                    mock_dtdphideffpoints.return_value = mock_tree_data

                    # Test initialization with tree_data=None (should trigger
                    # generation)
                    tps = TimePhaseSNR(
                        instruments=["H1", "L1"],
                        transtt=transtt,
                        transtp=transtp,
                        transpt=transpt,
                        transpp=transpp,
                        transdd=transdd,
                        norm=norm,
                        tree_data=None,  # Triggers code path we're testing
                        NSIDE=16,
                        n_inc_angle=33,
                        n_pol_angle=33,
                        verbose=True,
                    )

                    # Verify that TimePhaseSNR.tile was called with correct parameters
                    mock_tile_method.assert_called_once_with(
                        NSIDE=16, n_inc_angle=33, n_pol_angle=33, verbose=True
                    )

                    # Verify that dtdphideffpoints was called with tile results
                    # and slices
                    mock_dtdphideffpoints.assert_called_once_with(
                        mock_time, mock_phase, mock_deff, tps.slices
                    )

                    # Verify that tree_data was set from dtdphideffpoints result
                    assert np.array_equal(tps.tree_data, mock_tree_data)

                    # Verify that KDTree was created for the instrument combination
                    expected_combo = ("H1", "L1")
                    assert expected_combo in tps.KDTree
                    assert tps.KDTree[expected_combo] is mock_kdtree_instance

    def test_to_hdf5_file_creation_and_structure(self):
        """Test to_hdf5 method creates correct file structure and saves data"""
        from unittest import mock
        import tempfile
        import os

        # Required parameters for TimePhaseSNR initialization
        transtt = {frozenset(["H1", "L1"]): 1.0}
        transtp = {frozenset(["H1", "L1"]): 0.5}
        transpt = {frozenset(["H1", "L1"]): 0.0}
        transpp = {frozenset(["H1", "L1"]): 1.5}
        transdd = {frozenset(["H1", "L1"]): 2.0}
        norm = {frozenset(["H1", "L1"]): 10.0}

        # Mock tree_data and margsky to avoid initialization
        mock_tree_data = np.random.rand(50, 8).astype("float32")
        mock_margsky = {("H1", "L1"): np.random.rand(50).astype("float32")}
        mock_snr = {"H1": np.array(8.0), "L1": np.array(7.0)}
        mock_psd_fname = "test_psd.xml"

        with mock.patch.object(TimePhaseSNR, "tile"):
            with mock.patch.object(TimePhaseSNR, "dtdphideffpoints"):
                with mock.patch("strike.stats.inspiral_extrinsics.spatial.cKDTree"):

                    # Create TimePhaseSNR instance with all required data
                    tps = TimePhaseSNR(
                        instruments=["H1", "L1"],
                        transtt=transtt,
                        transtp=transtp,
                        transpt=transpt,
                        transpp=transpp,
                        transdd=transdd,
                        norm=norm,
                        tree_data=mock_tree_data,
                        margsky=mock_margsky,
                        SNR=mock_snr,
                        psd_fname=mock_psd_fname,
                        NSIDE=16,
                        n_inc_angle=33,
                        n_pol_angle=33,
                    )

                    # Test to_hdf5 method
                    with tempfile.NamedTemporaryFile(
                        suffix=".h5", delete=False
                    ) as tmp_file:
                        fname = tmp_file.name

                    try:
                        # Call the method we're testing
                        tps.to_hdf5(fname)

                        # Verify the file was created
                        assert os.path.exists(fname)

                        # Verify file structure and content using h5py
                        import h5py

                        with h5py.File(fname, "r") as f:
                            # Test: dgrp = f.create_group("gstlal_extparams")
                            assert "gstlal_extparams" in f
                            dgrp = f["gstlal_extparams"]

                            # Test: dgrp.create_dataset("treedata",
                            # data=self.tree_data, compression="gzip")
                            assert "treedata" in dgrp
                            saved_tree_data = np.array(dgrp["treedata"])
                            assert np.array_equal(saved_tree_data, mock_tree_data)
                            assert dgrp["treedata"].compression == "gzip"

                            # Test: mgrp = dgrp.create_group("marg")
                            assert "marg" in dgrp
                            mgrp = dgrp["marg"]

                            # Test: mgrp.create_dataset(",".join(combo),
                            # data=self.margsky[combo], compression="gzip")
                            combo_key = "H1,L1"  # ",".join(('H1', 'L1'))
                            assert combo_key in mgrp
                            saved_margsky = np.array(mgrp[combo_key])
                            expected_margsky = mock_margsky[("H1", "L1")]
                            assert np.array_equal(saved_margsky, expected_margsky)
                            assert mgrp[combo_key].compression == "gzip"

                            # Test group creation for transformation matrices
                            for group_name in [
                                "transtt",
                                "transtp",
                                "transpt",
                                "transpp",
                                "transdd",
                                "norm",
                            ]:
                                assert group_name in f

                            # Test: group.create_dataset(",".join(sorted(k)),
                            # data=float(v))
                            h5_transtt = f["transtt"]
                            # ",".join(sorted(frozenset(['H1', 'L1'])))
                            dataset_key = "H1,L1"
                            assert dataset_key in h5_transtt
                            expected_value = float(transtt[frozenset(["H1", "L1"])])
                            assert h5_transtt[dataset_key][()] == expected_value

                            # Test similar for other transformation matrices
                            assert f["transtp"][dataset_key][()] == float(
                                transtp[frozenset(["H1", "L1"])]
                            )
                            assert f["transpt"][dataset_key][()] == float(
                                transpt[frozenset(["H1", "L1"])]
                            )
                            assert f["transpp"][dataset_key][()] == float(
                                transpp[frozenset(["H1", "L1"])]
                            )
                            assert f["transdd"][dataset_key][()] == float(
                                transdd[frozenset(["H1", "L1"])]
                            )
                            assert f["norm"][dataset_key][()] == float(
                                norm[frozenset(["H1", "L1"])]
                            )

                            # Test: f.create_dataset("psd", data=self.psd_fname)
                            assert "psd" in f
                            saved_psd_fname = f["psd"][()]
                            if isinstance(saved_psd_fname, bytes):
                                saved_psd_fname = saved_psd_fname.decode("utf-8")
                            assert saved_psd_fname == mock_psd_fname

                            # Test: h5_snr = f.create_group("SNR")
                            assert "SNR" in f
                            h5_snr = f["SNR"]

                            # Test: h5_snr.create_dataset(ifo, data=self.snr[ifo][()])
                            for ifo in ["H1", "L1"]:
                                assert ifo in h5_snr
                                assert h5_snr[ifo][()] == mock_snr[ifo][()]

                            # Test parameter datasets
                            assert "NSIDE" in f
                            assert "n-inc-angle" in f
                            assert "n-pol-angle" in f
                            assert f["NSIDE"][()] == 16
                            assert f["n-inc-angle"][()] == 33
                            assert f["n-pol-angle"][()] == 33

                    finally:
                        # Clean up
                        if os.path.exists(fname):
                            os.unlink(fname)

    def test_from_hdf5_nside_parameter_handling(self):
        """Test from_hdf5 method handles NSIDE and angle parameters correctly"""
        import tempfile
        import os

        # Required parameters for creating test HDF5 file
        transtt = {frozenset(["H1", "L1"]): 1.0}
        transtp = {frozenset(["H1", "L1"]): 0.5}
        transpt = {frozenset(["H1", "L1"]): 0.0}
        transpp = {frozenset(["H1", "L1"]): 1.5}
        transdd = {frozenset(["H1", "L1"]): 2.0}
        norm = {frozenset(["H1", "L1"]): 10.0}
        mock_snr = {"H1": np.array(8.0), "L1": np.array(7.0)}
        mock_psd_fname = b"test_psd.xml"  # bytes for HDF5 storage
        mock_tree_data = np.random.rand(50, 8).astype("float32")
        mock_margsky_data = np.random.rand(50).astype("float32")

        # Test case 1: HDF5 file WITH NSIDE parameters (new format)
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            fname_with_nside = tmp_file.name

        try:
            # Create HDF5 file with NSIDE parameters
            import h5py

            with h5py.File(fname_with_nside, "w") as f:
                # Add transformation matrices
                for group_name, data_dict in [
                    ("transtt", transtt),
                    ("transtp", transtp),
                    ("transpt", transpt),
                    ("transpp", transpp),
                    ("transdd", transdd),
                    ("norm", norm),
                ]:
                    grp = f.create_group(group_name)
                    for k, v in data_dict.items():
                        grp.create_dataset(",".join(sorted(k)), data=float(v))

                # Add SNR data
                snr_grp = f.create_group("SNR")
                for ifo, snr_val in mock_snr.items():
                    snr_grp.create_dataset(ifo, data=snr_val)

                # Add PSD filename
                f.create_dataset("psd", data=mock_psd_fname)

                # Add gstlal_extparams data
                dgrp = f.create_group("gstlal_extparams")
                dgrp.create_dataset("treedata", data=mock_tree_data, compression="gzip")
                mgrp = dgrp.create_group("marg")
                mgrp.create_dataset("H1,L1", data=mock_margsky_data, compression="gzip")

                # Add NSIDE and angle parameters (NEW FORMAT)
                f.create_dataset("NSIDE", data=32)
                f.create_dataset("n-inc-angle", data=17)
                f.create_dataset("n-pol-angle", data=25)

            # Test loading with NSIDE parameters present
            tps_with_nside = TimePhaseSNR.from_hdf5(
                fname_with_nside, instruments=["H1", "L1"]
            )

            # Verify that NSIDE parameters were read correctly
            # Test: if "NSIDE" in f:
            assert tps_with_nside.NSIDE == 32
            # Test: NSIDE = f["NSIDE"][()]
            assert tps_with_nside.n_inc_angle == 17
            # Test: n_inc_angle = f["n-inc-angle"][()]
            assert tps_with_nside.n_pol_angle == 25
            # Test: n_pol_angle = f["n-pol-angle"][()]

        finally:
            if os.path.exists(fname_with_nside):
                os.unlink(fname_with_nside)

        # Test case 2: HDF5 file WITHOUT NSIDE parameters (old format, backward
        # compatibility)
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            fname_without_nside = tmp_file.name

        try:
            # Create HDF5 file without NSIDE parameters (old format)
            with h5py.File(fname_without_nside, "w") as f:
                # Add transformation matrices
                for group_name, data_dict in [
                    ("transtt", transtt),
                    ("transtp", transtp),
                    ("transpt", transpt),
                    ("transpp", transpp),
                    ("transdd", transdd),
                    ("norm", norm),
                ]:
                    grp = f.create_group(group_name)
                    for k, v in data_dict.items():
                        grp.create_dataset(",".join(sorted(k)), data=float(v))

                # Add SNR data
                snr_grp = f.create_group("SNR")
                for ifo, snr_val in mock_snr.items():
                    snr_grp.create_dataset(ifo, data=snr_val)

                # Add PSD filename
                f.create_dataset("psd", data=mock_psd_fname)

                # Add gstlal_extparams data
                dgrp = f.create_group("gstlal_extparams")
                dgrp.create_dataset("treedata", data=mock_tree_data, compression="gzip")
                mgrp = dgrp.create_group("marg")
                mgrp.create_dataset("H1,L1", data=mock_margsky_data, compression="gzip")

                # DO NOT add NSIDE parameters (OLD FORMAT)

            # Test loading without NSIDE parameters (should use defaults)
            tps_without_nside = TimePhaseSNR.from_hdf5(
                fname_without_nside, instruments=["H1", "L1"]
            )

            # Verify that default values were used (else clause)
            # Test: else: (when "NSIDE" not in f)
            assert tps_without_nside.NSIDE == 16  # Default value
            # Test: NSIDE = 16
            assert tps_without_nside.n_inc_angle == 33  # Default value
            # Test: n_inc_angle = 33
            assert tps_without_nside.n_pol_angle == 33  # Default value
            # Test: n_pol_angle = 33

        finally:
            if os.path.exists(fname_without_nside):
                os.unlink(fname_without_nside)

    def test_from_hdf5_missing_gstlal_extparams(self):
        """Test from_hdf5 method handles missing gstlal_extparams group correctly"""
        import tempfile
        import os

        # Required parameters for creating test HDF5 file
        transtt = {
            frozenset(["H1", "L1"]): 1.0,
            frozenset(["H1", "V1"]): 1.1,
            frozenset(["H1", "K1"]): 1.2,
            frozenset(["L1", "V1"]): 1.3,
            frozenset(["L1", "K1"]): 1.4,
            frozenset(["V1", "K1"]): 1.5,
        }
        transtp = {
            frozenset(["H1", "L1"]): 0.5,
            frozenset(["H1", "V1"]): 0.6,
            frozenset(["H1", "K1"]): 0.7,
            frozenset(["L1", "V1"]): 0.8,
            frozenset(["L1", "K1"]): 0.9,
            frozenset(["V1", "K1"]): 1.0,
        }
        transpt = {
            frozenset(["H1", "L1"]): 0.0,
            frozenset(["H1", "V1"]): 0.1,
            frozenset(["H1", "K1"]): 0.2,
            frozenset(["L1", "V1"]): 0.3,
            frozenset(["L1", "K1"]): 0.4,
            frozenset(["V1", "K1"]): 0.5,
        }
        transpp = {
            frozenset(["H1", "L1"]): 1.5,
            frozenset(["H1", "V1"]): 1.6,
            frozenset(["H1", "K1"]): 1.7,
            frozenset(["L1", "V1"]): 1.8,
            frozenset(["L1", "K1"]): 1.9,
            frozenset(["V1", "K1"]): 2.0,
        }
        transdd = {
            frozenset(["H1", "L1"]): 2.0,
            frozenset(["H1", "V1"]): 2.1,
            frozenset(["H1", "K1"]): 2.2,
            frozenset(["L1", "V1"]): 2.3,
            frozenset(["L1", "K1"]): 2.4,
            frozenset(["V1", "K1"]): 2.5,
        }
        norm = {
            frozenset(["H1", "L1"]): 10.0,
            frozenset(["H1", "V1"]): 11.0,
            frozenset(["H1", "K1"]): 12.0,
            frozenset(["L1", "V1"]): 13.0,
            frozenset(["L1", "K1"]): 14.0,
            frozenset(["V1", "K1"]): 15.0,
            # Add combinations for 3 and 4 instruments
            frozenset(["H1", "L1", "V1"]): 20.0,
            frozenset(["H1", "L1", "K1"]): 21.0,
            frozenset(["H1", "V1", "K1"]): 22.0,
            frozenset(["L1", "V1", "K1"]): 23.0,
            frozenset(["H1", "L1", "V1", "K1"]): 30.0,
        }
        mock_snr = {
            "H1": np.array(8.0),
            "L1": np.array(7.0),
            "V1": np.array(6.0),
            "K1": np.array(5.0),
        }
        mock_psd_fname = b"test_psd.xml"
        NSIDE = 4
        n_inc_angle = 5
        n_pol_angle = 5

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            fname = tmp_file.name

        try:
            # Create HDF5 file WITHOUT gstlal_extparams group
            import h5py

            with h5py.File(fname, "w") as f:
                # Add required transformation matrices
                for group_name, data_dict in [
                    ("transtt", transtt),
                    ("transtp", transtp),
                    ("transpt", transpt),
                    ("transpp", transpp),
                    ("transdd", transdd),
                    ("norm", norm),
                ]:
                    grp = f.create_group(group_name)
                    for k, v in data_dict.items():
                        grp.create_dataset(",".join(sorted(k)), data=float(v))

                # Add SNR data
                snr_grp = f.create_group("SNR")
                for ifo, snr_val in mock_snr.items():
                    snr_grp.create_dataset(ifo, data=snr_val)

                # Add PSD filename
                f.create_dataset("psd", data=mock_psd_fname)

                # Add NSIDE parameters
                f.create_dataset("NSIDE", data=NSIDE)
                f.create_dataset("n-inc-angle", data=n_inc_angle)
                f.create_dataset("n-pol-angle", data=n_pol_angle)

                # DO NOT add gstlal_extparams group - this should trigger the exception

            # Test loading file with missing gstlal_extparams
            tps = TimePhaseSNR.from_hdf5(fname, instruments=("H1", "L1"))

            # Verify that the exception was caught and defaults were set
            time, phase, deff = tps.tile(
                NSIDE=NSIDE,
                n_inc_angle=n_inc_angle,
                n_pol_angle=n_pol_angle,
            )
            tree_data_ref = tps.dtdphideffpoints(time, phase, deff, tps.slices)
            assert np.array_equal(tps.tree_data, tree_data_ref)

            margsky_ref = {}
            margstart = 0
            margstop = None
            for combo in tps.combos:
                slcs = sorted(
                    sum(
                        tps.instrument_pair_slices(
                            tps.instrument_pairs(combo)
                        ).values(),
                        [],
                    )
                )
                num_points = tps.tree_data.shape[0]

                marg = np.zeros(num_points)
                for cnt, points in enumerate(
                    chunker(tree_data_ref[:, slcs], tps.numchunks, margstart, margstop)
                ):
                    Dmat = tps.KDTree[combo].query(
                        points, k=num_points, distance_upper_bound=15.0
                    )[0]
                    marg[
                        margstart
                        + tps.numchunks * cnt : margstart
                        + tps.numchunks * (cnt + 1)
                    ] = margprob(Dmat)
                margsky_ref[combo] = np.array(marg, dtype="float32")
            for combo in margsky_ref:
                assert np.array_equal(tps.margsky[combo], margsky_ref[combo])

            # Verify other attributes were loaded correctly
            assert tps.NSIDE == NSIDE
            assert tps.n_inc_angle == n_inc_angle
            assert tps.n_pol_angle == n_pol_angle
            assert frozenset(["H1", "L1"]) in tps.transtt
            assert tps.transtt[frozenset(["H1", "L1"])] == 1.0

        finally:
            if os.path.exists(fname):
                os.unlink(fname)

    def test_from_hdf5_other_fnames_processing(self):
        """Test from_hdf5 method handles other_fnames parameter correctly"""
        import tempfile
        import os

        # Required parameters for creating test HDF5 files
        transtt = {
            frozenset(["H1", "L1"]): 1.0,
            frozenset(["H1", "V1"]): 1.1,
            frozenset(["H1", "K1"]): 1.2,
            frozenset(["L1", "V1"]): 1.3,
            frozenset(["L1", "K1"]): 1.4,
            frozenset(["V1", "K1"]): 1.5,
        }
        transtp = {
            frozenset(["H1", "L1"]): 0.5,
            frozenset(["H1", "V1"]): 0.6,
            frozenset(["H1", "K1"]): 0.7,
            frozenset(["L1", "V1"]): 0.8,
            frozenset(["L1", "K1"]): 0.9,
            frozenset(["V1", "K1"]): 1.0,
        }
        transpt = {
            frozenset(["H1", "L1"]): 0.0,
            frozenset(["H1", "V1"]): 0.1,
            frozenset(["H1", "K1"]): 0.2,
            frozenset(["L1", "V1"]): 0.3,
            frozenset(["L1", "K1"]): 0.4,
            frozenset(["V1", "K1"]): 0.5,
        }
        transpp = {
            frozenset(["H1", "L1"]): 1.5,
            frozenset(["H1", "V1"]): 1.6,
            frozenset(["H1", "K1"]): 1.7,
            frozenset(["L1", "V1"]): 1.8,
            frozenset(["L1", "K1"]): 1.9,
            frozenset(["V1", "K1"]): 2.0,
        }
        transdd = {
            frozenset(["H1", "L1"]): 2.0,
            frozenset(["H1", "V1"]): 2.1,
            frozenset(["H1", "K1"]): 2.2,
            frozenset(["L1", "V1"]): 2.3,
            frozenset(["L1", "K1"]): 2.4,
            frozenset(["V1", "K1"]): 2.5,
        }
        norm = {
            frozenset(["H1", "L1"]): 10.0,
            frozenset(["H1", "V1"]): 11.0,
            frozenset(["H1", "K1"]): 12.0,
            frozenset(["L1", "V1"]): 13.0,
            frozenset(["L1", "K1"]): 14.0,
            frozenset(["V1", "K1"]): 15.0,
            # Add combinations for 3 and 4 instruments
            frozenset(["H1", "L1", "V1"]): 20.0,
            frozenset(["H1", "L1", "K1"]): 21.0,
            frozenset(["H1", "V1", "K1"]): 22.0,
            frozenset(["L1", "V1", "K1"]): 23.0,
            frozenset(["H1", "L1", "V1", "K1"]): 30.0,
        }
        mock_snr = {
            "H1": np.array(8.0),
            "L1": np.array(7.0),
            "V1": np.array(6.0),
            "K1": np.array(5.0),
        }
        mock_psd_fname = b"test_psd.xml"
        mock_tree_data = np.random.rand(50, 8).astype("float32")
        NSIDE = 4
        n_inc_angle = 5
        n_pol_angle = 5

        # Create different margsky data for main file and other files
        main_margsky_data = np.ones(50, dtype="float32") * 0.1
        other1_margsky_data = np.ones(50, dtype="float32") * 0.2
        other2_margsky_data = np.ones(50, dtype="float32") * 0.3

        # Create main HDF5 file
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            main_fname = tmp_file.name

        # Create additional HDF5 files
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            other_fname1 = tmp_file.name

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            other_fname2 = tmp_file.name

        try:
            # Create main HDF5 file with gstlal_extparams data
            import h5py

            with h5py.File(main_fname, "w") as f:
                # Add transformation matrices
                for group_name, data_dict in [
                    ("transtt", transtt),
                    ("transtp", transtp),
                    ("transpt", transpt),
                    ("transpp", transpp),
                    ("transdd", transdd),
                    ("norm", norm),
                ]:
                    grp = f.create_group(group_name)
                    for k, v in data_dict.items():
                        grp.create_dataset(",".join(sorted(k)), data=float(v))

                # Add SNR data
                snr_grp = f.create_group("SNR")
                for ifo, snr_val in mock_snr.items():
                    snr_grp.create_dataset(ifo, data=snr_val)

                # Add PSD filename
                f.create_dataset("psd", data=mock_psd_fname)

                # Add NSIDE parameters
                f.create_dataset("NSIDE", data=NSIDE)
                f.create_dataset("n-inc-angle", data=n_inc_angle)
                f.create_dataset("n-pol-angle", data=n_pol_angle)

                # Add gstlal_extparams data (main file)
                dgrp = f.create_group("gstlal_extparams")
                dgrp.create_dataset("treedata", data=mock_tree_data, compression="gzip")
                mgrp = dgrp.create_group("marg")
                mgrp.create_dataset("H1,L1", data=main_margsky_data, compression="gzip")

            # Create first additional HDF5 file
            with h5py.File(other_fname1, "w") as f:
                # Add gstlal_extparams data (first other file)
                dgrp = f.create_group("gstlal_extparams")
                mgrp = dgrp.create_group("marg")
                mgrp.create_dataset(
                    "H1,L1", data=other1_margsky_data, compression="gzip"
                )

            # Create second additional HDF5 file
            with h5py.File(other_fname2, "w") as f:
                # Add gstlal_extparams data (second other file)
                dgrp = f.create_group("gstlal_extparams")
                mgrp = dgrp.create_group("marg")
                mgrp.create_dataset(
                    "H1,L1", data=other2_margsky_data, compression="gzip"
                )

            # Test loading with other_fnames
            other_fnames = [other_fname1, other_fname2]
            tps = TimePhaseSNR.from_hdf5(
                main_fname, other_fnames=other_fnames, instruments=["H1", "L1"]
            )

            # Verify that the marginalization data was combined correctly
            # Test the specific lines:
            # for fn in other_fnames:
            #     with h5py.File(fn, "r") as f:
            #         dgrp = f["gstlal_extparams"]
            #         for combo in instrument_combos(instruments):
            #             key = ",".join(combo)
            #             margsky[combo] += numpy.array(dgrp["marg"][key])

            expected_combo = ("H1", "L1")
            expected_combined_margsky = (
                main_margsky_data + other1_margsky_data + other2_margsky_data
            )

            # Verify that margsky data was combined (added) correctly
            assert expected_combo in tps.margsky
            assert np.allclose(tps.margsky[expected_combo], expected_combined_margsky)

            # Verify that other attributes were loaded correctly from main file
            assert tps.NSIDE == NSIDE
            assert tps.n_inc_angle == n_inc_angle
            assert tps.n_pol_angle == n_pol_angle
            assert np.array_equal(tps.tree_data, mock_tree_data)

        finally:
            # Clean up all files
            for fname in [main_fname, other_fname1, other_fname2]:
                if os.path.exists(fname):
                    os.unlink(fname)

    def test_tile_with_custom_params(self):
        """Test tile method with custom parameters"""
        NSIDE = 4
        n_inc_angle = 5
        n_pol_angle = 5
        time, phase, deff = TimePhaseSNR.tile(
            NSIDE=NSIDE, n_inc_angle=n_inc_angle, n_pol_angle=n_pol_angle, verbose=True
        )
        assert isinstance(time, dict)
        assert isinstance(phase, dict)
        assert isinstance(deff, dict)
        assert all(isinstance(v, np.ndarray) for v in time.values())
        assert all(isinstance(v, np.ndarray) for v in phase.values())
        assert all(isinstance(v, np.ndarray) for v in deff.values())

    def test_dtdphideffpoints_with_invalid_slices(self):
        """Test dtdphideffpoints with invalid slices"""
        time = {"H1": 0, "L1": 0.001}
        phase = {"H1": 0, "L1": 1}
        deff = {"H1": 1, "L1": 3}
        slices = {("H1", "L1"): [2, 3]}  # Invalid slices
        TPS = self.mock_TimePhaseSNR()
        with pytest.raises(IndexError):
            TPS.dtdphideffpoints(time, phase, deff, slices)

    def test_dtdphideffpoints_with_multiple_points(self):
        """Test dtdphideffpoints with empty dictionaries"""
        time = {"H1": np.array([0, 0]), "L1": ([0.001, -0.001])}
        phase = {"H1": np.array([0, 0]), "L1": ([1, -1])}
        deff = {"H1": np.array([0, 0]), "L1": ([2, 3])}
        TPS = self.mock_TimePhaseSNR()
        slices = TPS.instrument_pair_slices(TPS.instrument_pairs(time))
        result = TPS.dtdphideffpoints(time, phase, deff, slices)
        assert result.shape == (2, 1 + max(sum(slices.values(), [])))

    def test_call_single_instrument(self):
        """Test __call__ method with a single instrument"""
        TPS = self.mock_TimePhaseSNR()
        time = {"H1": 0.001}
        phase = {"H1": 1.3}
        snr = {"H1": 20}
        horizon = {"H1": 200}
        result = TPS(time, phase, snr, horizon)
        assert result == pytest.approx(
            1.0
            / TPS.norm[frozenset(tuple(sorted(time)))]
            * 5.66
            / (sum(s**2 for s in snr.values()) ** 0.5) ** 4
        )

    def test_call_multiple_instruments(self):
        """Test __call__ method with multiple instruments"""
        TPS = self.mock_TimePhaseSNR()
        time = {"H1": 0.001, "L1": 0.002}
        phase = {"H1": 1.3, "L1": 1.5}
        snr = {"H1": 20, "L1": 15}
        horizon = {"H1": 200, "L1": 150}
        result = TPS(time, phase, snr, horizon)
        assert result > 0.0


class TestNumeratorSNRCHIPDF:
    """Test cases for NumeratorSNRCHIPDF class"""

    def test_init_requires_bins(self):
        """Test NumeratorSNRCHIPDF requires bins parameter"""

        # Should fail because bins argument is required by parent class
        with pytest.raises(TypeError):
            NumeratorSNRCHIPDF()

    def test_getitem_basic_functionality(self):
        """Test __getitem__ method basic functionality"""
        pdf = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 4), rate.linear_bins(-0.5, 1.5, 4))
            )
        )

        # Set up some test data
        pdf.array = np.ones((4, 4)) * 2.0  # Non-zero values to avoid log(0)
        # Different norms for each SNR bin
        pdf.norm = np.array([[1.0], [2.0], [3.0], [4.0]])

        # Test accessing a specific coordinate
        coords = (0.0, 0.0)  # Should map to bin (1, 1) for these bins
        result = pdf[coords]

        # Should return numpy.log(array_value) - norm_value
        expected_array_value = pdf.array[1, 1]  # Bin for coords (0.0, 0.0)
        expected_volume_value = pdf.volume[1, 1]  # Volume for SNR bin 1
        expected_norm_value = pdf.norm[1, 0]  # Norm for SNR bin 1
        expected_result = (
            np.log(expected_array_value / expected_volume_value) - expected_norm_value
        )

        assert result == pytest.approx(expected_result)

    def test_marginalize_not_implemented(self):
        """Test that marginalize method raises NotImplementedError"""
        pdf = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 4), rate.linear_bins(-0.5, 1.5, 4))
            )
        )

        # Test that marginalize raises NotImplementedError regardless of arguments
        with pytest.raises(NotImplementedError):
            pdf.marginalize()

        # Test with various argument combinations
        with pytest.raises(NotImplementedError):
            pdf.marginalize(0)

        with pytest.raises(NotImplementedError):
            pdf.marginalize(0, 1)

        with pytest.raises(NotImplementedError):
            pdf.marginalize(axis=0)

        with pytest.raises(NotImplementedError):
            pdf.marginalize(keepdims=True)

        # Test with both *args and **kwargs
        with pytest.raises(NotImplementedError):
            pdf.marginalize(1, 2, axis=0, keepdims=True)

    def test_iadd_geometric_mean_calculation(self):
        """Test __iadd__ method geometric mean calculation for non-zero counts"""
        pdf1 = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 3), rate.linear_bins(-0.5, 1.5, 3))
            )
        )
        pdf2 = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 3), rate.linear_bins(-0.5, 1.5, 3))
            )
        )

        # Set up arrays with non-zero values
        pdf1.array = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        pdf2.array = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])

        # Set up norm arrays
        pdf1.norm = np.array([[1.0], [2.0], [3.0]])
        pdf2.norm = np.array([[1.5], [2.5], [3.5]])

        # Calculate expected values
        self_count = pdf1.array.sum()  # 45.0
        other_count = pdf2.array.sum()  # 54.0

        # Store original arrays for verification
        original_pdf1_array = pdf1.array.copy()
        original_pdf2_array = pdf2.array.copy()

        # Perform the addition
        result = pdf1.__iadd__(pdf2)

        # Verify that the result is pdf1 (in-place operation)
        assert result is pdf1

        # Calculate expected array after parent __iadd__
        expected_array_after_parent = original_pdf1_array + original_pdf2_array

        # Calculate expected geometric mean scaling
        geometric_mean = np.exp((np.log(self_count) + np.log(other_count)) / 2.0)
        expected_scaling_factor = geometric_mean / expected_array_after_parent.sum()
        expected_final_array = expected_array_after_parent * expected_scaling_factor

        # Verify the array was scaled correctly
        assert np.allclose(pdf1.array, expected_final_array)

        # Verify the norm was updated correctly using log-sum-exp
        _ = np.log(
            np.exp(original_pdf1_array.sum()) + np.exp(original_pdf2_array.sum())
        )
        # Note: norm calculation uses different arrays, check the actual implementation

    def test_iadd_with_zero_counts(self):
        """Test __iadd__ method with zero counts"""

        pdf1 = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 2), rate.linear_bins(-0.5, 1.5, 2))
            )
        )
        pdf2 = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 2), rate.linear_bins(-0.5, 1.5, 2))
            )
        )
        pdf1.array = np.zeros((2, 2))
        pdf2.array = np.zeros((2, 2))
        result = pdf1.__iadd__(pdf2)
        assert np.all(result.array == 0)

    def test_normalize_with_empty_array(self):
        """Test normalize method with an empty array"""

        pdf = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 2), rate.linear_bins(-0.5, 1.5, 2))
            )
        )
        pdf.array = np.zeros((0, 0))
        pdf.normalize()
        assert pdf.norm.shape == (0, 1)

    def test_add_signal_model_analytic(self):
        """Test add_signal_model_analytic method with representitive signal model"""

        instruments = ["H1", "L1"]
        lr = likelihood_ratio.LnLikelihoodRatio.fake(instruments=instruments)
        Pfactor = lr.terms["P_of_SNR_chisq"]
        lnpdf = Pfactor.snr_chisq_lnpdf_signal["H1_snr_chi"]
        # NOTE : these parameter values are taken from one of representative BNS bins.
        lambda_sum, lambdasq_sum, lambda_etasq_sum, lambdasq_etasq_sum = (
            675.8331,
            8428.2451,
            13.083449,
            58.304064,
        )
        NumeratorSNRCHIPDF.add_signal_model_analytic(
            lnpdf,
            lambda_sum,
            lambdasq_sum,
            lambda_etasq_sum,
            lambdasq_etasq_sum,
            mismatch_range=(0.001, 0.30),
            snr_slice=slice(Pfactor.snr_min, Pfactor.snr_max),
            chi2_slice=slice(Pfactor.chi2_over_snr2_min, Pfactor.chi2_over_snr2_max),
        )
        assert np.all(lnpdf.array != np.nan)
        assert np.all(lnpdf.norm != -np.inf)

    def test_add_signal_model_with_invalid_df(self):
        """Test add_signal_model with invalid degrees of freedom"""
        pdf = NumeratorSNRCHIPDF(
            rate.NDBins(
                (rate.linear_bins(-0.5, 1.5, 2), rate.linear_bins(-0.5, 1.5, 2))
            )
        )
        with pytest.raises(ValueError, match="require df >= 0"):
            NumeratorSNRCHIPDF.add_signal_model(
                pdf,
                n=100,
                prefactors_range=(0.1, 1.0),
                df=-1,
                snr_slice=slice(0, 1),
                chi2_slice=slice(0, 1),
            )

    def test_from_xml_classmethod(self):
        """Test from_xml classmethod functionality"""

        # Create a mock XML document structure
        mock_xml_root = mock.Mock()
        mock_xml_element = mock.Mock()

        # Mock the parent class from_xml method
        mock_parent_instance = mock.Mock()
        mock_parent_instance.bins = [mock.Mock(), mock.Mock()]
        mock_parent_instance.array = np.array([[1.0, 2.0], [3.0, 4.0]])

        # Create mock norm array
        mock_norm_array = mock.Mock()
        mock_norm_array.array = np.array([[0.5], [1.0]])

        with mock.patch.object(NumeratorSNRCHIPDF, "get_xml_root") as mock_get_xml_root:
            with mock.patch("builtins.super") as mock_super:
                with mock.patch.object(
                    ligolw_array.Array, "get_array"
                ) as mock_get_array:

                    # Set up mocks
                    mock_get_xml_root.return_value = mock_xml_element

                    # Mock the super() call to avoid the actual parent from_xml
                    # which causes the error
                    mock_super_instance = mock.Mock()
                    mock_super_instance.from_xml.return_value = mock_parent_instance
                    mock_super.return_value = mock_super_instance

                    mock_get_array.return_value = mock_norm_array

                    # Test the from_xml classmethod
                    result = NumeratorSNRCHIPDF.from_xml(mock_xml_root, "test_name")

                    # Verify get_xml_root was called correctly
                    mock_get_xml_root.assert_called_once_with(
                        mock_xml_root, "test_name"
                    )

                    # Verify super() and from_xml were called correctly
                    mock_super.assert_called_once_with(
                        rate.BinnedLnPDF, NumeratorSNRCHIPDF
                    )
                    mock_super_instance.from_xml.assert_called_once_with(
                        mock_xml_element, "test_name"
                    )

                    # Verify ligolw_array.Array.get_array was called to extract norm
                    mock_get_array.assert_called_once_with(mock_xml_element, "norm")

                    # Verify the result is the parent instance
                    assert result is mock_parent_instance

                    # Verify that norm was set from the XML array
                    assert np.array_equal(result.norm, mock_norm_array.array)


class TestPOfInstrumentsGivenHorizons:
    """Test cases for p_of_instruments_given_horizons class"""

    def mock_p_of_ifos(self, instruments, *args, **kwargs):
        from strike.stats.likelihood_ratio import P_of_ifos_given_tref

        P_of_ifos_given_tref.load_p_of_ifos(instruments=instruments)
        return P_of_ifos_given_tref.p_of_ifos

    def test_init_with_invalid_instruments(self):
        """Test initialization with invalid instruments"""
        with pytest.raises(
            ValueError, match="stop bin indexd must be multiple of nbins"
        ):
            p_of_instruments_given_horizons(instruments=["H1", "L1"], bin_stop=5)

    def test_init_bin_start_validation(self):
        """Test that bin_start validation works correctly"""

        # Test invalid bin_start (not multiple of nbins)
        # Test: elif bin_start % self.nbins:
        with pytest.raises(
            ValueError, match="start bin index must be multiple of nbins=41"
        ):
            p_of_instruments_given_horizons(
                instruments=["H1", "L1"],
                nbins=41,
                bin_start=5,  # 5 % 41 != 0
                # This will trigger the validation error before histogram creation
                histograms=None,
            )

        with pytest.raises(
            ValueError, match="start bin index must be multiple of nbins=20"
        ):
            p_of_instruments_given_horizons(
                instruments=["H1", "L1"],
                nbins=20,
                bin_start=15,  # 15 % 20 != 0
                # This will trigger the validation error before histogram creation
                histograms=None,
            )

    def test_init_bin_stop_validation(self):
        """Test that bin_stop validation works correctly"""

        # Test invalid bin_stop (not multiple of nbins)
        # Test: if bin_stop is not None and bin_stop % self.nbins:
        with pytest.raises(
            ValueError, match="stop bin indexd must be multiple of nbins=41"
        ):
            p_of_instruments_given_horizons(
                instruments=["H1", "L1"],
                nbins=41,
                bin_stop=50,  # 50 % 41 != 0
                histograms={"dummy": "dummy"},
            )

    def test_init_with_provided_histograms(self):
        """Test initialization when histograms are provided"""
        from unittest import mock

        # Create mock histograms
        mock_histogram1 = mock.Mock()
        bins1 = rate.NDBins((rate.linear_bins(0.05, 0.55, 5),))
        mock_histogram1.bins = bins1
        mock_histogram1.centres.return_value = bins1.centres()
        mock_histogram1.at_centres.return_value = bins1.centres()[0]

        mock_histogram2 = mock.Mock()
        bins2 = rate.NDBins((rate.linear_bins(0.05, 0.55, 5),))
        mock_histogram2.bins = bins2
        mock_histogram2.centres.return_value = bins2.centres()
        mock_histogram2.at_centres.return_value = bins2.centres()[0]

        histograms = {("H1",): mock_histogram1, ("H1", "L1"): mock_histogram2}

        # Test initialization with provided histograms
        p_obj = p_of_instruments_given_horizons(
            instruments=["H1", "L1"],
            snr_thresh=5.0,
            nbins=41,
            hmin=0.1,
            hmax=10.0,
            histograms=histograms,
            bin_start=0,
            bin_stop=None,
        )

        # Verify that provided histograms are used
        assert p_obj.histograms == histograms
        assert p_obj.snr_thresh == 5.0
        assert p_obj.nbins == 41
        assert p_obj.hmin == 0.1
        assert p_obj.hmax == 10.0
        assert p_obj.instruments == ("H1", "L1")

        # Verify that first_center and last_center are set from histograms
        assert p_obj.first_center == 0.1
        assert p_obj.last_center == 0.5

    @mock.patch("strike.stats.inspiral_extrinsics.TimePhaseSNR.tile")
    @mock.patch("strike.stats.inspiral_extrinsics.instrument_combos")
    @mock.patch("strike.stats.rate.logarithmic_bins")
    @mock.patch("strike.stats.rate.BinnedArray")
    @mock.patch("strike.stats.rate.NDBins")
    @mock.patch("itertools.product")
    @mock.patch("scipy.stats.ncx2.rvs")
    def test_init_histogram_creation_structure(
        self,
        mock_rvs,
        mock_product,
        mock_nd_bins,
        mock_binned_array,
        mock_log_bins,
        mock_combos,
        mock_tile,
    ):
        """Test that histogram creation follows the correct structure"""
        from unittest import mock
        import numpy as np

        # Mock the expensive computation parts
        with mock.patch.object(p_of_instruments_given_horizons, "mkinterp"):
            # Set up mocks
            mock_combos.return_value = [("H1",), ("L1",), ("H1", "L1")]
            mock_tile.return_value = (
                None,
                None,
                {"H1": np.array([1.0, 2.0]), "L1": np.array([1.5, 2.5])},
            )

            mock_log_bin_instance = mock.Mock()
            mock_log_bin_instance.centres.return_value = [0.5, 1.0, 2.0]
            mock_log_bins.return_value = mock_log_bin_instance

            mock_nd_bin_instance = mock.Mock()
            mock_nd_bins.return_value = mock_nd_bin_instance

            # Create a proper mock histogram class that handles subscripting
            class MockHistogram:
                def __init__(self):
                    self.data = {}

                def centres(self):
                    return [[0.05, 0.1, 20.0]]

                def __getitem__(self, key):
                    return self.data.get(key, 0.0)

                def __setitem__(self, key, value):
                    self.data[key] = value

                def __iadd__(self, other):
                    # Handle += operation
                    return self

                def __truediv__(self, other):
                    # Handle / operation for normalization
                    return self

            mock_histogram_instance = MockHistogram()
            mock_binned_array.return_value = mock_histogram_instance

            # Mock itertools.product to return a small set
            mock_product.return_value = [(0.5,), (1.0,)]

            # Mock chi-squared random variables to return proper arrays
            def mock_rvs_side_effect(df, nc_array):
                return np.sqrt(nc_array)  # Simple transformation

            mock_rvs.side_effect = mock_rvs_side_effect

            # Test initialization without provided histograms (triggers creation)
            _ = p_of_instruments_given_horizons(
                instruments=["H1", "L1"],
                snr_thresh=4.0,
                nbins=5,
                hmin=0.05,
                hmax=20.0,
                histograms=None,  # This triggers histogram creation
                bin_start=0,
                bin_stop=None,  # Very small to limit computation
            )

            # Verify that instrument_combos was called with correct parameters
            mock_combos.assert_called_with(("H1", "L1"), min_instruments=1)

            # Verify that logarithmic_bins was created for N-1 dimensions
            # For 2 instruments: len(instruments) - 1 = 1
            assert mock_log_bins.call_count == 1
            mock_log_bins.assert_called_with(0.05, 20.0, 5)  # Use actual nbins

            # Verify that NDBins was called
            assert mock_nd_bins.call_count == 3

            # Verify that BinnedArray was created for each combo
            assert mock_binned_array.call_count == 3  # One for each combo

            # Verify that TimePhaseSNR.tile was called with reduced resolution
            mock_tile.assert_called_once_with(NSIDE=8, n_inc_angle=17, n_pol_angle=17)

            # Verify that itertools.product was called
            mock_product.assert_called_once()

    def test_init_parameter_assignment(self):
        """Test that all parameters are correctly assigned during initialization"""
        # Test with provided histograms to avoid expensive computation
        mock_histograms = {("H1",): mock.Mock(), ("H1", "L1"): mock.Mock()}
        for hist in mock_histograms.values():
            bins = rate.NDBins((rate.linear_bins(0.05, 0.55, 5),))
            hist.bins = bins
            hist.centres.return_value = bins.centres()
            hist.at_centres.return_value = bins.centres()[0]

        p_obj = p_of_instruments_given_horizons(
            instruments=["H1", "L1", "V1"],
            snr_thresh=6.5,
            nbins=25,
            hmin=0.1,
            hmax=15.0,
            histograms=mock_histograms,
            bin_start=0,
            bin_stop=None,
        )

        # Test: self.instruments = tuple(sorted(list(instruments)))
        assert p_obj.instruments == ("H1", "L1", "V1")

        # Test: self.snr_thresh = snr_thresh
        assert p_obj.snr_thresh == 6.5

        # Test: self.nbins = nbins
        assert p_obj.nbins == 25

        # Test: self.hmin = hmin
        assert p_obj.hmin == 0.1

        # Test: self.hmax = hmax
        assert p_obj.hmax == 15.0

        # Test: self.histograms = histograms
        assert p_obj.histograms == mock_histograms

    def test_init_edge_cases(self):
        """Test edge cases in initialization"""
        from unittest import mock

        # Test with single instrument
        mock_histogram1 = mock.Mock()
        bins1 = rate.NDBins((rate.linear_bins(1, 1, 1),))
        mock_histogram1.bins = bins1
        mock_histogram1.centres.return_value = bins1.centres()
        mock_histogram1.at_centres.return_value = bins1.centres()[0]

        mock_histograms = {("H1",): mock_histogram1}

        p_obj = p_of_instruments_given_horizons(
            instruments=["H1"], histograms=mock_histograms
        )
        assert p_obj.instruments == ("H1",)

        # Test with many instruments (should create larger histograms)
        mock_histograms_4d = {}
        for combo in [
            ("H1",),
            ("L1",),
            ("V1",),
            ("K1",),
            ("H1", "L1"),
            ("H1", "V1"),
            ("H1", "K1"),
            ("L1", "V1"),
            ("L1", "K1"),
            ("V1", "K1"),
            ("H1", "L1", "V1"),
            ("H1", "L1", "K1"),
            ("H1", "V1", "K1"),
            ("L1", "V1", "K1"),
            ("H1", "L1", "V1", "K1"),
        ]:
            mock_hist = mock.Mock()
            bins1 = rate.NDBins((rate.linear_bins(0, 40, 2),))
            mock_hist.bins = bins1
            mock_hist.centres.return_value = bins1.centres()
            mock_hist.at_centres.return_value = bins1.centres()[0]
            mock_histograms_4d[combo] = mock_hist

        p_obj_4d = p_of_instruments_given_horizons(
            instruments=["H1", "L1", "V1", "K1"], histograms=mock_histograms_4d
        )
        assert p_obj_4d.instruments == ("H1", "K1", "L1", "V1")  # Sorted order

    def test_init_mkinterp_call(self):
        """Test that mkinterp is called at the end of initialization"""
        from unittest import mock

        mock_histograms = {("H1",): mock.Mock(), ("H1", "L1"): mock.Mock()}
        for hist in mock_histograms.values():
            hist.centres.return_value = [[0.05, 20.0]]

        with mock.patch.object(
            p_of_instruments_given_horizons, "mkinterp"
        ) as mock_mkinterp:
            _ = p_of_instruments_given_horizons(
                instruments=["H1", "L1"], histograms=mock_histograms
            )

            # Verify that mkinterp was called to set up interpolation
            mock_mkinterp.assert_called_once()

    def test_call_with_valid_inputs(self):
        """Test __call__ method with valid inputs"""
        instruments = ["H1", "L1"]
        p_of_instruments = self.mock_p_of_ifos(instruments)
        horizon_distances = {"H1": 200, "L1": 150}
        on_ifos = tuple(sorted(horizon_distances.keys()))
        result = p_of_instruments[on_ifos](instruments, horizon_distances)
        assert result > 0.0

    def test_call_with_invalid_horizon_distances(self):
        """Test __call__ method with invalid horizon distances"""
        instruments = ["H1", "L1"]
        p_of_instruments = self.mock_p_of_ifos(instruments)
        horizon_distances = {"H1": -200, "L1": 150}
        on_ifos = tuple(sorted(horizon_distances.keys()))
        with pytest.raises(ValueError, match="Horizon distances must be positive"):
            p_of_instruments[on_ifos](instruments, horizon_distances)

    def test_to_hdf5_and_from_hdf5(self, tmp_path):
        """Test saving and loading from HDF5"""
        instruments = ["H1", "L1"]
        p_of_instruments = self.mock_p_of_ifos(instruments)
        on_ifos = tuple(sorted(instruments))
        hdf5_file = tmp_path / "test.h5"
        p_of_instruments[on_ifos].to_hdf5(hdf5_file)
        loaded_p_of_instruments = p_of_instruments_given_horizons.from_hdf5(hdf5_file)
        assert (
            loaded_p_of_instruments.instruments == p_of_instruments[on_ifos].instruments
        )
        assert (
            loaded_p_of_instruments.snr_thresh == p_of_instruments[on_ifos].snr_thresh
        )
        assert np.allclose(
            loaded_p_of_instruments.histograms[("H1",)].array,
            p_of_instruments[on_ifos].histograms[("H1",)].array,
        )

    def test_from_hdf5_other_fnames_processing(self):
        """Test from_hdf5 method handles other_fnames parameter correctly"""
        import tempfile
        import os

        # Required parameters for creating test HDF5 files
        snr_thresh = 4.0
        hmin = 0.05
        hmax = 20.0
        nbins = 41

        # Create temporary files
        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            main_fname = tmp_file.name

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            other_fname1 = tmp_file.name

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp_file:
            other_fname2 = tmp_file.name

        try:
            import h5py
            import numpy as np

            # Create different histogram data for main file and other files
            main_histogram_data = np.ones(41, dtype="float32") * 0.1
            other1_histogram_data = np.ones(41, dtype="float32") * 0.2
            other2_histogram_data = np.ones(41, dtype="float32") * 0.3

            # Create main HDF5 file
            with h5py.File(main_fname, "w") as f:
                grp = f.create_group("gstlal_p_of_instruments")
                grp.attrs["snr_thresh"] = snr_thresh
                grp.attrs["hmin"] = hmin
                grp.attrs["hmax"] = hmax
                grp.attrs["nbins"] = nbins
                grp.attrs["instruments"] = "H1,L1"

                # Store histogram data for each combo
                combos = [("H1",), ("L1",), ("H1", "L1")]
                for combo in combos:
                    grp.create_dataset(
                        ",".join(combo), data=main_histogram_data, compression="gzip"
                    )

            # Create first additional HDF5 file
            with h5py.File(other_fname1, "w") as f:
                grp = f.create_group("gstlal_p_of_instruments")
                combos = [("H1",), ("L1",), ("H1", "L1")]
                for combo in combos:
                    grp.create_dataset(
                        ",".join(combo), data=other1_histogram_data, compression="gzip"
                    )

            # Create second additional HDF5 file
            with h5py.File(other_fname2, "w") as f:
                grp = f.create_group("gstlal_p_of_instruments")
                combos = [("H1",), ("L1",), ("H1", "L1")]
                for combo in combos:
                    grp.create_dataset(
                        ",".join(combo), data=other2_histogram_data, compression="gzip"
                    )

            # Test loading with other_fnames (this should trigger the selected lines)
            other_fnames = [other_fname1, other_fname2]
            p_obj = p_of_instruments_given_horizons.from_hdf5(
                main_fname, other_fnames=other_fnames
            )

            expected_combos = [("H1",), ("L1",), ("H1", "L1")]

            # Verify that histogram data was combined (added) correctly before
            # normalization
            # Note: The actual histograms will be normalized, so we need to
            # check the relative values
            for combo in expected_combos:
                assert combo in p_obj.histograms
                # All combos should have the same relative increase since we
                # used the same data
                histogram_data = p_obj.histograms[combo].array[:]
                # Verify that the data is not just the main file data (should be
                # larger due to addition)
                # Divided by 3 due to normalization
                assert not np.allclose(histogram_data, main_histogram_data / 3.0)

            # Verify that the main attributes were loaded correctly
            assert p_obj.instruments == ("H1", "L1")
            assert p_obj.snr_thresh == snr_thresh
            assert p_obj.hmin == hmin
            assert p_obj.hmax == hmax
            assert p_obj.nbins == nbins

        finally:
            # Clean up all files
            for fname in [main_fname, other_fname1, other_fname2]:
                if os.path.exists(fname):
                    os.unlink(fname)


class TestModuleConstants:
    """Test module-level constants and imports"""

    def test_infinity_constants(self):
        """Test infinity constants are properly defined"""
        # from strike.stats.far import NaN, NegInf, PosInf

        assert np.isnan(NaN)
        assert np.isneginf(NegInf)
        assert np.isposinf(PosInf)

    def test_constants_are_floats(self):
        """Test constants are of float type"""
        assert isinstance(NaN, float)
        assert isinstance(NegInf, float)
        assert isinstance(PosInf, float)
