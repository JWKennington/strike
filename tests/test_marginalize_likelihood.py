"""Test for the marginalize_likelihood script"""

import pathlib
from tempfile import TemporaryDirectory
from unittest import mock

from strike.bin.marginalize_likelihood import marginalize_likelihood

PATH_TEST_DATA = pathlib.Path(__file__).parent / "data"


class TestScriptMarginalizeLikelihood:
    """Test group"""

    @mock.patch("strike.stats.far.marginalize_pdf_urls")
    def test_marginalize_likelihood_ratio(self, mock_marginalize):
        """Test script with mocked marginalize_pdf_urls to avoid XML parsing issues"""

        # Create a mock marginalized object
        mock_result = mock.Mock()
        mock_result.save = mock.Mock()
        mock_marginalize.return_value = mock_result

        with TemporaryDirectory() as tmp_dir:
            path_tmp = pathlib.Path(tmp_dir)
            filename_out = (
                "H1L1V1-SGNL_INSPIRAL_MARG_LIKELIHOOD_RATIO_PRIOR"
                "-1241725020-760106.xml.gz"
            )
            path_output = path_tmp / filename_out
            filenames_in = [
                "H1L1V1-SGNL_INSPIRAL_MARG_LIKELIHOOD_RATIO-1241725020-760106.xml.gz",
                "H1L1V1-SGNL_INSPIRAL_PRIOR_LIKELIHOOD_RATIO-1241725020-760106.xml.gz",
            ]

            # Check output file does not exist
            assert not path_output.exists()

            marginalize_likelihood(
                input=[
                    (PATH_TEST_DATA / filename).as_posix() for filename in filenames_in
                ],
                output=path_output.as_posix(),
                marginalize="likelihood-ratio",
                process_params=None,
                ignore_missing=False,
                density_estimate_zero_lag=False,
                verbose=False,
            )

            # Verify the marginalize function was called with correct parameters
            mock_marginalize.assert_called_once_with(
                [(PATH_TEST_DATA / filename).as_posix() for filename in filenames_in],
                which="LnLikelihoodRatio",
                ignore_missing_files=False,
                verbose=False,
            )

            # Verify save was called
            mock_result.save.assert_called_once_with(
                path_output.as_posix(),
                process_name="strike-marginalize-likelihood",
                process_params=None,
            )

    # def test_marginalize_likelihood_ratio_ignore_missing(self):
    #     """Test script with ignore_missing=True"""
    #     with TemporaryDirectory() as tmp_dir:
    #         path_tmp = pathlib.Path(tmp_dir)
    #         filename_out = "test_output.xml.gz"
    #         path_output = path_tmp / filename_out

    #         # Use non-existent files
    #         filenames_in = ["non_existent_file1.xml.gz", (PATH_TEST_DATA /
    #         "H1L1V1-SGNL_INSPIRAL_MARG_LIKELIHOOD_RATIO-1241725020-760106.xml.gz").as_posix()]

    #         marginalize_likelihood(
    #             input=filenames_in,
    #             output=path_output.as_posix(),
    #             marginalize="likelihood-ratio",
    #             process_params=None,
    #             ignore_missing=True,  # This should prevent the function from failing
    #             density_estimate_zero_lag=False,
    #             verbose=False,
    #         )

    def test_marginalize_ranking_stat_pdf(self):
        """Test script with ranking-stat-pdf marginalization"""
        with mock.patch("strike.stats.far.marginalize_pdf_urls") as mock_marginalize:
            mock_result = mock.Mock()
            mock_result.save = mock.Mock()
            mock_marginalize.return_value = mock_result

            with TemporaryDirectory() as tmp_dir:
                path_tmp = pathlib.Path(tmp_dir)
                filename_out = "test_ranking_stat.xml.gz"
                path_output = path_tmp / filename_out
                filenames_in = ["test_file.xml.gz"]

                marginalize_likelihood(
                    input=filenames_in,
                    output=path_output.as_posix(),
                    marginalize="ranking-stat-pdf",
                    process_params=None,
                    ignore_missing=False,
                    density_estimate_zero_lag=False,
                    verbose=False,
                )

                # Verify the marginalize function was called with correct parameters
                mock_marginalize.assert_called_once_with(
                    filenames_in,
                    which="RankingStatPDF",
                    ignore_missing_files=False,
                    verbose=False,
                )

    def test_marginalize_ranking_stat_pdf_with_zero_lag(self):
        """Test script with ranking-stat-pdf and density estimation for zero-lag"""
        with mock.patch("strike.stats.far.marginalize_pdf_urls") as mock_marginalize:
            mock_result = mock.Mock()
            mock_result.save = mock.Mock()
            mock_result.density_estimate_zero_lag_rates = mock.Mock()
            mock_marginalize.return_value = mock_result

            with TemporaryDirectory() as tmp_dir:
                path_tmp = pathlib.Path(tmp_dir)
                filename_out = "test_ranking_stat_zero_lag.xml.gz"
                path_output = path_tmp / filename_out
                filenames_in = ["test_file.xml.gz"]

                marginalize_likelihood(
                    input=filenames_in,
                    output=path_output.as_posix(),
                    marginalize="ranking-stat-pdf",
                    process_params=None,
                    ignore_missing=False,
                    density_estimate_zero_lag=True,
                    verbose=False,
                )

                # Verify the density estimation was called
                mock_result.density_estimate_zero_lag_rates.assert_called_once()
