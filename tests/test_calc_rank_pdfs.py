"""Tests for strike.bin.calc_rank_pdfs module"""

from __future__ import annotations

from unittest import mock

import pytest

from strike.bin.calc_rank_pdfs import main, parse_command_line


class TestCalcRankPdfs:
    """Test cases for calc_rank_pdfs script"""

    def test_parse_command_line_minimal(self):
        """Test parsing command line with minimal required arguments"""
        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                "output.xml",
            ],
        ):
            options, paramdict = parse_command_line()
            assert options.input_likelihood_file == [["file1.xml"]]
            assert options.output_rankingstatpdf_file == "output.xml"
            assert options.num_samples == 2**24
            assert options.num_cores == 4
            assert options.add_zerolag_to_background is False
            assert options.verbose is False
            assert options.verbose_level == "INFO"

    def test_parse_command_line_multiple_inputs(self):
        """Test parsing command line with multiple input files"""
        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "file2.xml",
                "-i",
                "file3.xml",
                "-o",
                "output.xml",
            ],
        ):
            options, paramdict = parse_command_line()
            assert options.input_likelihood_file == [
                ["file1.xml", "file2.xml"],
                ["file3.xml"],
            ]

    def test_parse_command_line_all_options(self):
        """Test parsing command line with all options"""
        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                "output.xml",
                "--num-samples",
                "1000",
                "--num-cores",
                "8",
                "--add-zerolag-to-background",
                "--verbose",
                "--verbose-level",
                "DEBUG",
            ],
        ):
            options, paramdict = parse_command_line()
            assert options.num_samples == 1000
            assert options.num_cores == 8
            assert options.add_zerolag_to_background is True
            assert options.verbose is True
            assert options.verbose_level == "DEBUG"

    def test_parse_command_line_with_cache(self, tmp_path):
        """Test parsing command line with input cache file"""
        # Create a temporary cache file
        cache_file = tmp_path / "test.cache"
        cache_file.write_text("H H1_TEST 0 1 file:///path/to/file1.xml\n")

        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "direct.xml",
                "--input-cache",
                str(cache_file),
                "-o",
                "output.xml",
            ],
        ):
            options, paramdict = parse_command_line()
            assert len(options.input_likelihood_file) == 2
            assert options.input_likelihood_file[0] == ["direct.xml"]
            assert options.input_likelihood_file[1] == "file:///path/to/file1.xml"

    def test_parse_command_line_no_input_files(self):
        """Test error when no input files provided"""
        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-o",
                "output.xml",
            ],
        ):
            with pytest.raises(
                ValueError, match="must provide some LIKELIHOOD_RATIO files"
            ):
                parse_command_line()

    def test_parse_command_line_no_output_file(self):
        """Test error when no output file provided"""
        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
            ],
        ):
            with pytest.raises(ValueError, match="must set --output"):
                parse_command_line()

    def test_parse_command_line_output_exists(self, tmp_path):
        """Test error when output file already exists"""
        output_file = tmp_path / "output.xml"
        output_file.touch()

        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                str(output_file),
            ],
        ):
            with pytest.raises(ValueError, match="output file .* already exists"):
                parse_command_line()

    @mock.patch("strike.bin.calc_rank_pdfs.far.RankingStatPDF")
    @mock.patch("strike.bin.calc_rank_pdfs.far.marginalize_pdf_urls")
    def test_main_basic(self, mock_marginalize, mock_rankingstatpdf, tmp_path):
        """Test main function with basic options"""
        # Setup mocks
        mock_rankingstat = mock.Mock()
        mock_rankingstat.copy.return_value = mock.Mock()
        mock_marginalize.return_value = mock_rankingstat

        mock_pdf_instance = mock.Mock()
        mock_rankingstatpdf.return_value = mock_pdf_instance

        # Create temporary output path
        output_file = tmp_path / "output.xml"

        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                str(output_file),
            ],
        ):
            main()

        # Verify function calls
        mock_marginalize.assert_called_once_with(
            ["file1.xml"],
            "LnLikelihoodRatio",
            verbose=False,
        )
        mock_rankingstat.copy.assert_called()
        mock_rankingstat.copy().finish.assert_called_once_with()

        mock_rankingstatpdf.assert_called_once_with(
            mock_rankingstat.copy(),
            signal_noise_pdfs=None,
            nsamples=2**24,
            nthreads=4,
            verbose=False,
        )

        mock_pdf_instance.save.assert_called_once()
        save_call_args = mock_pdf_instance.save.call_args
        assert save_call_args[0][0] == str(output_file)
        assert save_call_args[1]["process_name"] == "strike-calc-rank-pdfs"

    @mock.patch("strike.bin.calc_rank_pdfs.far.RankingStatPDF")
    @mock.patch("strike.bin.calc_rank_pdfs.far.marginalize_pdf_urls")
    def test_main_with_zerolag(self, mock_marginalize, mock_rankingstatpdf, tmp_path):
        """Test main function with add-zerolag-to-background option"""
        # Setup mocks
        mock_rankingstat = mock.Mock()
        mock_copy1 = mock.Mock()
        mock_copy2 = mock.Mock()
        mock_rankingstat.copy.side_effect = [mock_copy1, mock_copy2]
        mock_marginalize.return_value = mock_rankingstat

        mock_pdf_instance = mock.Mock()
        mock_rankingstatpdf.return_value = mock_pdf_instance

        # Create temporary output path
        output_file = tmp_path / "output.xml"

        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                str(output_file),
                "--add-zerolag-to-background",
            ],
        ):
            main()

        # Verify the second copy was made and finish was called with add_zerolag=True
        assert mock_rankingstat.copy.call_count == 2
        mock_copy1.finish.assert_called_once_with()
        mock_copy2.finish.assert_called_once_with(add_zerolag=True)

        mock_rankingstatpdf.assert_called_once_with(
            mock_copy1,
            signal_noise_pdfs=mock_copy2,
            nsamples=2**24,
            nthreads=4,
            verbose=False,
        )

    @mock.patch("strike.bin.calc_rank_pdfs.logging")
    @mock.patch("strike.bin.calc_rank_pdfs.far.RankingStatPDF")
    @mock.patch("strike.bin.calc_rank_pdfs.far.marginalize_pdf_urls")
    def test_main_debug_logging(
        self, mock_marginalize, mock_rankingstatpdf, mock_logging, tmp_path
    ):
        """Test main function with DEBUG logging"""
        # Setup mocks
        mock_rankingstat = mock.Mock()
        mock_rankingstat.copy.return_value = mock.Mock()
        mock_marginalize.return_value = mock_rankingstat

        mock_pdf_instance = mock.Mock()
        mock_rankingstatpdf.return_value = mock_pdf_instance

        mock_logger = mock.Mock()
        mock_logging.getLogger.return_value = mock_logger

        # Create temporary output path
        output_file = tmp_path / "output.xml"

        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                str(output_file),
                "--verbose-level",
                "DEBUG",
            ],
        ):
            main()

        # Verify logger setup
        mock_logging.getLogger.assert_called_once_with("LR_components")
        mock_logger.setLevel.assert_called_with(mock_logging.DEBUG)
        mock_logging.basicConfig.assert_called_once()
        basicConfig_kwargs = mock_logging.basicConfig.call_args[1]
        assert basicConfig_kwargs["filename"] == "assign_likelihood_terms.log"
        assert basicConfig_kwargs["filemode"] == "w"

    @mock.patch("strike.bin.calc_rank_pdfs.logging")
    @mock.patch("strike.bin.calc_rank_pdfs.far.RankingStatPDF")
    @mock.patch("strike.bin.calc_rank_pdfs.far.marginalize_pdf_urls")
    def test_main_info_logging(
        self, mock_marginalize, mock_rankingstatpdf, mock_logging, tmp_path
    ):
        """Test main function with INFO logging (default)"""
        # Setup mocks
        mock_rankingstat = mock.Mock()
        mock_rankingstat.copy.return_value = mock.Mock()
        mock_marginalize.return_value = mock_rankingstat

        mock_pdf_instance = mock.Mock()
        mock_rankingstatpdf.return_value = mock_pdf_instance

        mock_logger = mock.Mock()
        mock_logging.getLogger.return_value = mock_logger

        # Create temporary output path
        output_file = tmp_path / "output.xml"

        with mock.patch(
            "sys.argv",
            [
                "calc_rank_pdfs.py",
                "-i",
                "file1.xml",
                "-o",
                str(output_file),
            ],
        ):
            main()

        # Verify logger setup for INFO level
        mock_logging.getLogger.assert_called_once_with("LR_components")
        mock_logger.setLevel.assert_called_with(mock_logging.INFO)
        # basicConfig should not be called for INFO level
        mock_logging.basicConfig.assert_not_called()

    def test_main_as_script(self):
        """Test that __name__ == '__main__' guard works"""
        # This test verifies the script can be imported without executing main()
        # The actual execution when __name__ == "__main__" is covered by other tests
        import strike.bin.calc_rank_pdfs

        # Just verify the module has the expected structure
        assert hasattr(strike.bin.calc_rank_pdfs, "main")
        assert hasattr(strike.bin.calc_rank_pdfs, "parse_command_line")
