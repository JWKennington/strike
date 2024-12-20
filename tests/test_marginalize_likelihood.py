"""Test for the marginalize_likelihood script
"""

import pathlib
from tempfile import TemporaryDirectory

from strike.bin.marginalize_likelihood import marginalize_likelihood

PATH_TEST_DATA = pathlib.Path(__file__).parent / "data"


class TestScriptMarginalizeLikelihood:
    """Test group"""

    def test_marginalize_likelihood_ratio(self):
        """Test script with inputs:
        - input: tests/data/likelihood-ratio.json
        - output: tests/data/likelihood-ratio-output.json
        - marginalize: likelihood-ratio
        - process_params: None
        - ignore_missing: False
        - density_estimate_zero_lag: False
        - verbose: False

        Notes:
            Implicit data product dependencies:
                This script depends on implicit data products, including:
                - H1L1V1-GSTLAL_BBH_SALPETER_MASS_MODEL-0-0.h5
        """
        with TemporaryDirectory() as tmp_dir:
            path_tmp = pathlib.Path(tmp_dir)
            filename_out = (
                "H1L1V1-SGNL_INSPIRAL_MARG_LIKELIHOOD_RATIO_PRIOR"
                "-1241725020-760106.xml.gz"
            )  # from makefile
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

            # Check output file exists
            assert path_output.exists()
