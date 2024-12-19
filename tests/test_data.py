"""Unittests for data utilities module
"""

import tempfile
from pathlib import Path

from strike.utilities import data


class TestData:
    """Test group"""

    def test_setup_data(self):
        """Test the setup data function"""
        with tempfile.TemporaryDirectory() as tmpdir:

            # Test no expected files exist
            assert not data.is_data_available(tmpdir)

            # Download and setup
            data.setup_sample_data(tmpdir)

            # Test the expected files exists
            assert data.is_data_available(tmpdir)
