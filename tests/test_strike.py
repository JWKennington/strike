"""Top-level tests for strike package, mostly related
to imports and data dependency
"""


class TestStrikeImports:
    """Test importing strike with and without data setup"""

    def test_import_no_data(self):
        """Test importing strike without data setup"""
        import strike  # noqa: F401

    def test_import_stats_no_data(self):
        """Test importing strike without data setup"""
        from strike.stats import (  # noqa: F401
            far,
            inspiral_extrinsics,
            inspiral_intrinsics,
            likelihood_ratio,
        )
