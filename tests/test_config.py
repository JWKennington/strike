from strike.config import get_analysis_config, searches, default


def test_get_analysis_config():
    """Test the get_analysis_config function."""
    # Call the function
    analysis_config = get_analysis_config()

    # Verify the "default" configuration matches the default dictionary
    assert "default" in analysis_config
    assert analysis_config["default"] == default

    # Verify each search configuration is merged correctly with the default
    for search, search_config in searches.items():
        assert search in analysis_config
        for key, value in default.items():
            if key in search_config:
                # If the key exists in the search-specific config, it should match
                assert analysis_config[search][key] == search_config[key]
            else:
                # Otherwise, it should fall back to the default value
                assert analysis_config[search][key] == value

    # Verify that all attributes in searches are covered by the default
    attributes_in_searches = set(
        attribute for search_config in searches.values() for attribute in search_config
    )
    assert attributes_in_searches.issubset(
        set(default.keys())
    ), f"Missing default values for: {attributes_in_searches - set(default.keys())}"


def test_get_analysis_config_default_fallback():
    """Test that get_analysis_config correctly falls back to default values."""
    # Call the function
    mock_searches = {
        "mock": {
            "network_snrsq_threshold": 9.0,
            # Other attributes intentionally omitted to test fallback
        }
    }
    searches.update(mock_searches)
    analysis_config = get_analysis_config()

    # Verify that attributes not defined in a search-specific config fall back
    # to default
    for search, search_config in searches.items():
        for key, default_value in default.items():
            if key not in search_config:
                # Ensure the value in the analysis config matches the default
                assert analysis_config[search][key] == default_value
