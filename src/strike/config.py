"""
A module for specifying analysis-specific changes, which will be used by in different
parts of the pipeline, instead of hardcoding them in separate branches
"""

searches = {
    "ew": {
        "network_snrsq_threshold": 36.0,
        "chi2_over_snr2_min": 1e-5,
        "chi2_over_snr2_max": 1e5,
        "chi_bin_min": 0.00001,
        "chi_bin_max": 10,
        "chi_bin_num": 500,
        "highpass_filter": True,
    }
}

default = {
    "network_snrsq_threshold": 49.0,
    "chi2_over_snr2_min": 1e-10,
    "chi2_over_snr2_max": 1e10,
    "chi_bin_min": 0.001,
    "chi_bin_max": 0.2,
    "chi_bin_num": 280,
    "highpass_filter": False,
}


def get_analysis_config():
    attributes = set(
        attribute for search_config in searches.values() for attribute in search_config
    )
    assert attributes.issubset(
        set(default.keys())
    ), f"did not provide default values for {attributes - set(default.keys())}"

    analysis_config = {"default": default}
    for search in searches:
        analysis_config[search] = {}
        for attribute in attributes:
            if attribute in searches[search]:
                analysis_config[search][attribute] = searches[search][attribute]
            else:
                analysis_config[search][attribute] = default[attribute]
    return analysis_config
