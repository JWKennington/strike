"""Utilities for unit testing"""

# Copyright (C) 2023  Patrick Godwin

import numpy
import torch


def sanitize_tensor_str(raw_str: str) -> str:
    """Sanitize a tensor output string for baseline comparison in testing

    Args:
        raw_str:
            str, the raw tensor string, may contain new lines and awkward spacing

    Returns:
        str, the cleaned tensor string
    """
    # TODO support wrapping and higher-dim tensors
    tokens = raw_str.split("\n")
    raw_str = "\n".join([t.strip() for t in tokens if t.strip()])
    return raw_str.replace("\n", " ")


def assert_tensor_like(res: torch.Tensor, exp: str):
    """Compare a tensor object to a string baseline

    Args:
        res:
            Tensor, the tensor object to compare against the baseline
        exp:
            str, the baseline

    Returns:
        None
    """
    clean_res = sanitize_tensor_str(str(res))
    clean_exp = sanitize_tensor_str(exp)
    assert clean_res == clean_exp, f"Expected: {clean_exp}\n Got: {clean_res}"


class TestManager:
    """Context manager class for GREG tests.

    This could be accomplished via a generator and contextlib decorators, but
    we anticipate increasing test complexity over time exceeding the limits of that
    pattern, and requiring a custom class implementation.
    """

    def __init__(self, seed: int = 42):
        """Create a TestManager

        Args:
            seed:
                int, default 42, the random seed to set for numpy
        """
        self.rng_seed = seed
        self.rng_state = None

    def __enter__(self):
        """Setup the context"""
        self.rng_state = numpy.random.get_state()
        numpy.random.seed(self.rng_seed)

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Teardown the context"""
        numpy.random.set_state(self.rng_state)
        self.rng_state = None
