"""Tests for the testtools utility module"""

# Copyright (C) 2023  Patrick Godwin

from typing import Tuple

import numpy
import torch
from greg.utilities import testtools
from numpy import testing


class TestTensorFormatting:
    """Tests for pytorch tensor formatting"""

    def test_sanitize_tensor_str(self):
        """Test sanitize tensor string"""
        raw = "tensor([0.3745, 0.9507, 0.7320, 0.5987, 0.1560, 0.1560, 0.0581, 0.8662, 0.6011,\n    0.7081], dtype=torch.float64)"  # noqa: E501
        exp = "tensor([0.3745, 0.9507, 0.7320, 0.5987, 0.1560, 0.1560, 0.0581, 0.8662, 0.6011, 0.7081], dtype=torch.float64)"  # noqa: E501
        assert testtools.sanitize_tensor_str(raw) == exp

    def test_assert_tensor_like(self):
        """Test assert tensor like"""
        t = torch.Tensor([1.0, 2.0, 3.0])
        testtools.assert_tensor_like(t, "tensor([1., 2., 3.])")


def _rng_state_equal(s1: Tuple, s2: Tuple) -> bool:
    """Helper function for comparing two numpy.random.get_state results"""
    return s1[0] == s2[0] and (s1[1] == s2[1]).all() and s1[2:] == s2[2:]


class TestTestManager:
    """Tests for test context manager"""

    def test_create(self):
        """Test create"""
        tm = testtools.TestManager(seed=42)
        assert isinstance(tm, testtools.TestManager)

    def test_rng_state_preserved(self):
        """Test rng_state preserved"""
        orig_state = numpy.random.get_state()
        with testtools.TestManager():
            assert not _rng_state_equal(orig_state, numpy.random.get_state())

            _ = numpy.random.rand()
        assert _rng_state_equal(orig_state, numpy.random.get_state())

    def test_rng_seed_stable(self):
        """Test rng seed stable"""
        with testtools.TestManager():
            res = numpy.random.rand(1)
        testing.assert_almost_equal(res, numpy.array([0.3745401188473625]))
