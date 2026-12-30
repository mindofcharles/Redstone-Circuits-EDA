"""End-to-end RedCore-8 v3 program and density checks."""

import unittest

from .test_cpu8_v2 import RedCore8ProgramChecks


class TestRedCore8V3Hardware(RedCore8ProgramChecks, unittest.TestCase):
    version = "v3"
    fibonacci_start = 0
    fibonacci_ram_words = 16
    minimum_fibonacci_occupancy = 0.30
