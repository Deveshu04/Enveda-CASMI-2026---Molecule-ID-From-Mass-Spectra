"""Provenance: original.

The re-judge test scripts name their temporary-folder argument `tmp`."""
import pytest


@pytest.fixture
def tmp(tmp_path):
    return tmp_path
