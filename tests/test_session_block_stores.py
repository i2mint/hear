"""Tests of the block search and the annotations of `hear.session_block_stores`."""

from collections import UserDict

import pandas as pd
import pytest

from hear.session_block_stores import BlocksSearchResult, ScoopAnnotations


def _block_store(sr=44100, time_units_per_sec=88200):
    store = UserDict({1000: [1, 2, 3, 4], 1008: [5, 6, 7, 8, 9]})
    store.sr = sr
    store.time_units_per_sec = time_units_per_sec
    return store


def _searched_values(bt, tt, **kwargs):
    return list(BlocksSearchResult(_block_store(**kwargs), bt=bt, tt=tt).values())


def test_a_right_cut_smaller_than_a_sample_keeps_the_block():
    # two time units per sample, and the second block ends at 1018
    assert _searched_values(1000, 1017) == [[1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert _searched_values(1000, 1007) == [[1, 2, 3, 4]]
    # a left cut as well
    assert _searched_values(1002, 1007) == [[2, 3, 4]]


def test_whole_sample_right_cuts():
    assert _searched_values(1000, 1006) == [[1, 2, 3]]
    assert _searched_values(1000, 1016) == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert _searched_values(1000, 1018) == [[1, 2, 3, 4], [5, 6, 7, 8, 9]]


@pytest.fixture
def annotations():
    annots = ScoopAnnotations.__new__(ScoopAnnotations)  # no files needed
    annots.annots_df = pd.DataFrame(
        {"bt": [0, 10, 20], "tt": [5, 15, 25], "tag": ["a", "b", "c"]}
    )
    return annots


def _tags(records):
    return [r["tag"] for r in records]


def test_annotations_slices(annotations):
    assert _tags(annotations[0:20]) == ["a", "b"]
    assert _tags(annotations[10:]) == ["b", "c"]
    assert _tags(annotations[:15]) == ["a"]
    assert _tags(annotations[:]) == ["a", "b", "c"]


def test_annotations_reject_a_single_key(annotations):
    with pytest.raises(TypeError, match="time slice"):
        annotations[10]
