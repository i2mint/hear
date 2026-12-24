"""Tests of the audio serialization options and of the number type translation."""

import numpy as np
import pytest

from hear.audio_segments import AffineConverter
from hear.stores import WavSerializationTrans, WfSerializationTrans
from hear.util import num_type_for


@pytest.mark.parametrize("trans_cls", [WavSerializationTrans, WfSerializationTrans])
@pytest.mark.parametrize(
    "kwargs", [dict(subtype="PCM_24"), dict(endian="LITTLE"), dict(subtype="FLOAT")]
)
def test_write_options_do_not_prevent_reading(trans_cls, kwargs):
    trans = trans_cls(assert_sr=100, dtype="float64", **kwargs)
    wf = np.array([0.0, 0.25, -0.5])
    np.testing.assert_allclose(trans._obj_of_data(trans._data_of_obj(wf)), wf)


@pytest.mark.parametrize("trans_cls", [WavSerializationTrans, WfSerializationTrans])
def test_int_samples_with_an_int_subtype(trans_cls):
    trans = trans_cls(assert_sr=100, subtype="PCM_24")  # the default dtype is int16
    wf = np.array([0, 1000, -2000], dtype="int16")
    np.testing.assert_array_equal(trans._obj_of_data(trans._data_of_obj(wf)), wf)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(subtype="FLOAT"),  # the default dtype is int16
        dict(subtype="double", dtype="int32"),
        dict(subtype="FLOAT", dtype=np.int16),
    ],
)
def test_a_float_file_is_not_read_as_integers(kwargs):
    trans = WavSerializationTrans(assert_sr=100, **kwargs)
    data = trans._data_of_obj(np.array([0.0, 0.25, -0.5]))
    with pytest.raises(TypeError, match="float dtype"):
        trans._obj_of_data(data)


@pytest.mark.parametrize(
    "dtype, subtype",
    [
        ("int16", "PCM_16"),
        ("int32", "PCM_32"),
        ("float32", "FLOAT"),
        ("float64", "DOUBLE"),
    ],
)
def test_num_type_for_numpy_dtypes(dtype, subtype):
    assert num_type_for(np.dtype(dtype), "numpy", "soundfile") == subtype


def test_num_type_for_unknown_type():
    with pytest.raises(ValueError):
        num_type_for(None, "numpy", "soundfile")


def test_affine_converter_from_slope_and_intercept():
    convert = AffineConverter.from_slope_and_intercept(slope=2, intercept=3)
    assert convert(10) == 23
    assert convert.inv(23) == 10
