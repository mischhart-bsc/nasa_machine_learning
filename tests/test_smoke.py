"""Offline checks on synthetic inputs: no datasets needed."""
import io
import zipfile

import numpy as np
import torch

from spaceml.anomaly.detect import count_matches, detect, intervals
from spaceml.anomaly.model import Forecaster
from spaceml.exoplanet.model import TransitCNN
from spaceml.exoplanet.preprocess import make_views
from spaceml.terrain.download import extract, member_end
from spaceml.terrain.model import UNet


def test_views_centre_the_transit():
    time = np.arange(0, 90, 0.02)
    flux = 1000 * (1 + 0.001 * np.sin(time / 5))
    flux[np.abs((time - 1.3 + 5) % 10 - 5) < 0.1] *= 0.99
    full, local = make_views([(time, flux)], period=10, t0=1.3, duration=0.2)
    assert full.shape == (2001,) and local.shape == (201,)
    assert abs(int(np.argmin(local)) - 100) <= 15
    assert local.min() == -1 and abs(np.median(local[:40])) < 0.1


def test_model_shapes():
    assert TransitCNN()(torch.zeros(2, 2001), torch.zeros(2, 201)).shape == (2,)
    assert UNet()(torch.zeros(1, 1, 64, 64)).shape == (1, 4, 64, 64)
    assert Forecaster(25)(torch.zeros(3, 100, 25)).shape == (3, 10)


def test_detector_finds_an_injected_spike():
    errors = np.abs(np.random.default_rng(0).normal(0, 0.02, 4000))
    errors[2000:2100] += 0.8
    assert count_matches([(2000, 2099)], detect(errors)) == (1, 0, 0)


def test_detector_is_quiet_on_noise():
    assert detect(np.abs(np.random.default_rng(1).normal(0, 0.02, 4000))) == []


def test_detector_finds_a_peak_just_above_the_threshold():
    """The slopes around a smoothed peak must not get it pruned."""
    errors = np.abs(np.random.default_rng(2).normal(0, 0.008, 3000))
    errors[1400:1410] += 1.0
    assert count_matches([(1400, 1409)], detect(errors)) == (1, 0, 0)


def test_intervals():
    assert intervals(np.array([1, 1, 0, 1], dtype=bool)) == [(0, 1), (3, 3)]


def test_zip_member_extraction():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a.txt", "first" * 100)
        archive.writestr("b.txt", "second" * 100)
    blob = buffer.getvalue()
    info = zipfile.ZipFile(buffer).getinfo("b.txt")
    start = info.header_offset
    assert extract(blob[start:member_end(info)], start, info) == b"second" * 100
