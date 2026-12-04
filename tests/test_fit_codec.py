from pathlib import Path

from kukkiri import cli
from kukkiri.remaster import RemasterConfig


def _probe(w, h):
    return lambda src: {"width": w, "height": h}


def test_8k_vr_is_encoded_as_hevc(monkeypatch):
    monkeypatch.setattr("kukkiri.video_io.probe", _probe(8192, 4096))
    assert cli._fit_codec(Path("x.mp4"), RemasterConfig(vr="sbs")).codec == "hevc"


def test_flat_8k_is_shrunk_and_stays_h264(monkeypatch):
    monkeypatch.setattr("kukkiri.video_io.probe", _probe(7680, 4320))
    assert cli._fit_codec(Path("x.mp4"), RemasterConfig()).codec == "h264"


def test_4k_vr_and_a_chosen_hevc_are_left_alone(monkeypatch):
    monkeypatch.setattr("kukkiri.video_io.probe", _probe(4096, 2048))
    assert cli._fit_codec(Path("x.mp4"), RemasterConfig(vr="sbs")).codec == "h264"
    monkeypatch.setattr("kukkiri.video_io.probe", _probe(8192, 4096))
    assert cli._fit_codec(Path("x.mp4"), RemasterConfig(vr="sbs", codec="hevc")).codec == "hevc"
