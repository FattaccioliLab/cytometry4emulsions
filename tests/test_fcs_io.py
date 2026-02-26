"""
Unit tests for cytometry4emulsions.fcs_io
"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from cytometry4emulsions.fcs_io import FCSFile


def _make_fcs_bytes(
    channel_names=("FSC-H", "SSC-H", "FL1-H"),
    n_events=100,
    seed=42,
):
    """
    Build a minimal valid FCS 3.1 file (float32, little-endian).

    Iterates until $BEGINDATA value in TEXT segment matches the actual
    data offset (they are coupled: embedding the offset changes the text
    length, which changes the offset).
    """
    rng = np.random.default_rng(seed)
    n_params = len(channel_names)
    data = rng.uniform(0, 1023, (n_events, n_params)).astype(np.float32)
    data_b = data.astype("<f4").tobytes()

    delim = "/"
    ts = 256  # TEXT start (fixed)

    def _build_text(ds, de):
        kv = {
            "$DATATYPE":  "F",
            "$PAR":       str(n_params),
            "$TOT":       str(n_events),
            "$BYTEORD":   "1,2,3,4",   # little-endian per FCS spec
            "$BEGINDATA": str(ds),
            "$ENDDATA":   str(de),
        }
        for i, name in enumerate(channel_names, 1):
            kv[f"$P{i}N"] = name
            kv[f"$P{i}B"] = "32"
            kv[f"$P{i}R"] = "1024"
        return (delim + "".join(k + delim + v + delim for k, v in kv.items())).encode("latin-1")

    # Iterate until offsets converge
    ds, de = 0, 0
    for _ in range(5):
        text_b = _build_text(ds, de)
        te = ts + len(text_b) - 1
        ds = te + 1 + (8 - (te + 1) % 8) % 8   # align data to 8 bytes
        de = ds + len(data_b) - 1

    header = f"FCS3.1  {ts:>8}{te:>8}{ds:>8}{de:>8}{'':>8}{'':>8}"
    header_b = header[:58].ljust(58).encode("ascii")

    buf = bytearray(de + 1)
    buf[:58] = header_b
    buf[ts:ts + len(text_b)] = text_b
    buf[ds:ds + len(data_b)] = data_b
    return bytes(buf), data


class TestFCSParser:
    @pytest.fixture
    def fcs_file(self, tmp_path):
        fcs_bytes, orig = _make_fcs_bytes()
        p = tmp_path / "test.fcs"
        p.write_bytes(fcs_bytes)
        return FCSFile(p), orig

    def test_channel_names(self, fcs_file):
        f, _ = fcs_file
        assert f.channel_names == ["FSC-H", "SSC-H", "FL1-H"]

    def test_n_events(self, fcs_file):
        f, _ = fcs_file
        assert len(f.data) == 100

    def test_data_roundtrip(self, fcs_file):
        f, orig = fcs_file
        assert np.allclose(f.data.to_numpy(), orig, atol=1e-3), \
            f"Max error: {np.abs(f.data.to_numpy() - orig).max():.4f}"

    def test_data_range(self, fcs_file):
        f, _ = fcs_file
        assert f.data.min().min() >= 0
        assert f.data.max().max() <= 1024

    def test_auto_detect_channels(self, fcs_file):
        f, _ = fcs_file
        ch = f.detect_channels()
        assert ch["FS"] == "FSC-H"
        assert ch["SS"] == "SSC-H"
        assert "FL1-H" in ch["FL"]

    def test_manual_override(self, fcs_file):
        f, _ = fcs_file
        ch = f.detect_channels(fs_channel="SSC-H", ss_channel="FSC-H")
        assert ch["FS"] == "SSC-H"
        assert ch["SS"] == "FSC-H"

    def test_get_scatter_data_shapes(self, fcs_file):
        f, _ = fcs_file
        IFS, ISS, fl = f.get_scatter_data()
        assert IFS.shape == (100,)
        assert ISS.shape == (100,)

    def test_unknown_channel_raises(self, fcs_file):
        f, _ = fcs_file
        with pytest.raises(ValueError, match="not found"):
            f.detect_channels(fs_channel="DOES_NOT_EXIST")
