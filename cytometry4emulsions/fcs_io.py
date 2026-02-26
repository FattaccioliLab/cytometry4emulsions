"""
FCS file reader supporting FCS 2.0, 3.0, and 3.1 formats.

Handles the TEXT segment parsing, DATA segment reading (list mode),
and provides automatic channel detection for common cytometer naming
conventions (FSC, SSC, FL1...) with manual override support.

References:
  FCS 3.1 specification: Spidlen et al., Cytometry A 2010, 77A, 97-100.
  FCS 3.0 specification: Seamer et al., Cytometry 1997, 28, 118-122.
"""

from __future__ import annotations

import re
import struct
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Common channel name patterns for auto-detection
# ---------------------------------------------------------------------------

_FS_PATTERNS  = re.compile(r"^(fsc|fsc[-_]?[ha]|fs)$", re.I)
_SS_PATTERNS  = re.compile(r"^(ssc|ssc[-_]?[ha]|ss)$", re.I)
_FL_PATTERNS  = [
    re.compile(r"^fl[-_]?1", re.I),
    re.compile(r"^fitc",     re.I),
    re.compile(r"^b[-_]?530", re.I),   # Accuri / BD Fortessa naming
    re.compile(r"^fl1[-_]?[ha]?$", re.I),
]


class FCSFile:
    """
    Parsed FCS file with convenient access to channel data.

    Attributes
    ----------
    metadata : dict
        All key/value pairs from the TEXT segment.
    channel_names : list of str
        Parameter names ($PnN) in acquisition order.
    data : DataFrame
        One column per channel, one row per event.
    fcs_version : str
        e.g. 'FCS3.1'
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.metadata: Dict[str, str] = {}
        self.channel_names: List[str] = []
        self.data: pd.DataFrame = pd.DataFrame()
        self.fcs_version: str = ""
        self._parse()

    # ------------------------------------------------------------------
    # Internal parsing
    # ------------------------------------------------------------------

    def _parse(self) -> None:
        with open(self.path, "rb") as f:
            raw = f.read()

        # HEADER: bytes 0-57
        header = raw[:58].decode("ascii", errors="replace")
        self.fcs_version = header[:6].strip()

        text_start = int(header[10:18].strip())
        text_end   = int(header[18:26].strip())
        data_start = int(header[26:34].strip())
        data_end   = int(header[34:42].strip())

        # TEXT segment
        text_bytes = raw[text_start:text_end + 1]
        self.metadata = self._parse_text(text_bytes)

        # DATA segment: may be overridden in TEXT
        if "$BEGINDATA" in self.metadata:
            data_start = int(self.metadata["$BEGINDATA"])
            data_end   = int(self.metadata["$ENDDATA"])

        data_bytes = raw[data_start:data_end + 1]
        self.data, self.channel_names = self._parse_data(data_bytes)

    @staticmethod
    def _parse_text(text_bytes: bytes) -> Dict[str, str]:
        """Parse the TEXT segment into a key→value dict."""
        # Delimiter is the first byte
        try:
            delim = chr(text_bytes[0])
        except IndexError:
            return {}
        text = text_bytes.decode("latin-1", errors="replace")
        parts = text.split(delim)
        # Remove empty strings; pair up key/value
        parts = [p for p in parts if p.strip()]
        meta = {}
        for i in range(0, len(parts) - 1, 2):
            meta[parts[i].strip().upper()] = parts[i + 1].strip()
        return meta

    def _parse_data(
        self, data_bytes: bytes
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Parse the DATA segment (list-mode only)."""
        meta = self.metadata
        n_params = int(meta.get("$PAR", 0))
        n_events = int(meta.get("$TOT", 0))
        data_type = meta.get("$DATATYPE", "I").upper()
        byte_order = meta.get("$BYTEORD", "4,3,2,1")

        # Endianness
        endian = ">" if byte_order.startswith("4") else "<"

        # Parameter names
        names = []
        for i in range(1, n_params + 1):
            key = f"$P{i}N"
            names.append(meta.get(key, f"P{i}"))

        # Bits per parameter
        bits = []
        for i in range(1, n_params + 1):
            b = int(meta.get(f"$P{i}B", 16))
            bits.append(b)

        if data_type == "F":
            # 32-bit float per parameter
            dtype = np.dtype(f"{endian}f4")
            n_bytes = 4 * n_params * n_events
            arr = np.frombuffer(data_bytes[:n_bytes], dtype=dtype)
            arr = arr.reshape((n_events, n_params))

        elif data_type == "D":
            # 64-bit double
            dtype = np.dtype(f"{endian}f8")
            n_bytes = 8 * n_params * n_events
            arr = np.frombuffer(data_bytes[:n_bytes], dtype=dtype)
            arr = arr.reshape((n_events, n_params))

        elif data_type == "I":
            # Integer — check if all parameters have the same bit width
            unique_bits = set(bits)
            if len(unique_bits) == 1 and list(unique_bits)[0] in (8, 16, 32):
                b = list(unique_bits)[0]
                dtype = np.dtype(f"{endian}u{b // 8}")
                n_bytes = (b // 8) * n_params * n_events
                arr = np.frombuffer(data_bytes[:n_bytes], dtype=dtype).astype(float)
                arr = arr.reshape((n_events, n_params))
            else:
                # Mixed bit widths: parse row by row
                arr = self._parse_mixed_int(data_bytes, n_params, n_events, bits, endian)

        elif data_type == "A":
            warnings.warn("ASCII data type not supported; returning empty DataFrame.")
            return pd.DataFrame(columns=names), names

        else:
            warnings.warn(f"Unknown $DATATYPE '{data_type}'; returning empty DataFrame.")
            return pd.DataFrame(columns=names), names

        # Apply $PnR range clipping (optional, matches CellQuest behaviour)
        for i, name in enumerate(names):
            r_key = f"$P{i+1}R"
            if r_key in meta:
                try:
                    r_max = float(meta[r_key])
                    arr[:, i] = np.clip(arr[:, i], 0, r_max)
                except ValueError:
                    pass

        df = pd.DataFrame(arr, columns=names)
        return df, names

    @staticmethod
    def _parse_mixed_int(
        data_bytes: bytes,
        n_params: int,
        n_events: int,
        bits: List[int],
        endian: str,
    ) -> np.ndarray:
        """Fallback parser for integer data with mixed bit widths."""
        row_bytes = sum(b // 8 for b in bits)
        arr = np.zeros((n_events, n_params), dtype=float)
        offsets = [0] + list(np.cumsum([b // 8 for b in bits[:-1]]))
        fmt_chars = {8: "B", 16: "H", 32: "I"}
        for ev in range(n_events):
            base = ev * row_bytes
            for p in range(n_params):
                nb = bits[p] // 8
                chunk = data_bytes[base + offsets[p]: base + offsets[p] + nb]
                arr[ev, p] = struct.unpack(f"{endian}{fmt_chars[bits[p]]}", chunk)[0]
        return arr

    # ------------------------------------------------------------------
    # Channel selection
    # ------------------------------------------------------------------

    def detect_channels(
        self,
        fs_channel:  Optional[str] = None,
        ss_channel:  Optional[str] = None,
        fl_channels: Optional[List[str]] = None,
    ) -> Dict[str, Optional[str]]:
        """
        Detect or validate the FS, SS, and FL channel names.

        Manual override: pass channel names as arguments (must match
        exactly a column name in self.data).  If None, auto-detection
        is attempted using common naming patterns.

        Returns
        -------
        dict with keys 'FS', 'SS', and 'FL' (list for fluorescence).
        Raises ValueError if mandatory FS or SS channels cannot be found.
        """
        available = self.channel_names

        def _find(pattern, candidates):
            for c in candidates:
                if pattern.match(c.strip()):
                    return c
            return None

        # --- Forward scatter ---
        if fs_channel is not None:
            if fs_channel not in available:
                raise ValueError(
                    f"FS channel '{fs_channel}' not found. "
                    f"Available: {available}"
                )
            fs = fs_channel
        else:
            fs = _find(_FS_PATTERNS, available)
            if fs is None:
                # Fallback: first channel
                warnings.warn(
                    "Could not auto-detect FS channel; using first channel "
                    f"'{available[0]}'. Override with fs_channel= argument."
                )
                fs = available[0]

        # --- Side scatter ---
        if ss_channel is not None:
            if ss_channel not in available:
                raise ValueError(
                    f"SS channel '{ss_channel}' not found. "
                    f"Available: {available}"
                )
            ss = ss_channel
        else:
            ss = _find(_SS_PATTERNS, available)
            if ss is None:
                warnings.warn(
                    "Could not auto-detect SS channel; using second channel "
                    f"'{available[1] if len(available) > 1 else available[0]}'. "
                    "Override with ss_channel= argument."
                )
                ss = available[1] if len(available) > 1 else available[0]

        # --- Fluorescence ---
        if fl_channels is not None:
            for ch in fl_channels:
                if ch not in available:
                    raise ValueError(
                        f"FL channel '{ch}' not found. Available: {available}"
                    )
            fl = fl_channels
        else:
            fl = []
            for pat in _FL_PATTERNS:
                for ch in available:
                    if pat.match(ch.strip()) and ch not in fl:
                        fl.append(ch)
            if not fl:
                # Keep all channels that are neither FS nor SS
                fl = [c for c in available if c not in (fs, ss)]
                if fl:
                    warnings.warn(
                        f"No fluorescence channel recognised; keeping {fl}. "
                        "Override with fl_channels= argument."
                    )

        return {"FS": fs, "SS": ss, "FL": fl}

    def get_scatter_data(
        self,
        fs_channel:  Optional[str] = None,
        ss_channel:  Optional[str] = None,
        fl_channels: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Return FS intensities, SS intensities, and FL DataFrame.

        Parameters
        ----------
        fs_channel, ss_channel : str, optional
            Explicit channel names.  If None, auto-detected.
        fl_channels : list of str, optional
            Explicit fluorescence channel names.

        Returns
        -------
        IFS_data : 1D array of shape (n_events,)
        ISS_data : 1D array of shape (n_events,)
        fl_data  : DataFrame with fluorescence columns, shape (n_events, n_fl)
        """
        ch = self.detect_channels(fs_channel, ss_channel, fl_channels)
        IFS = self.data[ch["FS"]].to_numpy(dtype=float)
        ISS = self.data[ch["SS"]].to_numpy(dtype=float)
        fl  = self.data[ch["FL"]] if ch["FL"] else pd.DataFrame(index=self.data.index)
        return IFS, ISS, fl

    def print_summary(self) -> None:
        """Print a human-readable summary of the FCS file."""
        print(f"FCS file : {self.path.name}")
        print(f"Version  : {self.fcs_version}")
        print(f"Events   : {len(self.data)}")
        print(f"Channels : {self.channel_names}")
        ch = self.detect_channels()
        print(f"  → detected FS : {ch['FS']}")
        print(f"  → detected SS : {ch['SS']}")
        print(f"  → detected FL : {ch['FL']}")
        print()
        print("Selected metadata:")
        for k in ("$CYT", "$DATE", "$BTIM", "$ETIM", "$SRC", "$SMNO"):
            if k in self.metadata:
                print(f"  {k}: {self.metadata[k]}")
