"""Public free-lens-control transport and per-seed accounting for Titan L3."""
from __future__ import annotations

import base64
import http.client
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit
import zlib

import numpy as np

from environment import HERE
from .column_types import Commands, Frame

BUDGET = 3000.0
TIME_LIMIT = 5400.0
PUBLIC = frozenset(("info", "state", "nominal", "hidden_parameters", "set_lens",
                    "set_deflector", "set_specimen", "set_ht_offset", "acquire"))


class LimitReached(Exception):
    """Stop without discarding the last valid submission."""


def cost(exposure_s, binning):
    if not math.isfinite(exposure_s) or exposure_s <= 0 or binning not in (1, 2, 4, 8, 16):
        raise ValueError("Invalid exposure or binning.")
    return max(1, math.floor(exposure_s / 5 + 1e-9)) / math.sqrt(binning)


def block_cost(steps):
    return math.fsum(cost(s.commands.exposure_ms / 1000, s.commands.binning) for s in steps)


class HttpColumn:
    """Speak the official ColumnClient POST protocol. Do not retry charged calls."""

    def __init__(self, url):
        u = urlsplit(url)
        if u.scheme != "http" or not u.hostname or u.path not in ("", "/") or u.query or u.fragment:
            raise ValueError("Expected an HTTP column server URL such as http://127.0.0.1:8790")
        self.host, self.port = u.hostname, u.port or 8790

    def request(self, method, timeout, **args):
        if method not in PUBLIC:
            raise ValueError("Unsupported column method")
        con = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            payload = json.dumps(dict(method=method, args=args), allow_nan=False).encode()
            con.request("POST", "/call", payload, {"Content-Type": "application/json"})
            response = con.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Column server returned HTTP {response.status}")
            data = json.loads(response.read())
        finally:
            con.close()
        if not data.get("ok"):
            raise RuntimeError(data.get("error", "Column request failed"))
        result = data["result"]
        if method == "acquire":
            raw = zlib.decompress(base64.b64decode(result.pop("image_b64")))
            result["image"] = np.frombuffer(raw, "<u4").reshape(result.pop("shape"))
        return result


class PracticeColumn:
    """Optional practice adapter. It is unreachable in an HTTP run."""

    def __init__(self, seed):
        if not 0 <= seed < 1000:
            raise ValueError("--local is restricted to practice seeds 0 through 999.")
        import os
        here = HERE
        for root in [os.environ.get("EDMORE"), here / "third_party" / "EDMORE",
                     *(parent / "EDMORE" for parent in (here, *here.parents))]:
            if root:
                vendor = Path(root) / "vendor" / "talos-twin"
                if (vendor / "tem_twin3" / "column_oracle").is_dir():
                    sys.path.insert(0, str(vendor))
                    break
        try:
            from tem_twin3.column_oracle import ColumnOracle
        except ImportError as exc:
            raise ImportError("Set EDMORE to the official EDMORE checkout to use --local.") from exc
        self.device = ColumnOracle("L3", seed)

    def request(self, method, timeout, **args):
        if method not in PUBLIC:
            raise ValueError("Unsupported column method")
        if method == "info":
            return self.device.state()
        return getattr(self.device, method)(**args)


class ColumnSession:
    """Track commands locally, plus separate image and full-acquisition counters."""

    def __init__(self, transport, seed, budget, limit, clock=time.monotonic):
        self.transport = transport
        self.clock, self.start = clock, clock()
        self.deadline = self.start + min(limit, TIME_LIMIT)
        self.budget = min(budget, BUDGET)
        self.seed = seed
        self.on_charge = None
        self.column = self
        info = self.request("info")
        if (info["level"], info["seed"]) != ("L3", seed):
            raise ValueError("The server level or seed does not match the requested run.")
        if info.get("budget") is not None:
            self.budget = min(self.budget, float(info["budget"]))
        left = min(float(info.get("time_limit_s") or TIME_LIMIT), limit, TIME_LIMIT)
        self.deadline = self.start + left - float(info.get("elapsed_s", 0))
        # Reserve time for an in-flight call, checkpoint replacement and teardown.
        # Scale down proportionally for short practice and resumed sessions.
        self.reserve_s = min(60., max(.25, (self.deadline - self.start) * .05))
        self.used = float(info.get("budget_used", 0))
        self.counter = SimpleNamespace(used=int(info["acquisitions"]), limit=None)
        if self.counter.used and "budget_used" not in info:
            raise ValueError("No full-acquisition total for this already-used column.")
        self._nominal = self.request("nominal")
        self._hidden = self.request("hidden_parameters")
        self._state = None

    @property
    def seconds_left(self):
        return self.deadline - self.clock()

    def is_set(self):
        # Compatible with stop events checked by the optical optimizer.
        if self.seconds_left <= self.reserve_s:
            raise LimitReached("time reserve reached")
        return False

    def request(self, method, **kwargs):
        left = self.seconds_left
        reserve = 0. if method in ("info", "nominal", "hidden_parameters") else self.reserve_s
        if left <= reserve:
            raise LimitReached("no time left for another call")
        return self.transport.request(method, max(0.001, left - max(reserve, min(0.2, left / 4))), **kwargs)

    def info(self):
        return dict(level="L3", seed=self.seed, acquisitions=self.counter.used, budget_used=self.used)

    def state(self):
        if self._state is None:
            self._state = self.request("state")
            self.commands = Commands.from_state(self._state)
        return self._state

    def nominal(self):
        return self._nominal

    def hidden_parameters(self):
        return self._hidden

    def move_lens(self, name, value):
        if self.commands.lenses[name] != value:
            self.request("set_lens", name=name, excitation=value)
            self.commands.lenses[name] = value

    def apply_commands(self, cmd):
        """Restore public controls without an extra exposure."""
        for name, value in cmd.lenses.items():
            self.move_lens(name, value)
        for name, (x, y) in cmd.deflectors.items():
            if self.commands.deflectors[name] != (x, y):
                self.request("set_deflector", name=name, x=x, y=y)
        if self.commands.specimen != cmd.specimen:
            self.request("set_specimen", inserted=cmd.specimen)
        if self.commands.ht_volts != cmd.ht_volts:
            self.request("set_ht_offset", volts=cmd.ht_volts)
        # Never mutate the commands attached to an archived frame.
        self.commands = Commands(dict(cmd.lenses), dict(cmd.deflectors), cmd.specimen, cmd.ht_volts,
                                 cmd.exposure_ms, cmd.binning)

    def acquire(self, cmd):
        exposure = cmd.exposure_ms / 1000.0
        charge = cost(exposure, cmd.binning)
        if self.used + charge > self.budget + 1e-9:
            raise LimitReached("full-acquisition budget reached")
        self.apply_commands(cmd)
        try:
            shot = self.request("acquire", exposure_s=exposure, binning=cmd.binning)
        except (OSError, http.client.HTTPException, RuntimeError, ValueError):
            # A transport failure can happen after the server charged a shot.
            if self.seconds_left > 0.5:
                info = self.request("info")
                after = int(info["acquisitions"])
                charged = charge * (after - self.counter.used)
                self.counter.used = after
                self.used = float(info.get("budget_used", self.used + charged))
                if self.on_charge:
                    self.on_charge()
            raise
        shot = {} if shot is None else shot
        expected = self.used + charge
        self.used = float(shot.get("budget_used", expected))
        self.counter.used += 1
        if self.on_charge:
            self.on_charge()
        if not math.isclose(self.used, expected, abs_tol=1.1e-6) or not math.isclose(
                float(shot.get("cost", charge)), charge, abs_tol=1e-6):
            raise RuntimeError("Server and client disagree on acquisition cost.")
        return Frame("L3", self.seed, self.counter.used, None, cmd, {"image": shot.get("image")})
