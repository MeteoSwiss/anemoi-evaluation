"""A forecast source run in a worker process behind its own launcher, its frames streamed back over a socket.

Messages are a JSON header followed by raw arrays, so the two processes share no pickled objects and the worker may
import other anemoi packages than the evaluation, such as the anemoi-core its checkpoint was trained with.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import importlib
import json
import logging
import math
import os
import socket
import struct
import subprocess
import sys
import traceback
from collections.abc import Iterator
from collections.abc import Sequence

import numpy as np
import torch

LOG = logging.getLogger(__name__)
DEFAULT_FACTORY = "anemoi.evaluation.sources.anemoi_inference:InferenceForecastSource"
# above the descriptors shell scripts commonly use
CHILD_FD = 100
# not `-m`: the package imports this module, which would then run as a second copy
_ENTRY = f"import sys; from {__name__} import main; sys.exit(main())"
_LENGTH = struct.Struct("!Q")


class WorkerError(RuntimeError):
    """An error raised in the worker process."""


def send(sock: socket.socket, header: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
    """Send `header` and `arrays` as one message."""
    arrays = {name: np.ascontiguousarray(array) for name, array in (arrays or {}).items()}
    specs = [{"name": name, "dtype": array.dtype.str, "shape": list(array.shape)} for name, array in arrays.items()]
    data = json.dumps({**header, "arrays": specs}, default=str).encode()
    sock.sendall(_LENGTH.pack(len(data)) + data)
    for array in arrays.values():
        sock.sendall(memoryview(array.reshape(-1)).cast("B"))


def _read(sock: socket.socket, size: int) -> bytearray:
    buffer = bytearray(size)
    view, done = memoryview(buffer), 0
    while done < size:
        count = sock.recv_into(view[done:])
        if count == 0:
            raise EOFError("the other process closed the connection")
        done += count
    return buffer


def receive(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray]]:
    """The next message's header and arrays."""
    (size,) = _LENGTH.unpack(_read(sock, _LENGTH.size))
    header = json.loads(_read(sock, size))
    arrays = {}
    for spec in header.pop("arrays"):
        dtype, shape = np.dtype(spec["dtype"]), tuple(spec["shape"])
        arrays[spec["name"]] = np.frombuffer(_read(sock, dtype.itemsize * math.prod(shape)), dtype).reshape(shape)
    return header, arrays


def _raise(header: dict) -> None:
    if header.get("type") == "error":
        kind = ValueError if header["kind"] == "ValueError" else WorkerError
        raise kind(f"forecaster worker: {header['message']}")


class ForecastWorker:
    """The client side: starts the worker, builds `factory(**kwargs)` there and requests its frames."""

    def __init__(self, kwargs: dict, launcher: Sequence[str] = (), factory: str = DEFAULT_FACTORY) -> None:
        self.broken: str | None = None
        ours, theirs = socket.socketpair()
        child = fcntl.fcntl(theirs.fileno(), fcntl.F_DUPFD, CHILD_FD)
        command = [*launcher, sys.executable, "-c", _ENTRY, "--fd", str(child)]
        try:
            self.process = subprocess.Popen(command, pass_fds=(child,))
        finally:
            theirs.close()
            os.close(child)
        self.socket = ours
        try:
            send(ours, {"op": "start", "factory": factory, "kwargs": kwargs})
            header, arrays = self._receive()
        except BaseException:
            self.close()
            raise
        self.info = header
        self.latitudes, self.longitudes = arrays["latitudes"], arrays["longitudes"]

    def _receive(self) -> tuple[dict, dict[str, np.ndarray]]:
        try:
            header, arrays = receive(self.socket)
        except (EOFError, OSError) as error:
            try:
                code = self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                code = None
            raise WorkerError(f"the forecaster worker stopped (exit code {code}), see its log above") from error
        _raise(header)
        return header, arrays

    def call(self, op: str, **arguments: object) -> dict:
        """Run `op` in the worker and return its answer."""
        self._send({"op": op, **arguments})
        return self._receive()[0]

    def _send(self, header: dict) -> None:
        if self.broken is not None:
            raise WorkerError(f"the forecaster worker is unusable: {self.broken}")
        try:
            send(self.socket, header)
        except OSError as error:
            self.broken = f"it stopped (exit code {self.process.poll()})"
            raise WorkerError(f"the forecaster worker stopped (exit code {self.process.poll()})") from error

    def frames(
        self,
        init_time: datetime.datetime,
        lead_time: datetime.timedelta,
        variables: list[str],
        initial: list[str] | None = None,
    ) -> Iterator[tuple[datetime.timedelta, list[str], np.ndarray]]:
        """`(lead time, variables, data)` of the worker's frames, the lead-0 frame of `initial` first; the worker
        computes its next frame while this one is used and waits on the socket for it to be read."""
        request = {"init_time": init_time.isoformat(), "lead_time": lead_time.total_seconds(), "variables": variables}
        self._send({"op": "frames", **request, "initial": initial})
        finished = False
        try:
            while True:
                header, arrays = self._receive()
                if header["type"] == "end":
                    finished = True
                    return
                yield datetime.timedelta(seconds=header["lead_time"]), header["variables"], arrays["data"]
        finally:
            if not finished:
                self.broken = f"a frame stream from {init_time} was not read to its end"
                self.close()

    def close(self) -> None:
        """Stop the worker."""
        if self.process.poll() is None:
            try:
                send(self.socket, {"op": "close"})
            except OSError:
                pass
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _anemoi_models() -> str:
    """The version and directory of the `anemoi.models` this process imports."""
    try:
        import anemoi.models
    except ImportError:  # only with stand-in models, as in the CPU test suite: a real checkpoint needs anemoi-models
        return "not installed"
    return f"{getattr(anemoi.models, '__version__', 'unknown')} {list(anemoi.models.__path__)[0]}"


def _source_info(source: object) -> tuple[dict, dict[str, np.ndarray]]:
    """What the client needs to know about the worker's source, and its grid."""
    from anemoi.evaluation.sources.anemoi_inference import recorded_variables_metadata
    from anemoi.evaluation.sources.temporal_downscaler import bound_variables

    if source.multi_dataset:
        raise ValueError(f"the forecaster has the datasets {source.dataset_names}, only one is supported so far")
    name = source.dataset_name
    recorded = recorded_variables_metadata(source._recorded_metadata, name)
    info = {
        "type": "ready",
        "task": source.task,
        "variables": list(source.variables),
        "prognostic": bound_variables(source.runner, name),
        "recorded": {variable: entry for variable, entry in recorded.items() if variable in source.typed_variables},
        "describe": source.describe(),
        "anemoi_models": _anemoi_models(),
    }
    return info, {"latitudes": source.grid.latitudes, "longitudes": source.grid.longitudes}


def _serve(sock: socket.socket, source: object, header: dict) -> None:
    op = header["op"]
    if op == "frames":
        init_time = datetime.datetime.fromisoformat(header["init_time"])
        lead_time = datetime.timedelta(seconds=header["lead_time"])
        cpu = torch.device("cpu")
        if header["initial"]:
            frame = source.initial_frame(init_time, header["initial"], cpu)
            send(sock, {"type": "frame", "lead_time": 0.0, "variables": frame.variables}, {"data": frame.data.numpy()})
        for frame in source.frames(init_time, lead_time, header["variables"], cpu):
            lead = frame.lead_time.total_seconds()
            send(sock, {"type": "frame", "lead_time": lead, "variables": frame.variables}, {"data": frame.data.numpy()})
        send(sock, {"type": "end"})
    elif op == "lead_times":
        lead_time = datetime.timedelta(seconds=header["lead_time"])
        leads, (calls, _) = source.lead_times(lead_time), source.model_calls(lead_time)
        send(sock, {"type": "ok", "lead_times": [lead.total_seconds() for lead in leads], "model_calls": calls})
    elif op == "check_init_times":
        dates = [datetime.datetime.fromisoformat(date) for date in header["init_times"]]
        source.check_init_times(dates, datetime.timedelta(seconds=header["lead_time"]))
        send(sock, {"type": "ok"})
    elif op == "provenance":
        send(sock, {"type": "ok", "provenance": source.provenance()})
    else:
        raise ValueError(f"unknown request {op!r}")


def _error(sock: socket.socket, error: BaseException) -> None:
    LOG.error("%s", traceback.format_exc())
    send(sock, {"type": "error", "kind": type(error).__name__, "message": f"{type(error).__name__}: {error}"})


def main(argv: list[str] | None = None) -> int:
    """Serve one client on the socket `--fd` until it closes it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s forecaster %(levelname)s %(name)s: %(message)s")
    sock = socket.socket(fileno=args.fd)
    source = None
    try:
        header, _ = receive(sock)
        try:
            module, name = header["factory"].split(":")
            source = getattr(importlib.import_module(module), name)(**header["kwargs"])
            info, arrays = _source_info(source)
        except Exception as error:
            _error(sock, error)
            return 1
        send(sock, info, arrays)
        while True:
            header, _ = receive(sock)
            if header["op"] == "close":
                return 0
            try:
                _serve(sock, source, header)
            except (EOFError, ConnectionError):
                raise
            except Exception as error:
                _error(sock, error)
    except (EOFError, ConnectionError):
        return 0
    finally:
        if source is not None:
            source.close()
        sock.close()


if __name__ == "__main__":
    sys.exit(main())
