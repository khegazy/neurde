# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The blessed fakes: stand-ins for systems outside neurde (tests/README.md rule 1).

Only boundaries neurde does not own belong here (an experiment-tracking service, Slurm,
MPI, the wall clock, the network), and only as far as a test needs to observe what neurde
sent across them. A fake of a neurde type is a real object built through
`tests.support` instead.
"""

from __future__ import annotations

import logging
import socket
import subprocess
import sys
import tempfile
import types
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import kaleido
import matplotlib.figure
import plotly.graph_objects
import psutil
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from neurde.campaigns.common.results import RunResult, write_run_result
from neurde.logging.trackers.base import ExperimentTracker, TableCell
from neurde.simulation import walltime
from neurde.viz.figures.backends import plotly as plotly_backend
from PIL import Image
from tests.support.optimal_grid import derive_optimal_grid_for
from torch._dynamo.utils import counters
from torch.nn.parallel import DistributedDataParallel

if TYPE_CHECKING:
    from wandb.apis.public import Run


class RecordingTracker(ExperimentTracker):
    """An experiment-tracking backend (W&B, MLflow) that remembers what it was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.metrics: list[dict[str, Any]] = []
        self.calls: list[tuple[dict[str, Any], int | None, str | None]] = []
        self.run_scalars: dict[str, Any] = {}
        self.run_config: dict[str, float | int | str] = {}
        self.figures: list[tuple[str, int | None]] = []
        self.figure_libraries: list[str] = []
        self.tables: dict[str, tuple[list[str], list[list[TableCell]]]] = {}
        self.finished = False

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """Remember *metrics* (`metrics`) and the whole call (`calls`: with its
        step)."""
        self.metrics.append(dict(metrics))
        self.calls.append((dict(metrics), step, step_metric))

    def log_figure(
        self,
        figure: matplotlib.figure.Figure | plotly.graph_objects.Figure | Image.Image,
        key: str,
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        del step_metric
        self.figures.append((key, step))
        self.figure_libraries.append(type(figure).__module__.split(".")[0])

    def log_table(
        self,
        key: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[TableCell]],
    ) -> None:
        self.tables[key] = (list(columns), [list(row) for row in rows])

    def log_run_scalars(self, metrics: dict[str, Any]) -> None:
        self.run_scalars.update(metrics)

    def log_run_config(self, values: Mapping[str, float | int | str]) -> None:
        self.run_config.update(values)

    def finish(self) -> None:
        self.finished = True


@contextmanager
def single_rank_process_group() -> Generator[None, None, None]:
    """
    A real ``torch.distributed`` group of one process, for code that reduces across
    ranks.

    The gloo backend on a file store in a private directory: rank 0 of world size 1, so
    ``all_reduce`` is the identity but the production reduction, and the checks that a
    group exists, run for real. The group is destroyed on exit.
    """
    with tempfile.TemporaryDirectory() as directory:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{Path(directory) / 'store'}",
            rank=0,
            world_size=1,
        )
        try:
            yield
        finally:
            dist.destroy_process_group()


def one_rank_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Set the environment that ``torchrun`` gives rank 0 of a world of one.

    The rendezvous address is the loopback with a free port, so ``init_process`` can start
    a real group in one process.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    for name, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
    }.items():
        monkeypatch.setenv(name, value)


def other_ranks_report[T](
    monkeypatch: pytest.MonkeyPatch, others: Callable[[T], Sequence[T]]
) -> None:
    """
    Make the rollout's cross-rank gather see more ranks than the one process there is.

    The gather is the collective over the process group (`gather_across_ranks`); here
    it returns this rank's value followed by what *others* makes of it, so a test can
    ask what the run reports when other ranks did the same work, or different work.
    """
    monkeypatch.setattr(
        "neurde.simulation.rollout_state.gather_across_ranks",
        lambda value, *, world_size: [value, *others(value)],
    )


def spy_on_all_reduce(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """
    Record the tensors handed to ``torch.distributed.all_reduce``, still reducing them.

    The reduction runs for real (on `single_rank_process_group`); the returned list
    holds a copy of each call's input, so a test can say how many reductions a step
    made and what they carried.
    """
    calls: list[torch.Tensor] = []
    real_all_reduce = dist.all_reduce

    def recording(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        calls.append(tensor.detach().clone())
        return real_all_reduce(tensor, *args, **kwargs)

    monkeypatch.setattr(dist, "all_reduce", recording)
    return calls


def tensor_host_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """
    Record every read of a tensor's value onto the host, still performing it.

    ``item``, ``tolist``, ``bool()``, ``float()``, ``int()`` and ``__index__`` each wait
    for the device on a GPU. torch is the external system, so its methods are wrapped:
    the returned list holds the name of each call, in order, and a test says how many a
    stretch of code made.
    """
    calls: list[str] = []
    for name in ("item", "tolist", "__bool__", "__float__", "__int__", "__index__"):

        def recording(
            self: torch.Tensor,
            *args: Any,
            _name: str = name,
            _real: Callable[..., Any] = getattr(torch.Tensor, name),
            **kwargs: Any,
        ) -> Any:
            calls.append(_name)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, recording)
    return calls


def slurm_remaining_seconds(
    monkeypatch: pytest.MonkeyPatch, seconds: float
) -> list[float]:
    """
    Make Slurm report *seconds* left in the job's allocation.

    Slurm is an external system: its end time arrives as an environment variable that
    the walltime guard turns into a remaining-seconds reading. The fake replaces that
    reading (`neurde.simulation.walltime.remaining_slurm_seconds`) so a test can say the
    allocation is nearly over (small *seconds*, a preempt) or far from it. The returned
    list holds every reading the guard took, so a test can say the guard ran.
    """
    readings: list[float] = []

    def remaining() -> float:
        readings.append(float(seconds))
        return readings[-1]

    monkeypatch.setattr(walltime, "remaining_slurm_seconds", remaining)
    return readings


def slurm_unreachable_after(
    monkeypatch: pytest.MonkeyPatch, readings: int
) -> list[float]:
    """
    Make Slurm answer *readings* times, then fail: a fault that surfaces mid-rollout.

    The walltime guard reads the allocation at every step, so the rollout dies on the
    main thread with its files open and (async writer) its worker thread running. The
    returned list holds the readings that were answered.
    """
    answered: list[float] = []

    def remaining() -> float:
        if len(answered) >= readings:
            raise ConnectionError("slurm controller unreachable")
        answered.append(1.0e9)
        return answered[-1]

    monkeypatch.setattr(walltime, "remaining_slurm_seconds", remaining)
    return answered


def slurm_expires_after_steps(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    """
    Make the allocation run out as the rollout finishes its *steps*-th accepted step.

    The walltime guard reads Slurm twice per accepted step (between steps, then right
    after the step), so the allocation is far from over for the first ``2 * steps - 2``
    readings and over from the next on: the rollout is preempted after exactly *steps*
    steps, with its checkpoint at that step.
    """
    readings = iter(range(1, 10**9))

    def remaining() -> float:
        return 1.0e9 if next(readings) < 2 * steps - 1 else 0.0

    monkeypatch.setattr(walltime, "remaining_slurm_seconds", remaining)


def plotly_without_a_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Make the headless browser Kaleido drives fail to start, as a machine without Chrome.

    Static export goes through Kaleido and a browser, an external system; this replaces
    the setup step where a missing install shows up.
    """

    def no_browser() -> None:
        raise RuntimeError("no chrome")

    monkeypatch.setattr(plotly_backend, "ensure_kaleido", no_browser)


@dataclass
class KaleidoCalls:
    """What Plotly sent across the Kaleido boundary, in order: ``("start", {})`` and
    ``("stop", {})`` of the shared browser, and ``("image", opts)`` for every image
    asked for, ``opts`` being the format, size and scale of the request."""

    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def named(self, name: str) -> list[dict[str, Any]]:
        return [opts for event, opts in self.events if event == name]


def plotly_with_a_recorded_kaleido(monkeypatch: pytest.MonkeyPatch) -> KaleidoCalls:
    """
    Replace the browser Kaleido drives by a recorder: starting and stopping its server
    and every image request are remembered, and an image is a few placeholder bytes.

    The browser is an external system; a test with this fake sees how Plotly's backend
    uses it (one start for a session, the format and scale it asks for) without one.
    """
    calls = KaleidoCalls()

    def start(*args: Any, **kwargs: Any) -> None:
        calls.events.append(("start", {}))

    def stop(*args: Any, **kwargs: Any) -> None:
        calls.events.append(("stop", {}))

    def image(fig: Any, opts: Mapping[str, Any], **kwargs: Any) -> bytes:
        calls.events.append(("image", dict(opts)))
        return b"image"

    monkeypatch.setattr(plotly_backend, "ensure_kaleido", lambda: None)
    monkeypatch.setattr(kaleido, "start_sync_server", start)
    monkeypatch.setattr(kaleido, "stop_sync_server", stop)
    monkeypatch.setattr(kaleido, "calc_fig_sync", image)
    return calls


def saved_figures(monkeypatch: pytest.MonkeyPatch) -> list[matplotlib.figure.Figure]:
    """
    Remember every matplotlib figure handed to ``Figure.savefig``, still saving it.

    A backend writes a PNG and closes the figure, so a test never holds what was drawn.
    matplotlib is an external library: ``Figure.savefig`` is wrapped so the real file is
    written and the figure (axes, images, meshes, lines, text; a closed figure keeps
    them) is appended to the returned list, in the order saved.
    """
    figures: list[matplotlib.figure.Figure] = []
    real_savefig = matplotlib.figure.Figure.savefig

    def recording(self: matplotlib.figure.Figure, *args: Any, **kwargs: Any) -> None:
        figures.append(self)
        real_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", recording)
    return figures


def slurm_job_id(monkeypatch: pytest.MonkeyPatch, job_id: str) -> None:
    """
    Run as Slurm job *job_id*: the scheduler names a job through ``SLURM_JOB_ID``.

    Slurm is an external system, so the environment it hands a process is faked here, in
    one place, for what reads the id (per-job log directories, provenance records).
    """
    monkeypatch.setenv("SLURM_JOB_ID", job_id)


def nvtx_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """
    Record the NVTX ranges neurde opens and closes, in order, as ``push <name>`` /
    ``pop``.

    The profiler is an external system, so ``torch.cuda.nvtx`` is replaced by a
    recorder: no range reaches a tool, and a test reads the stages a run went through.
    """
    calls: list[str] = []
    monkeypatch.setattr(
        torch.cuda.nvtx, "range_push", lambda name: calls.append(f"push {name}")
    )
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: calls.append("pop"))
    return calls


def cuda_visible_devices(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """
    Make the machine show *count* CUDA devices to the process.

    The device runtime is an external system, so what it reports is faked in one place:
    ``torch.cuda.device_count`` (the count every GPU-binding rule starts from). A
    machine's own binding rules are the environment's, set with ``MACHINE`` through
    ``monkeypatch.setenv``.
    """
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)


def ddp_wrapped(model: nn.Module) -> DistributedDataParallel:
    """
    *model* wrapped in a real CPU ``DistributedDataParallel``.

    Only valid inside `single_rank_process_group`: the group is the real gloo group of
    one process, so the wrapper is the production one (its ``require_backward_grad_sync``
    switch, its ``.module``), not a stand-in for it.
    """
    return DistributedDataParallel(model)


type _MemoryReading = Callable[[torch.device], float]


def device_memory(monkeypatch: pytest.MonkeyPatch, *, used: float, free: float) -> None:
    """
    Make the device report *used* and *free* memory (GiB), whatever the hardware has.

    Device memory is hardware, so the readings the trainer's memory accounting takes
    (``neurde.utils.memory.get_used_memory`` / ``get_free_memory``) are replaced where
    each caller imported them. Both readings are constant, so a measured footprint (the
    difference of two readings) is zero; a test that needs one hands the trainer's
    accessor the *before* reading itself.
    """
    readings: dict[str, _MemoryReading] = {
        "get_used_memory": lambda _device: float(used),
        "get_free_memory": lambda _device: float(free),
    }
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("neurde.") or module is None:
            continue
        for attribute, reading in readings.items():
            if hasattr(module, attribute):
                monkeypatch.setattr(module, attribute, reading)


def cuda_memory(
    monkeypatch: pytest.MonkeyPatch,
    *,
    host_used: float,
    host_total: float,
    gpu_used: float,
    gpu_total: float,
    allocated: float,
    reserved: float,
) -> None:
    """
    Make the host and a CUDA device report these memory figures (GiB), without a GPU.

    The figures are what ``psutil`` and the CUDA driver tell. ``neurde.utils.memory``
    reads them through those two libraries, so each is replaced where it is read.
    """
    gib = 1024**3
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(used=host_used * gib, total=host_total * gib),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device: ((gpu_total - gpu_used) * gib, gpu_total * gib),
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: allocated * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved * gib)


@dataclass
class DynamoGraphs:
    """What ``torch.compile`` captured of the code it was handed
    (:func:`dynamo_graphs`)."""

    sizes: list[int] = field(default_factory=list)
    """The node count of every graph captured, in order: one graph per compiled region,
    and one more for each recompile and each side of a graph break."""
    breaks: dict[str, int] = field(default_factory=dict)
    """The graph breaks, by reason, once the block has ended."""


@contextmanager
def dynamo_graphs(monkeypatch: pytest.MonkeyPatch) -> Generator[DynamoGraphs]:
    """
    ``torch.compile`` as Dynamo alone, for the length of the block.

    Dynamo captures each graph and the graph runs eagerly, so what the compiled code
    splits into and how often it is traced again is read without a compiler toolchain
    (Inductor needs a C++ compiler, which a CI machine or a laptop may not have).
    """
    graphs = DynamoGraphs()
    compile_: Any = torch.compile

    def capture(gm: torch.fx.GraphModule, example_inputs: Any, **kwargs: Any) -> Any:
        graphs.sizes.append(len(gm.graph.nodes))
        return gm.forward

    with monkeypatch.context() as patch:
        patch.setattr(
            torch,
            "compile",
            lambda *args, **kwargs: compile_(*args, **{**kwargs, "backend": capture}),
        )
        torch._dynamo.reset()
        counters.clear()
        try:
            yield graphs
        finally:
            graphs.breaks = dict(counters["graph_break"])
            torch._dynamo.reset()


def recording_tracker(monkeypatch: pytest.MonkeyPatch) -> RecordingTracker:
    """A `RecordingTracker` standing where W&B / MLflow would: the backend a logger
    whose tracking is on builds (``neurde.logging.experiment.tracker_from_config``) hands
    back this one, so a real trainer's metrics land in it."""
    tracker = RecordingTracker()
    monkeypatch.setattr(
        "neurde.logging.experiment.tracker_from_config",
        lambda *args, **kwargs: tracker,
    )
    return tracker


class FakeWandbSummary(dict[str, float]):
    """A W&B run's ``summary``: a dict that counts how many times it was ``update``d."""

    def __init__(self, values: Mapping[str, float] | None = None) -> None:
        super().__init__(values or {})
        self.updates = 0

    def update(self, values: Any = (), /, **kwargs: float) -> None:
        """Merge *values* and count the call."""
        super().update(values, **kwargs)
        self.updates += 1


class FakeWandbConfig(dict[str, Any]):
    """A W&B run's ``config``: a dict whose ``update`` is told whether a changed value
    is allowed (a change without it is an error, as in the SDK)."""

    def update(
        self,
        values: Any = (),
        /,
        *,
        allow_val_change: bool = False,
        **kwargs: float | str,
    ) -> None:
        """Merge *values*; a different value for a key already set needs
        *allow_val_change*."""
        merged = dict(values, **kwargs)
        for key, value in merged.items():
            if key in self and self[key] != value and not allow_val_change:
                raise ValueError(
                    f"config value {key!r} changed without allow_val_change"
                )
        super().update(merged)


def as_wandb_run(run: FakeWandbRun) -> Run:
    """*run*, the stand-in for W&B's service object, where neurde takes the SDK's run."""
    return cast("Run", run)


class FakeWandbRun:
    """
    A Weights & Biases run, as neurde sees one: an external service's object.

    It is both the live run a tracker writes to (``define_metric``, ``summary``,
    ``step``, ``finish``) and the finished run an analysis reads back (``history`` /
    ``scan_history`` over *rows*, ``summary``, ``id`` / ``name`` / ``group`` / ``tags`` /
    ``url`` / ``state``), so one stand-in serves a training run and a campaign export.
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, float]] = (),
        summary: Mapping[str, float] | None = None,
        *,
        run_id: str = "abc123",
        name: str = "w128_b1e15",
        group: str | None = "cylinder_learned_closure_G_scaling",
        tags: Sequence[str] = ("scaling", "phase:cooldown"),
        state: str = "finished",
    ) -> None:
        self.id = run_id
        self.name = name
        self.group = group
        self.url = f"https://wandb.ai/test/neurde/runs/{run_id}"
        self.tags = list(tags)
        self.state = state
        self.step = 0
        self.finished = False
        self.summary = FakeWandbSummary(summary)
        self.config = FakeWandbConfig()
        self.defined: list[tuple[str, str | None]] = []
        self._rows = [dict(row) for row in rows]

    def define_metric(self, key: str, step_metric: str | None = None) -> None:
        """Record the x-axis definition of *key*."""
        self.defined.append((key, step_metric))

    def finish(self) -> None:
        """Mark the run finished."""
        self.finished = True

    def scan_history(
        self, keys: Sequence[str] | None = None
    ) -> Iterator[dict[str, float]]:
        """Every history row, in order (*keys* is accepted and ignored, as a scan)."""
        del keys
        yield from self._rows

    def history(
        self,
        samples: int = 500,
        keys: Sequence[str] | None = None,
        pandas: bool = True,
    ) -> object:
        """The history rows (only *keys* and ``_step``), a DataFrame unless *pandas*
        off."""
        del samples
        rows = self._rows
        if keys:
            rows = [{k: row[k] for k in ("_step", *keys) if k in row} for row in rows]
        if pandas:
            import pandas as pd

            return pd.DataFrame.from_records(rows)
        return rows


class FakeWandbTable:
    """``wandb.Table``: the columns and the rows it was built from."""

    def __init__(self, columns: Sequence[str], data: Sequence[Sequence[Any]]) -> None:
        self.columns = list(columns)
        self.data = [list(row) for row in data]


@dataclass
class WandbSpy:
    """What neurde sent to the W&B module: every ``init`` and every ``log`` call."""

    inits: list[dict[str, object]] = field(default_factory=list)
    logged: list[tuple[dict[str, object], int | None]] = field(default_factory=list)
    run: FakeWandbRun | None = None


def fake_wandb(
    monkeypatch: pytest.MonkeyPatch, run: FakeWandbRun | None = None
) -> WandbSpy:
    """
    Install a ``wandb`` module whose ``init`` / ``log`` are recorded, and return the
    spy.

    W&B is a network service, so the module neurde imports is replaced in
    ``sys.modules`` (``wandb.init`` hands back *run*, or a fresh `FakeWandbRun` named
    and grouped as the call asked; ``wandb.run`` is the active run, ``None`` before an
    ``init`` unless *run* is given). Everything neurde's own tracker does with it,
    ``init`` kwargs, ``define_metric`` calls, the summary, each ``log(payload, step)``,
    is read from the returned `WandbSpy`.
    """
    spy = WandbSpy(run=run)
    module = types.ModuleType("wandb")

    def init(**kwargs: object) -> FakeWandbRun:
        spy.inits.append(dict(kwargs))
        tags = kwargs.get("tags")
        spy.run = run or FakeWandbRun(
            name=str(kwargs.get("name") or "run"),
            group=None if kwargs.get("group") is None else str(kwargs["group"]),
            tags=list(tags) if isinstance(tags, (list, tuple)) else [],
            state="running",
        )
        module.__dict__["run"] = spy.run
        return spy.run

    def log(payload: Mapping[str, object], step: int | None = None) -> None:
        spy.logged.append((dict(payload), step))

    class Settings:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    module.__dict__.update(
        init=init, log=log, run=run, Settings=Settings, Table=FakeWandbTable
    )
    monkeypatch.setitem(sys.modules, "wandb", module)
    return spy


def reset_rank_filters() -> None:
    """
    Remove the rank filters ``NeurdeProcessLog.attach_rank_filter`` put on root handlers.

    The filter marks itself with a private ``_neurde_marker`` attribute (it is how the
    attach stays idempotent) and there is no public detach, so the one place that
    reads it is here.
    """
    for handler in logging.getLogger().handlers:
        handler.filters[:] = [
            f for f in handler.filters if not getattr(f, "_neurde_marker", False)
        ]


@pytest.fixture
def rank_filters_reset() -> Iterator[None]:
    """Run a test that attaches a rank filter, then drop the filters it left behind."""
    yield
    reset_rank_filters()


@dataclass
class NevergradSpy:
    """What neurde told the Nevergrad optimizer: the loss of every ``tell``."""

    losses: list[float] = field(default_factory=list)


def fake_nevergrad(monkeypatch: pytest.MonkeyPatch) -> NevergradSpy:
    """
    Install a ``nevergrad`` module whose optimizer proposes empty candidates, and return
    the spy.

    Nevergrad is an optional third-party library (the ``hyperopt`` extra), so the module
    neurde imports is replaced in ``sys.modules``. Its ``RandomSearch`` asks for a
    candidate with no parameters. Each loss that neurde tells it is read from the returned
    `NevergradSpy`.
    """
    spy = NevergradSpy()

    class Candidate:
        value: tuple[tuple[object, ...], dict[str, object]] = ((), {})

    class RandomState:
        def seed(self, seed: int) -> None:
            del seed

    class Parametrization:
        random_state = RandomState()

    class RandomSearch:
        def __init__(self, *, parametrization: object, budget: int, **kwargs: object):
            del parametrization, budget, kwargs
            self.parametrization = Parametrization()

        def ask(self) -> Candidate:
            return Candidate()

        def tell(self, candidate: Candidate, loss: float) -> None:
            del candidate
            spy.losses.append(loss)

    module = types.ModuleType("nevergrad")

    class Scalar:
        def __init__(self, *, lower: float, upper: float) -> None:
            self.bounds = (lower, upper)

        def set_integer_casting(self) -> Scalar:
            return self

    module.__dict__["p"] = types.SimpleNamespace(
        Instrumentation=lambda **entries: entries,
        Choice=lambda values: tuple(values),
        Scalar=Scalar,
    )
    module.__dict__["optimizers"] = types.SimpleNamespace(RandomSearch=RandomSearch)
    monkeypatch.setitem(sys.modules, "nevergrad", module)
    return spy


def fake_trial_process(
    monkeypatch: pytest.MonkeyPatch,
    objective_for: Callable[[Mapping[str, str]], float],
    fails: Callable[[Mapping[str, str]], bool] = lambda overrides: False,
    reports_no_value: Callable[[Mapping[str, str]], bool] = lambda overrides: False,
) -> list[list[str]]:
    """
    Make every trial a sweep submits finish at once, scoring what it was asked to run.

    A trial is a subprocess (a training run, or a Slurm submission) the sweep's
    `TrialRunner` starts through ``subprocess.run``; that boundary is replaced where
    the launcher imported it. The runner itself is the real one: it builds the command,
    "runs" it, and reads the `RunResult` the trial left in its run directory. Here the
    fake trial parses the command's ``key=value`` overrides, writes a completed result
    whose objective is ``objective_for(overrides)`` (so ``paths.run_dir`` is in it) under
    ``paths.run_dir``, and reports a Slurm job id on stdout.

    A trial for which ``fails(overrides)`` holds writes a failed result instead. A trial
    for which ``reports_no_value(overrides)`` holds completes but reports no objective
    and no metrics.

    Returns the list of commands run, in order, for a test that asks what was launched.
    """
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        commands.append(list(command))
        overrides = dict(
            item.split("=", 1) for item in command if "=" in item and "--" not in item
        )
        objective = None if reports_no_value(overrides) else objective_for(overrides)
        write_run_result(
            RunResult(
                status="failed" if fails(overrides) else "completed",
                objective=objective,
                metrics={} if objective is None else {"best_valid_loss": objective},
                run_dir=overrides["paths.run_dir"],
            )
        )
        return subprocess.CompletedProcess(
            command, 0, stdout="Submitted batch job 4242\n", stderr=""
        )

    monkeypatch.setattr("neurde.campaigns.common.launchers.subprocess.run", run)
    return commands


def fake_crashing_trial_process(
    monkeypatch: pytest.MonkeyPatch, *, returncode: int = 1, stderr: str = ""
) -> list[list[str]]:
    """
    Make every trial a sweep launches exit with *returncode* and write no result (a run
    that dies before it has anything to report).

    The runner is the real one, as for `fake_trial_process`; only the subprocess it
    starts is replaced. Returns the commands run, in order.
    """
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        commands.append(list(command))
        return subprocess.CompletedProcess(
            command, returncode, stdout="", stderr=stderr
        )

    monkeypatch.setattr("neurde.campaigns.common.launchers.subprocess.run", run)
    return commands


def fake_slurm_submission(
    monkeypatch: pytest.MonkeyPatch, *, silent_after: int | None = None
) -> list[list[str]]:
    """
    Make every job a campaign submits to Slurm return at once with the next job id
    (``1001``, ``1002``, ...) and write no result, as a job that is still queued. After
    *silent_after* submissions the wrapper prints no job id.

    The runner is the real one; only the ``sbatch`` wrapper it starts is replaced.
    Returns the commands run, in order.
    """
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        commands.append(list(command))
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                ""
                if silent_after is not None and len(commands) > silent_after
                else f"Submitted batch job {1000 + len(commands)}\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("neurde.campaigns.common.launchers.subprocess.run", run)
    return commands


def fake_slurm_queue(
    monkeypatch: pytest.MonkeyPatch,
    *,
    queue: Mapping[str, tuple[str, str]] | None = None,
    accounting: Mapping[str, str] | None = None,
    squeue_exists: bool = True,
    sacct_exists: bool = True,
    squeue_error: str | None = None,
    on_ask: Callable[[], None] | None = None,
) -> list[list[str]]:
    """
    Make the Slurm commands that a campaign asks about its jobs answer from two tables.

    ``squeue`` knows the jobs of *queue*, each as ``(state, reason)``, and exits 1 with
    Slurm's message for any other. ``sacct`` knows the jobs of *accounting*, each as its
    state text (``CANCELLED by 1000`` keeps its detail), and prints nothing for any
    other. ``squeue`` without ``--jobs`` lists *queue* as ``id|state`` lines, as it does
    for the jobs of a user, and with *squeue_error* it exits 1 with that message. With
    ``squeue_exists`` or ``sacct_exists`` false the command is not on the path, as on a
    machine with no Slurm. *on_ask* runs before each command answers,
    for a job that writes its result while the campaign asks.

    The query code is the real one; only the ``subprocess.run`` it starts the two
    commands with is replaced. Any other command goes to the ``subprocess.run`` that was
    in place before, so that it composes with `fake_slurm_submission`. Returns the
    commands asked, in order.
    """
    commands: list[list[str]] = []
    in_queue = dict(queue or {})
    accounted = dict(accounting or {})
    previous = subprocess.run

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if command[0] not in ("squeue", "sacct"):
            return previous(command, **kwargs)
        commands.append(list(command))
        if on_ask is not None:
            on_ask()
        listed = next((x for x in command if x.startswith("--jobs=")), None)
        if command[0] == "squeue":
            if not squeue_exists:
                raise FileNotFoundError("squeue")
            if listed is None:
                if squeue_error is not None:
                    return subprocess.CompletedProcess(command, 1, "", squeue_error)
                return subprocess.CompletedProcess(
                    command,
                    0,
                    "".join(f"{job}|{state}\n" for job, (state, _) in in_queue.items()),
                    "",
                )
            wanted = listed.split("=", 1)[1]
            if wanted in in_queue:
                state, reason = in_queue[wanted]
                return subprocess.CompletedProcess(
                    command, 0, f"{state}|{reason}\n", ""
                )
            return subprocess.CompletedProcess(
                command, 1, "", "slurm_load_jobs error: Invalid job id specified\n"
            )
        if not sacct_exists:
            raise FileNotFoundError("sacct")
        wanted = next(x for x in command if x.startswith("--jobs=")).split("=", 1)[1]
        lines = [
            f"{job}|{accounted[job]}" for job in wanted.split(",") if job in accounted
        ]
        return subprocess.CompletedProcess(command, 0, "\n".join(lines) + "\n", "")

    monkeypatch.setattr("neurde.campaigns.common.slurm_queue.subprocess.run", run)
    return commands


def fake_optimize_grid_process(
    monkeypatch: pytest.MonkeyPatch, *, returncode: int = 0, stderr: str = ""
) -> list[list[str]]:
    """
    The `optimize_grid` processes the grid planner starts, each run in this process (a
    process that imports torch costs seconds), and recorded.

    With a non-zero *returncode* the process derives nothing and dies with *stderr*.
    Any other command goes to the real `subprocess.run`.
    """
    commands: list[list[str]] = []
    real_run = subprocess.run

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if command[1:3] != ["-m", "neurde.apps.optimize_grid"]:
            return real_run(command, **kwargs)
        commands.append(command)
        if returncode == 0:
            overrides = [x for x in command[3:] if not x.startswith("hydra.run.dir=")]
            derive_optimal_grid_for(overrides)
        return subprocess.CompletedProcess(command, returncode, "", stderr)

    monkeypatch.setattr("neurde.campaigns.grid.plan.subprocess.run", run)
    return commands
