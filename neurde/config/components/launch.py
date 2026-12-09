# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the launch configs: the machine, the tracker and the Slurm job of a run.

The configs say how and where an app launches a run. They are separate because the
campaign launchers, :mod:`neurde.runtime.resume` and the tracker factory read them, and
run_models embeds them as ``launch:``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TrackerConfig(BaseModel):
    """The experiment tracker settings under ``launch.tracker`` (W&B or MLflow)."""

    model_config = ConfigDict(extra="forbid")

    # Whether the run logs to the tracker. When false, no backend starts whatever
    # ``backend`` says.
    enabled: bool = False
    # The tracker library, ``wandb`` or ``mlflow``. ``none`` logs nowhere. It applies
    # only when ``enabled`` is true.
    backend: Literal["wandb", "mlflow", "none"] = "none"
    # The W&B project, and the experiment name in MLflow.
    project: str = "neurde"
    # The W&B team or user that owns the run. ``None`` takes the default account of W&B.
    # MLflow ignores it.
    entity: str | None = None
    # The name of the run in the tracker. ``None`` lets the app name it.
    run_name: str | None = None
    # Groups related runs in W&B. ``None`` lets the app choose, from the case id and, in
    # training, the experiment name. MLflow ignores it.
    group: str | None = None
    # The W&B tags of the run. An empty list lets the app add its own, such as the case
    # id. MLflow ignores it.
    tags: list[str] = Field(default_factory=list)
    # Whether the tracker logs Plotly figures as interactive HTML. False logs them as
    # static images.
    interactive_plots: bool = False
    # MLflow (password via ``MLFLOW_TRACKING_PASSWORD`` when username is set).
    tracking_uri: str | None = None
    # Whether MLflow skips the check of the TLS certificate, for a server with a
    # self-signed one. The tracker sets ``MLFLOW_TRACKING_INSECURE_TLS``.
    insecure_tls: bool = False
    # The MLflow user name. The tracker sets ``MLFLOW_TRACKING_USERNAME`` from it.
    # ``None`` sets none.
    username: str | None = None


class DistributedConfig(BaseModel):
    """
    The process layout of a run, for torchrun or SLURM.

    The layout is not physics. Select it from ``configs/distributed/``.
    """

    model_config = ConfigDict(extra="forbid")

    # Whether the run starts a process group of several ranks. A launcher environment
    # with several ranks starts one even when this is false.
    is_distributed: bool = False
    # Whether Slurm started the run. When true, the Slurm variables are copied into the
    # ``torchrun`` ones first.
    is_slurm: bool = False
    # The process-group backend. ``auto`` takes ``nccl`` on a CUDA device (the name that
    # ROCm builds use too) and ``gloo`` on any other device. ``mpi`` needs a torch built
    # with MPI.
    backend: Literal["auto", "nccl", "gloo", "mpi"] = "auto"


class SlurmLaunchConfig(BaseModel):
    """
    The SLURM submission parameters of a launch preset.

    When ``LaunchConfig.slurm`` is present, the sweep runner dispatches trials through
    the submit script of the machine and does not run them locally. The bash script
    remains the source of truth for the environment setup of the machine.
    """

    model_config = ConfigDict(extra="forbid")

    # The submit script, relative to the repository root. The launcher runs it with
    # ``bash`` from there. The script names the machine.
    script: str = "slurm_scripts/submit_perlmutter.sh"
    # The number of nodes, passed as ``--nodes``.
    nodes: int = 1
    # The GPUs on each node, passed as ``--gpus-per-node``. ``None`` passes 1.
    gpus_per_node: int | None = None
    # The CPUs of each task, passed as ``--cpus-per-task``. ``None`` passes nothing, and
    # the script's default applies.
    cpus_per_task: int | None = None
    # The walltime of the job in Slurm format, passed as ``--time``. The presets write
    # ``HH:MM:SS``.
    time: str = "04:00:00"
    # The walltime of a job array, passed as ``--array-hours``. A bare number is hours.
    # ``None`` passes nothing.
    array_hours: str | None = None
    # The Slurm partition, passed as ``--partition``. ``None`` takes ``queue``, and then
    # the script's default.
    partition: str | None = None
    # The Slurm quality of service, passed as ``--qos``. ``None`` passes nothing, and
    # the script's default applies.
    qos: str | None = None
    # The Slurm account to charge, passed as ``--account``. ``None`` passes nothing, and
    # the script's default applies.
    account: str | None = None
    # The Slurm job name, passed as ``--job-name``. ``None`` joins the name of the
    # campaign target and the trial id.
    job_name: str | None = None
    # Jobs one run is split over (a run longer than one allocation): the first starts
    # the run, each later one resumes it (``paths.resume_from``) when the one before
    # has ended well.
    repeat: int = Field(default=1, ge=1)
    # The alternative to ``partition``, used as ``--partition`` when ``partition`` is
    # ``None``.
    queue: str | None = None
    # Whether the submit script checks the run with ``neurde.apps.check`` before it
    # submits, as ``--preflight``. ``None`` keeps the script's default, which is off.
    preflight: bool | None = None
    # The seconds between two looks for the result file of a trial, while the sweep
    # runner waits for it.
    poll_interval_s: float = 30.0
    # The seconds the sweep runner waits for the result file before it records a
    # ``timeout``. ``None`` waits without end.
    timeout_s: float | None = None
    # The environment variables that the launcher adds to the environment of the submit
    # command.
    extra_env: dict[str, str] = Field(default_factory=dict)


class LaunchConfig(BaseModel):
    """The launch settings: device, seed, data loading, tracker and Slurm job."""

    model_config = ConfigDict(extra="forbid")

    # The device type of the run, ``cuda``, ``cpu`` or ``mps``. ``mps`` has no float64,
    # so it needs ``precision.dtype=torch.float32``. A ``cuda`` process takes its device
    # index from its local rank.
    device: str = "cuda"
    # The seed of the torch (CPU and CUDA) and NumPy generators, set at launch. Python's
    # ``random`` stays unseeded.
    seed: int = 2025
    # Whether to compile the solver and the trained model with ``torch.compile``. False
    # runs them eagerly. The class default is false, for a config built without a preset.
    # Every preset in ``configs/launch/`` sets true.
    compile: bool = False
    # The loader worker processes. 0 loads in the main process.
    num_data_workers: int = 4
    # The batches that each loader worker prefetches. It applies when
    # ``num_data_workers`` is above 0.
    num_prefetch: int = 2
    # The most that one split of a rollout may take, held whole on the device, in GiB.
    # 0 reads every batch from the file. On a small grid the file reads, the collation
    # and the host-to-device copies are most of a step.
    resident_data_gib: float = Field(default=2.0, ge=0)
    # Mid-train valid/test batch size. null keeps the train dataloader batch size.
    # The eval recipe's ``dataset.batch_size`` applies only to eval_* tasks.
    eval_batch_size: int | None = Field(default=None, ge=1)
    # The fraction of the free memory of the device that the plan of the training
    # micro-batches can fill. No preset sets it, so ``launch.memory_scale=<x>`` is the
    # one way to change it.
    memory_scale: float = 0.6
    # The most samples in one training micro-batch. ``None`` sets no bound, so the free
    # memory alone sets the split.
    train_micro_batch_size: int | None = Field(default=None, ge=1)
    # The experiment tracker of the run, off by default.
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    # Optional SLURM submission params. Null = run locally.
    # Selected via configs/launch/<preset>.yaml that includes a slurm: block.
    slurm: SlurmLaunchConfig | None = None

    @property
    def resident_data_bytes(self) -> int:
        """The resident-data budget, in bytes."""
        return int(self.resident_data_gib * 2**30)
