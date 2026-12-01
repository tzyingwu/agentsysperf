#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
GAIA Benchmark Adapter for AgentSysPerf
=======================================

Drives GAIA validation tasks through an AgentInvoker.

GAIA evaluates general-purpose assistants on tasks that may require:
- Multi-step reasoning and information gathering
- Web and other tool use
- Interpreting attached documents or media
- Producing a concise, exact-match answer

Set AGENTSYSPERF_GAIA_LEVEL to 1, 2, or 3 to select a difficulty level.
When unset, all validation levels are selected. Use --num-tasks to limit
either selection. For example:

    env AGENTSYSPERF_GAIA_LEVEL=1 agentsysperf run -b gaia --num-tasks 3 --model gpt-4o-mini

By default, the agent uses a Harbor Docker environment per task. If Docker or
the Docker Compose plugin is unavailable, execution falls back to local
subprocess mode with a warning. Set AGENTSYSPERF_GAIA_ENVIRONMENT=subprocess
to select local execution explicitly.
The Harbor image defaults to python:3.12-slim and can be overridden with
AGENTSYSPERF_GAIA_DOCKER_IMAGE.

Security: Subprocess mode executes model-generated shell commands locally as
the current user. Harbor mode uses a per-task Docker container but is not a
hardened sandbox; network access remains available. Keep ground-truth data,
host credentials, and sensitive mounts out of the container.

Dataset: https://huggingface.co/datasets/gaia-benchmark/GAIA
Paper: https://arxiv.org/abs/2311.12983
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shutil
import string
import subprocess
import tempfile
from inspect import signature
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from src.protocols import AgentInvoker, TaskResult, TaskSpec

logger = logging.getLogger(__name__)


_GAIA_SYSTEM_PROMPT = (
    "You are a general AI assistant. I will ask you a question. Report your "
    "thoughts, and finish your answer with the following template: FINAL "
    "ANSWER: [YOUR FINAL ANSWER]. YOUR FINAL ANSWER should be a number OR as "
    "few words as possible OR a comma separated list of numbers and/or "
    "strings. If you are asked for a number, don't use comma to write your "
    "number neither use units such as $ or percent sign unless specified "
    "otherwise. If you are asked for a string, don't use articles, neither "
    "abbreviations (e.g. for cities), and write the digits in plain text "
    "unless specified otherwise. If you are asked for a comma separated "
    "list, apply the above rules depending of whether the element to be put "
    "in the list is a number or a string."
)


class GAIAAdapter:
    """BenchmarkAdapter for GAIA validation tasks.

    Parameters
    ----------
    dataset_path : Path, optional
        Path to GAIA dataset JSONL file. If None, uses the default validation set.
    level : int, optional
        Restrict the adapter to one GAIA level (1, 2, or 3). Defaults to
        ``AGENTSYSPERF_GAIA_LEVEL`` when set.
    environment : str, optional
        ``"harbor"`` (default) or ``"subprocess"``. Defaults to
        ``AGENTSYSPERF_GAIA_ENVIRONMENT`` when set. Harbor falls back to
        subprocess when Docker or Docker Compose is unavailable.
    docker_image : str, optional
        Base image used in Harbor mode. Defaults to
        ``AGENTSYSPERF_GAIA_DOCKER_IMAGE`` or ``"python:3.12-slim"``.
    """
    name = "gaia"
    version = "0.1.0"

    def __init__(
        self,
        *,
        dataset_path: Optional[Path] = None,
        level: Optional[int] = None,
        environment: Optional[str] = None,
        docker_image: Optional[str] = None,
    ) -> None:
        configured_level = level
        if configured_level is None:
            raw_level = os.environ.get("AGENTSYSPERF_GAIA_LEVEL")
            if raw_level:
                try:
                    configured_level = int(raw_level)
                except ValueError as error:
                    raise ValueError("AGENTSYSPERF_GAIA_LEVEL must be 1, 2, or 3") from error
        if configured_level is not None and configured_level not in (1, 2, 3):
            if level is None:
                raise ValueError("AGENTSYSPERF_GAIA_LEVEL must be 1, 2, or 3")
            raise ValueError("GAIA level must be 1, 2, or 3")
        self._level = str(configured_level) if configured_level is not None else None
        self._environment_mode = (
            environment or os.environ.get("AGENTSYSPERF_GAIA_ENVIRONMENT", "harbor")
        ).strip().lower()
        if self._environment_mode not in ("subprocess", "harbor"):
            raise ValueError(
                "GAIA environment must be 'subprocess' or 'harbor' "
                "(AGENTSYSPERF_GAIA_ENVIRONMENT)"
            )
        self._docker_image = (
            docker_image
            or os.environ.get("AGENTSYSPERF_GAIA_DOCKER_IMAGE")
            or "python:3.12-slim"
        )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:@+-]*", self._docker_image):
            raise ValueError("GAIA Docker image must be a valid image reference")
        self._docker_availability: Optional[tuple[bool, str]] = None
        self._harbor_fallback_logged = False
        self._dataset_path = Path(
            dataset_path or os.environ.get("AGENTSYSPERF_GAIA_DATA")
            or Path.home() / ".agentsysperf/datasets/gaia/validation/metadata.jsonl"
        ).expanduser()

    def _check_docker_available(self) -> tuple[bool, str]:
        """Check once whether Docker and its Compose plugin are usable."""
        if self._docker_availability is not None:
            return self._docker_availability

        if shutil.which("docker") is None:
            self._docker_availability = (False, "docker CLI not found on PATH")
            return self._docker_availability

        for command in (["docker", "info"], ["docker", "compose", "version"]):
            try:
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=10, check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                self._docker_availability = (False, f"{' '.join(command)} failed: {error}")
                return self._docker_availability
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip()
                self._docker_availability = (
                    False,
                    f"{' '.join(command)} failed" + (f": {detail}" if detail else ""),
                )
                return self._docker_availability

        self._docker_availability = (True, "")
        return self._docker_availability

    # ─── BenchmarkAdapter Protocol ───────────────────────────────────

    def list_tasks(
        self,
        *,
        include: Optional[Sequence[str]] = None,
        exclude: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> Iterable[TaskSpec]:
        """Enumerate GAIA validation tasks.

        Parameters
        ----------
        include : list of str, optional
            Task IDs to include.
        exclude : list of str, optional
            Task IDs to exclude.
        limit : int, optional
            Maximum number of tasks to return.

        Yields
        ------
        TaskSpec
            One legal reasoning task.
        """
        if limit is not None and limit <= 0:
            return
        if not self._dataset_path.is_file():
            if self._dataset_path.name != "metadata.jsonl":
                raise FileNotFoundError(
                    f"GAIA validation metadata not found at {self._dataset_path}. "
                    "Set AGENTSYSPERF_GAIA_DATA to an existing metadata.jsonl file."
                )
            from src.benchmarks.gaia.download import download

            try:
                self._dataset_path = download(self._dataset_path.parent)
            except Exception as error:
                raise RuntimeError(
                    f"GAIA dataset is missing at {self._dataset_path} and automatic "
                    "download failed. Request access and accept the terms at "
                    "https://huggingface.co/datasets/gaia-benchmark/GAIA, install "
                    "huggingface_hub with `pip install huggingface_hub`, then "
                    "authenticate with HF_TOKEN or `hf auth login`."
                ) from error
        with self._dataset_path.open(encoding="utf-8") as source:
            count = 0
            for line in source:
                if not line.strip():
                    continue
                data = json.loads(line)
                task_id = str(data["task_id"])
                level = str(data.get("Level", ""))
                if self._level is not None and level != self._level:
                    continue
                if include and task_id not in include:
                    continue
                if exclude and task_id in exclude:
                    continue
                answer = data.get("Final answer")
                if answer is None or str(answer).strip() == "" or (
                    isinstance(answer, float) and not math.isfinite(answer)
                ):
                    raise ValueError(f"GAIA task {task_id} has no ground truth; only validation tasks are supported")
                attachment = data.get("file_name")
                attachment_path = None
                if isinstance(attachment, str) and attachment:
                    files_dir = (self._dataset_path.parent / "files").resolve()
                    attachment_path = (files_dir / attachment).resolve()
                    if not attachment_path.is_relative_to(files_dir):
                        raise ValueError(f"GAIA task {task_id} attachment escapes the files directory")
                yield TaskSpec(
                    id=task_id,
                    instruction=f"{_GAIA_SYSTEM_PROMPT}\n\n{data['Question']}",
                    difficulty=level,
                    expects_internet=True,
                    extra={
                        "level": level,
                        "ground_truth": str(answer),
                        "attachment_path": str(attachment_path) if attachment_path else None,
                    },
                )
                count += 1
                if limit is not None and count >= limit:
                    return

    def run_task(
        self,
        task: TaskSpec,
        *,
        agent_invoker: AgentInvoker,
        on_step: Optional[Any] = None,
        run_context: Optional[Any] = None,
    ) -> TaskResult:
        """Run one GAIA task through the configured agent invoker.

        Parameters
        ----------
        task : TaskSpec
            The legal reasoning task to run.
        agent_invoker : AgentInvoker
            Handle to invoke the agent.
        on_step : callable, optional
            Callback for progress updates.

        Returns
        -------
        TaskResult
            Result with the answer's official-style exact-match verdict.
        """
        logger.info("Running GAIA task %s (level %s)", task.id, task.difficulty)
        try:
            attachment = task.extra.get("attachment_path")
            if attachment and not Path(attachment).is_file():
                raise FileNotFoundError(f"GAIA task {task.id} attachment not found: {attachment}")
            from src.benchmarks.terminal_bench.environment import StandaloneEnvironment

            with tempfile.TemporaryDirectory(prefix="agentsysperf-gaia-") as temporary_dir:
                work_dir = Path(temporary_dir)
                harbor_mode = self._environment_mode == "harbor"
                if harbor_mode:
                    docker_available, reason = self._check_docker_available()
                    if not docker_available:
                        harbor_mode = False
                        if not self._harbor_fallback_logged:
                            logger.warning(
                                "Harbor requested but Docker is unavailable (%s); "
                                "falling back to local subprocess execution",
                                reason,
                            )
                            self._harbor_fallback_logged = True
                harbor_task_path = work_dir / "harbor-task"
                harbor_environment = None
                answer_path = "gaia_answer.txt"

                if harbor_mode:
                    from src.benchmarks.terminal_bench.harbor_environment import (
                        HarborEnvironmentAdapter,
                    )

                    self._write_harbor_task(harbor_task_path)
                    if attachment:
                        attachment_dir = harbor_task_path / "tests" / "attachments"
                        attachment_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(attachment, attachment_dir / Path(attachment).name)
                    harbor_environment = HarborEnvironmentAdapter(
                        task_path=harbor_task_path,
                        session_id=task.id,
                    )
                    environment = harbor_environment
                    answer_path = "/tmp/agentsysperf-gaia/gaia_answer.txt"
                else:
                    environment = StandaloneEnvironment(work_dir=work_dir)

                instruction = task.instruction
                if attachment and not harbor_mode:
                    attachment_dir = work_dir / "attachments"
                    attachment_dir.mkdir()
                    attachment_name = Path(attachment).name
                    shutil.copy2(attachment, attachment_dir / attachment_name)
                    instruction += f"\n\nThe task attachment is at attachments/{attachment_name}."
                elif attachment:
                    instruction += (
                        f"\n\nThe task attachment is at /tests/attachments/{Path(attachment).name}."
                    )
                instruction += f"\n\nWrite your final answer to {answer_path}, then submit."

                try:
                    if harbor_environment is not None:
                        asyncio.run(harbor_environment.start())
                        setup_result = asyncio.run(
                            harbor_environment.exec("mkdir -p /tmp/agentsysperf-gaia")
                        )
                        if setup_result.return_code != 0:
                            raise RuntimeError("Could not create the GAIA container workspace")

                    invoke_kwargs = {
                        "environment": environment,
                        "metadata": {"task_id": task.id, "level": task.difficulty},
                        "session_hint": task.id,
                    }
                    if run_context is not None and "run_context" in signature(agent_invoker.invoke).parameters:
                        invoke_kwargs["run_context"] = run_context
                    response = agent_invoker.invoke(instruction, **invoke_kwargs)
                    if not isinstance(response, (str, dict)):
                        if getattr(response, "error", None):
                            raise RuntimeError(response.error)
                        if not getattr(response, "submitted", False):
                            raise RuntimeError("Agent did not submit the GAIA task")
                        if harbor_environment is not None:
                            answer_result = asyncio.run(
                                harbor_environment.exec(f"cat {answer_path}")
                            )
                            if answer_result.return_code != 0:
                                raise FileNotFoundError("Agent did not write gaia_answer.txt")
                            response = answer_result.stdout
                        else:
                            answer_file = work_dir / answer_path
                            if not answer_file.is_file():
                                raise FileNotFoundError("Agent did not write gaia_answer.txt")
                            response = answer_file.read_text(encoding="utf-8")
                finally:
                    if harbor_environment is not None:
                        asyncio.run(harbor_environment.stop())
            if isinstance(response, dict):
                response = response.get("response", response.get("answer"))
            if not isinstance(response, str):
                raise TypeError("GAIA invoker must return an answer string or a response/answer mapping")
            answer = self._extract_final_answer(response)
            passed = self._score_answer(answer, task.extra["ground_truth"])
            return TaskResult(
                task_id=task.id,
                passed=passed,
                reward=float(passed),
                extra={"agent_answer": answer, "ground_truth": task.extra["ground_truth"]},
            )
        except Exception as error:
            logger.exception("GAIA task %s failed", task.id)
            return TaskResult(task_id=task.id, passed=False, error=f"{type(error).__name__}: {error}")

    def teardown(self) -> None:
        """No persistent resources to release at the adapter level."""
        pass

    def _write_harbor_task(self, task_path: Path) -> None:
        """Create the minimal Harbor task definition used for one GAIA task."""
        environment_dir = task_path / "environment"
        tests_dir = task_path / "tests"
        environment_dir.mkdir(parents=True, exist_ok=True)
        tests_dir.mkdir(parents=True, exist_ok=True)
        (task_path / "task.toml").write_text(
            'version = "1.0"\n'
            "[task]\n"
            'name = "agentsysperf/gaia-validation"\n'
            'description = "GAIA validation task execution"\n'
            "[environment]\n"
            f"docker_image = {json.dumps(self._docker_image)}\n"
            "cpus = 2\n"
            "memory_mb = 4096\n"
            "[verifier]\n"
            'environment_mode = "separate"\n',
            encoding="utf-8",
        )
        (task_path / "instruction.md").write_text(
            "Execute one GAIA validation task.\n", encoding="utf-8",
        )
        (tests_dir / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (environment_dir / "Dockerfile").write_text(
            f"FROM {self._docker_image}\n"
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            "bash ca-certificates curl git wget && rm -rf /var/lib/apt/lists/*\n"
            "WORKDIR /workspace\n",
            encoding="utf-8",
        )

    # ─── Internal Helpers ────────────────────────────────────────────

    @staticmethod
    def _extract_final_answer(response: str) -> str:
        matches = re.findall(r"FINAL ANSWER:\s*(.+)", response, re.IGNORECASE)
        if matches:
            return matches[-1].strip(" \t*_`").strip(".").strip(" \t*_`")
        return response.strip()

    @staticmethod
    def _is_float(value: str) -> bool:
        try:
            float(value)
            return True
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _normalize_number(value: str) -> float:
        for character in "$%,":
            value = value.replace(character, "")
        try:
            return float(value)
        except ValueError:
            return float("inf")

    @staticmethod
    def _normalize_string(value: str, *, remove_punctuation: bool) -> str:
        value = re.sub(r"\s", "", value).lower()
        if remove_punctuation:
            value = value.translate(str.maketrans("", "", string.punctuation))
        return value

    def _score_answer(self, answer: str, ground_truth: str) -> bool:
        if self._is_float(ground_truth):
            return self._normalize_number(answer) == float(ground_truth)
        if "," in ground_truth or ";" in ground_truth:
            answers = re.split(r"[,;]", answer)
            expected = re.split(r"[,;]", ground_truth)
            if len(answers) != len(expected):
                return False
            return all(
                self._normalize_number(actual) == float(target)
                if self._is_float(target)
                else self._normalize_string(actual, remove_punctuation=False)
                == self._normalize_string(target, remove_punctuation=False)
                for actual, target in zip(answers, expected)
            )
        return self._normalize_string(answer, remove_punctuation=True) == self._normalize_string(
            ground_truth, remove_punctuation=True
        )
