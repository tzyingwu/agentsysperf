#=========================== begin_copyright_notice ============================
#
# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: Apache-2.0
#
#============================ end_copyright_notice =============================

"""
GAIA Benchmark Adapter Tests for AgentSysPerf
============================================

Tests GAIA validation task selection, scoring, attachments, and downloads.

Exercises the shared invoker and run driver with fixture data and mocked
model responses.
"""

import json
import sys
from types import SimpleNamespace

import pytest

from src.agent_loops.litellm_invoker import LiteLLMAgentInvoker
from src.benchmarks.gaia.adapter import GAIAAdapter
from src.benchmarks.gaia.download import download
from src.run_driver import RunConfig, _build_adapter_and_tasks, _build_invoker, run_benchmark
from src.storage.sqlite_store import SQLiteResultStore


@pytest.fixture
def dataset(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text("\n".join(json.dumps(task) for task in [
        {"task_id": "one", "Question": "What is 2 + 2?", "Level": "1", "Final answer": "4"},
        {"task_id": "two", "Question": "What color?", "Level": "2", "Final answer": "blue"},
    ]))
    return metadata


class FakeInvoker:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, instruction, **kwargs):
        self.calls.append((instruction, kwargs))
        return self.response


class FakeTerminalInvoker(FakeInvoker):
    def invoke(self, instruction, **kwargs):
        self.calls.append((instruction, kwargs))
        work_dir = kwargs["environment"].work_dir
        attachment_dir = work_dir / "attachments"
        self.attachments = {
            path.name: path.read_text() for path in attachment_dir.iterdir()
        } if attachment_dir.exists() else {}
        (work_dir / "gaia_answer.txt").write_text(self.response)
        return SimpleNamespace(submitted=True, error=None)


def test_list_tasks_filters_and_limits(dataset):
    adapter = GAIAAdapter(dataset_path=dataset)
    tasks = list(adapter.list_tasks(include=["two"], limit=1))
    assert [task.id for task in tasks] == ["two"]
    assert tasks[0].category == ""
    assert tasks[0].difficulty == "2"
    assert tasks[0].extra["level"] == "2"


def test_list_tasks_filters_by_task_id(dataset):
    adapter = GAIAAdapter(dataset_path=dataset)
    assert [task.id for task in adapter.list_tasks(include=["one"])] == ["one"]
    assert [task.id for task in adapter.list_tasks(exclude=["two"])] == ["one"]


def test_run_driver_tasks_remain_task_ids(dataset):
    cfg = RunConfig(
        benchmark="gaia",
        tasks=["2"],
        adapter_kwargs={"dataset_path": dataset},
    )
    with pytest.raises(ValueError, match=r"GAIA task\(s\) not found"):
        _build_adapter_and_tasks(cfg)


def test_run_driver_defaults_to_all_gaia_tasks(dataset, monkeypatch):
    monkeypatch.delenv("AGENTSYSPERF_GAIA_LEVEL", raising=False)
    cfg = RunConfig(benchmark="gaia", adapter_kwargs={"dataset_path": dataset})
    _, tasks = _build_adapter_and_tasks(cfg)
    assert [task.id for task in tasks] == ["one", "two"]


def test_run_driver_defaults_to_all_tasks_in_selected_level(dataset, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_GAIA_LEVEL", "2")
    cfg = RunConfig(benchmark="gaia", adapter_kwargs={"dataset_path": dataset})
    _, tasks = _build_adapter_and_tasks(cfg)
    assert [task.id for task in tasks] == ["two"]


def test_run_driver_combines_gaia_level_env_with_task_ids(dataset, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_GAIA_LEVEL", "2")
    cfg = RunConfig(
        benchmark="gaia",
        tasks=["two"],
        adapter_kwargs={"dataset_path": dataset},
    )
    adapter, tasks = _build_adapter_and_tasks(cfg)
    assert isinstance(adapter, GAIAAdapter)
    assert [task.id for task in tasks] == ["two"]


def test_adapter_level_filter(dataset):
    tasks = list(GAIAAdapter(dataset_path=dataset, level=2).list_tasks())
    assert [task.id for task in tasks] == ["two"]
    assert all(task.difficulty == "2" for task in tasks)


def test_adapter_level_environment_validation(dataset, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_GAIA_LEVEL", "4")
    with pytest.raises(ValueError, match="AGENTSYSPERF_GAIA_LEVEL"):
        GAIAAdapter(dataset_path=dataset)


def test_missing_dataset_automatically_downloads(tmp_path, monkeypatch):
    dataset_path = tmp_path / "validation" / "metadata.jsonl"

    def fake_download(output_dir):
        output_dir.mkdir(parents=True)
        dataset_path.write_text(json.dumps({
            "task_id": "downloaded", "Question": "Question", "Level": "1",
            "Final answer": "answer",
        }))
        return dataset_path

    monkeypatch.setattr("src.benchmarks.gaia.download.download", fake_download)
    tasks = list(GAIAAdapter(dataset_path=dataset_path).list_tasks())
    assert [task.id for task in tasks] == ["downloaded"]


def test_missing_dataset_download_error_has_access_hint(tmp_path, monkeypatch):
    def failed_download(_output_dir):
        raise RuntimeError("HF_TOKEN unavailable")

    monkeypatch.setattr("src.benchmarks.gaia.download.download", failed_download)
    adapter = GAIAAdapter(dataset_path=tmp_path / "validation" / "metadata.jsonl")
    with pytest.raises(RuntimeError, match="huggingface.co/datasets/gaia-benchmark/GAIA"):
        list(adapter.list_tasks())


def test_missing_custom_dataset_path_does_not_download(tmp_path, monkeypatch):
    def unexpected_download(_output_dir):
        pytest.fail("a custom-named metadata file should not trigger an implicit download")

    monkeypatch.setattr("src.benchmarks.gaia.download.download", unexpected_download)
    adapter = GAIAAdapter(dataset_path=tmp_path / "custom.jsonl")
    with pytest.raises(FileNotFoundError, match="AGENTSYSPERF_GAIA_DATA"):
        list(adapter.list_tasks())


def test_task_instruction_uses_gaia_run_prompt(dataset):
    task = next(iter(GAIAAdapter(dataset_path=dataset).list_tasks()))
    assert task.instruction.startswith("You are a general AI assistant. I will ask you a question.")
    assert task.instruction.endswith("\n\nWhat is 2 + 2?")
    assert "neither abbreviations (e.g. for cities)" in task.instruction


def test_run_scores_final_answer(dataset):
    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    task = next(iter(adapter.list_tasks()))
    invoker = FakeTerminalInvoker("Working it out.\nFINAL ANSWER: 4")
    result = adapter.run_task(task, agent_invoker=invoker)
    assert result.passed is True
    assert result.reward == 1.0
    assert result.extra["agent_answer"] == "4"
    assert invoker.calls[0][1]["session_hint"] == "one"
    assert "4" not in invoker.calls[0][0]


def test_wrong_answer_fails(dataset):
    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    task = next(iter(adapter.list_tasks()))
    result = adapter.run_task(task, agent_invoker=FakeTerminalInvoker("FINAL ANSWER: 5"))
    assert result.passed is False
    assert result.reward == 0.0


def test_missing_ground_truth_is_rejected(dataset):
    dataset.write_text(json.dumps({"task_id": "test", "Question": "Question", "Level": "1"}))
    adapter = GAIAAdapter(dataset_path=dataset)
    with pytest.raises(ValueError, match="ground truth"):
        list(adapter.list_tasks())


@pytest.mark.parametrize("answer,expected,matched", [
    ("$1,000", "1000", True),
    ("Paris!", "paris", True),
    ("a, 2", "A;2", True),
    ("a, 3", "A;2", False),
    ("a", "a,b", False),
])
def test_scoring(answer, expected, matched):
    assert GAIAAdapter()._score_answer(answer, expected) is matched


def test_extract_final_answer():
    assert GAIAAdapter()._extract_final_answer("thinking\n**FINAL ANSWER: 4.**") == "4"


def test_attachment_available_to_custom_invoker(dataset):
    files = dataset.parent / "files"
    files.mkdir()
    (files / "question.txt").write_text("hello")
    dataset.write_text(json.dumps({
        "task_id": "file", "Question": "Read the file", "Final answer": "hello",
        "file_name": "question.txt",
    }))
    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    task = next(iter(adapter.list_tasks()))
    invoker = FakeTerminalInvoker("FINAL ANSWER: hello")
    assert adapter.run_task(task, agent_invoker=invoker).passed
    assert invoker.attachments == {"question.txt": "hello"}
    assert "attachments/question.txt" in invoker.calls[0][0]


def test_missing_attachment_is_an_execution_error(dataset):
    dataset.write_text(json.dumps({
        "task_id": "file", "Question": "Read", "Final answer": "hello", "file_name": "missing.txt",
    }))
    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    result = adapter.run_task(next(iter(adapter.list_tasks())), agent_invoker=FakeInvoker("hello"))
    assert "attachment not found" in result.error


def test_attachment_cannot_escape_dataset(dataset):
    dataset.write_text(json.dumps({
        "task_id": "file", "Question": "Read", "Final answer": "hello", "file_name": "../secret",
    }))
    with pytest.raises(ValueError, match="escapes"):
        list(GAIAAdapter(dataset_path=dataset).list_tasks())


def test_harbor_environment_runs_task_and_uploads_attachment(dataset, monkeypatch):
    from src.benchmarks.terminal_bench.environment import EnvironmentResult

    files = dataset.parent / "files"
    files.mkdir()
    (files / "question.txt").write_text("hello")
    dataset.write_text(json.dumps({
        "task_id": "file", "Question": "Read the file", "Final answer": "hello",
        "file_name": "question.txt",
    }))
    captured = {}

    class FakeHarborEnvironment:
        def __init__(self, *, task_path, session_id):
            self.task_path = task_path
            captured["session_id"] = session_id
            captured["task_config"] = (task_path / "task.toml").read_text()
            captured["dockerfile"] = (task_path / "environment" / "Dockerfile").read_text()

        async def start(self):
            captured["attachment"] = (
                self.task_path / "tests" / "attachments" / "question.txt"
            ).read_text()
            captured["started"] = True

        async def exec(self, command, **kwargs):
            captured.setdefault("commands", []).append(command)
            if command.startswith("cat "):
                return EnvironmentResult(stdout="FINAL ANSWER: hello", return_code=0)
            return EnvironmentResult(return_code=0)

        async def stop(self):
            captured["stopped"] = True

    monkeypatch.setattr(
        "src.benchmarks.terminal_bench.harbor_environment.HarborEnvironmentAdapter",
        FakeHarborEnvironment,
    )

    class SubmittedInvoker:
        def invoke(self, instruction, **kwargs):
            captured["instruction"] = instruction
            captured["environment"] = kwargs["environment"]
            return SimpleNamespace(submitted=True, error=None)

    adapter = GAIAAdapter(dataset_path=dataset, environment="harbor")
    monkeypatch.setattr(adapter, "_check_docker_available", lambda: (True, ""))
    task = next(iter(adapter.list_tasks()))
    result = adapter.run_task(task, agent_invoker=SubmittedInvoker())

    assert result.passed is True
    assert captured["attachment"] == "hello"
    assert captured["started"] is True
    assert captured["stopped"] is True
    assert "/tests/attachments/question.txt" in captured["instruction"]
    assert captured["session_id"] == "file"
    assert 'name = "agentsysperf/gaia-validation"' in captured["task_config"]
    assert 'docker_image = "python:3.12-slim"' in captured["task_config"]
    assert "FROM python:3.12-slim" in captured["dockerfile"]
    assert "apt-get install" in captured["dockerfile"]
    assert any(command.startswith("cat /tmp/agentsysperf-gaia/")
               for command in captured["commands"])


def test_environment_defaults_to_harbor_and_validates_mode(dataset):
    assert GAIAAdapter(dataset_path=dataset)._environment_mode == "harbor"
    assert GAIAAdapter(dataset_path=dataset, environment="subprocess")._environment_mode == "subprocess"
    with pytest.raises(ValueError, match="GAIA environment"):
        GAIAAdapter(dataset_path=dataset, environment="unknown")


def test_harbor_falls_back_to_subprocess_when_docker_is_unavailable(dataset, monkeypatch, caplog):
    adapter = GAIAAdapter(dataset_path=dataset)
    monkeypatch.setattr(adapter, "_check_docker_available", lambda: (False, "docker CLI not found on PATH"))
    task = next(iter(adapter.list_tasks()))
    invoker = FakeTerminalInvoker("FINAL ANSWER: 4")

    result = adapter.run_task(task, agent_invoker=invoker)

    assert result.passed is True
    assert isinstance(invoker.calls[0][1]["environment"], object)
    assert hasattr(invoker.calls[0][1]["environment"], "work_dir")
    assert "falling back to local subprocess execution" in caplog.text


def test_environment_mode_can_be_selected_with_environment_variable(dataset, monkeypatch):
    monkeypatch.setenv("AGENTSYSPERF_GAIA_ENVIRONMENT", "harbor")
    assert GAIAAdapter(dataset_path=dataset)._environment_mode == "harbor"


def test_local_shell_runs_in_task_workspace(dataset):
    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    task = next(iter(adapter.list_tasks()))
    invoker = FakeTerminalInvoker("FINAL ANSWER: 4")
    result = adapter.run_task(task, agent_invoker=invoker)
    assert result.passed is True
    assert invoker.calls


def test_existing_invoker_writes_and_submits_answer(dataset, monkeypatch):
    calls = []
    actions = iter([
        ("shell", {"command": "printf 4 > gaia_answer.txt"}),
        ("submit", {}),
    ])

    def completion(**kwargs):
        calls.append(kwargs)
        name, arguments = next(actions)
        function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
        message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(function=function)])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")], usage=None)

    monkeypatch.setattr("src.agent_loops.litellm_terminal_loop.litellm.completion", completion)
    monkeypatch.setattr("src.agent_loops.litellm_terminal_loop.enable_langfuse", lambda: None)
    cfg = RunConfig(benchmark="gaia", model="example/model", max_turns=2)
    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    task = next(iter(adapter.list_tasks()))
    result = adapter.run_task(task, agent_invoker=_build_invoker(cfg))
    assert result.passed is True
    assert result.extra["agent_answer"] == "4"
    assert len(calls) == 2
    assert all(call["temperature"] == 0.0 for call in calls)


def test_unsubmitted_terminal_task_is_an_execution_error(dataset):
    class UnsubmittedInvoker:
        def invoke(self, instruction, **kwargs):
            return SimpleNamespace(submitted=False, error=None)

    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    result = adapter.run_task(next(iter(adapter.list_tasks())), agent_invoker=UnsubmittedInvoker())
    assert "did not submit" in result.error


def test_generic_invoker_does_not_need_run_context(dataset):
    class GenericInvoker:
        def invoke(self, instruction, *, environment=None, metadata=None, session_hint=None):
            return "FINAL ANSWER: 4"

    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    task = next(iter(adapter.list_tasks()))
    result = adapter.run_task(task, agent_invoker=GenericInvoker(), run_context=object())
    assert result.passed is True


def test_submitted_task_without_answer_is_an_execution_error(dataset):
    class EmptyInvoker:
        def invoke(self, instruction, **kwargs):
            return SimpleNamespace(submitted=True, error=None)

    adapter = GAIAAdapter(dataset_path=dataset, environment="subprocess")
    result = adapter.run_task(next(iter(adapter.list_tasks())), agent_invoker=EmptyInvoker())
    assert "did not write gaia_answer.txt" in result.error


def test_run_driver_selects_tasks_and_existing_invoker(dataset):
    original = dataset.read_text()
    dataset.write_text(json.dumps({
        "task_id": "file", "Question": "Read", "Final answer": "hello", "file_name": "missing.txt",
    }) + "\n" + original)
    cfg = RunConfig(benchmark="gaia", num_tasks=1, adapter_kwargs={"dataset_path": dataset})
    adapter, tasks = _build_adapter_and_tasks(cfg)
    assert isinstance(adapter, GAIAAdapter)
    assert [task.id for task in tasks] == ["file"]
    invoker = _build_invoker(cfg)
    assert isinstance(invoker, LiteLLMAgentInvoker)
    assert invoker.temperature == 0.0


def test_download_follows_snapshot_symlinks(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    source = snapshot / "2023" / "validation"
    source.mkdir(parents=True)
    blob = tmp_path / "cached-blob"
    blob.write_text("attachment")
    (source / "question.txt").symlink_to(blob)
    rows = [{"task_id": "file", "Question": "Read", "Final answer": "attachment", "file_name": "question.txt"}]
    frame = SimpleNamespace(to_dict=lambda orient: rows)
    monkeypatch.setitem(sys.modules, "pandas", SimpleNamespace(read_parquet=lambda path: frame))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **kwargs: str(snapshot)))
    output = tmp_path / "download"
    metadata = download(output)
    assert json.loads(metadata.read_text())["task_id"] == "file"
    assert (output / "files" / "question.txt").read_text() == "attachment"
    with pytest.raises(FileExistsError, match="not empty"):
        download(output)


def test_run_benchmark_with_fake_invoker(dataset, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("src.run_driver._build_invoker", lambda cfg: FakeTerminalInvoker("FINAL ANSWER: 4"))
    monkeypatch.setattr("src.run_driver.discover_measurements", lambda: {})
    monkeypatch.setattr("src.run_driver.discover_analyzers", lambda: {})
    cfg = RunConfig(
        benchmark="gaia", num_tasks=2, run_id="gaia_test",
        adapter_kwargs={"dataset_path": dataset}, output_dir=tmp_path / "output",
    )
    store = SQLiteResultStore(tmp_path / "store")
    summary = run_benchmark(cfg, store=store, stamp=1)
    assert summary.total == 2
    assert summary.passed == 1
    assert summary.execution_failures == 0
    output = capsys.readouterr().out
    assert "Level 1: 1/1 (100.0%)" in output
    assert "Level 2: 0/1 (0.0%)" in output
    rows = store._get_connection().execute(
        "SELECT task_id, passed FROM task_results WHERE run_id = ?", (summary.run_id,)
    ).fetchall()
    assert sorted((row[0], row[1]) for row in rows) == [("one", 1), ("two", 0)]
