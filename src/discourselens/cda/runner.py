"""Drive a study with a configured model provider. Assistants connected by MCP do not need this."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from ..errors import DocumentError, ModelProviderError, ModelResponseError
from ..locales import LocalizedError, text
from .engine import StudyEngine, Task

# Receives the system prompt and the prompt; returns the text of the model.
Complete = Callable[[str, str], str]
MAX_PARALLEL = 4
_MAX_TOKENS = 16_000
_REFUSED = re.compile(r"refused (?:to complete|the request)|safety policy|filtered the response")


def parse_json(answer: str) -> dict[str, Any]:
    """First complete JSON object in an answer, tolerating fences and surrounding text."""
    cleaned = re.sub(r"^\s*```(?:json)?|```\s*$", "", answer.strip())
    decoder = json.JSONDecoder(strict=False)
    best: dict[str, Any] | None = None
    size = 0
    for match in re.finditer(r"\{", cleaned):
        if match.start() < size:
            continue
        try:
            value, end = decoder.raw_decode(cleaned, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and end - match.start() > size:
            best, size = value, end
    if best is None:
        raise LocalizedError("run.no_json")
    return best


def _reason(error: Exception) -> str:
    """Why there is no answer. Refusals fall on the harshest passages, so the gap that they leave is not random."""
    if isinstance(error, ModelResponseError) and _REFUSED.search(str(error)):
        return "refusal"
    # An answer that came but does not serve, against none at all.
    return "format" if isinstance(error, (ModelResponseError, LocalizedError)) else "connection"


class ProviderCompletion:
    """Text completion through a saved preset, which remembers the settings it used. Each call opens the project in its own thread."""

    def __init__(self, root: Path, preset: str) -> None:
        self._root, self._preset = root, preset
        self._snapshot: dict[str, Any] = {}

    @property
    def reader(self) -> dict[str, Any]:
        """The model and its settings, as a publication has to declare them. The credential is not part of it."""
        known = self._snapshot
        settings = {k: known.get(k) for k in ("reasoning", "reasoning_mode", "reasoning_budget_tokens")} | known.get("parameters", {})
        return {"mode": "api", "provider": known.get("provider_id", ""), "model": known.get("model", ""), "settings": {k: v for k, v in settings.items() if v is not None}}

    def __call__(self, system: str, prompt: str) -> str:
        from ..execution import (
            execute_model_preset,
            execute_model_preset_stream,
            snapshot_model_preset,
        )
        from ..project import Project

        project = Project.open(self._root)
        try:
            snapshot: dict[str, Any] = dict(snapshot_model_preset(project, self._preset))
            parameters: dict[str, Any] = dict(snapshot.get("parameters") or {})
            if str(snapshot.get("provider_id", "")).startswith("anthropic"):
                # The provider default (4,096) cuts a dense coding in half.
                parameters["max_tokens"] = max(_MAX_TOKENS, int(parameters.get("max_tokens") or 0))
            snapshot["parameters"] = parameters
            self._snapshot = snapshot
            try:
                return "".join(execute_model_preset_stream(project, self._preset, prompt, system_prompt=system, preset_snapshot=snapshot))
            except ModelProviderError as error:
                if "streaming requires" not in str(error):
                    raise
                return execute_model_preset(project, self._preset, prompt, system_prompt=system, preset_snapshot=snapshot).response.text
        finally:
            project.close()


class StudyRunner:
    """Runs the pending tasks of one study, several codings at a time, until done or stopped."""

    def __init__(self, engine: StudyEngine, complete: Complete, *, parallel: int = 3, attempts: int = 3,
                 stop: threading.Event | None = None) -> None:
        self.engine = engine
        self.complete = complete
        self.parallel = max(1, min(parallel, MAX_PARALLEL))
        self.attempts = attempts
        self.stop = stop or threading.Event()

    def _ask(self, role: str, task: Task, language: str, feedback: tuple[str, list[str]] | None) -> str:
        prompt = task.prompt
        if feedback:
            previous, problems = feedback
            prompt += (f"\n\n## {text(language, 'run.previous')}\n\n{previous[:40_000]}\n\n{text(language, 'run.retry')}\n"
                       + "\n".join(f"- {p}" for p in problems))
        return self.complete(role, prompt)

    def run(self, study_id: str, progress: Callable[[dict[str, Any]], None] | None = None) -> None:
        engine = self.engine
        language = engine.study(study_id)["config"]["language"]
        role = engine.role(study_id)
        failures: dict[str, int] = {}
        feedback: dict[str, tuple[str, list[str]]] = {}
        running: dict[Future[str], Task] = {}
        engine.set_status(study_id, "running")
        with ThreadPoolExecutor(self.parallel, thread_name_prefix="cda") as pool:
            try:
                while not self.stop.is_set():
                    busy = {task.id for task in running.values()}
                    for task_id in [t for t in engine.pending(study_id) if t not in busy][: self.parallel - len(running)]:
                        task = engine.task(study_id, task_id)
                        running[pool.submit(self._ask, role, task, language, feedback.pop(task_id, None))] = task
                    if not running:
                        break
                    finished, _ = wait(running, timeout=1.0, return_when=FIRST_COMPLETED)
                    for future in finished:
                        task = running.pop(future)
                        self._receive(study_id, task, future, language, failures, feedback)
                        if progress:
                            progress(engine.progress(study_id))
            except Exception:
                self.stop.set()
                for future in running:
                    future.cancel()
                raise
        if self.stop.is_set():
            engine.set_status(study_id, "paused")

    def _receive(self, study_id: str, task: Task, future: Future[str], language: str, failures: dict[str, int],
                 feedback: dict[str, tuple[str, list[str]]]) -> None:
        answer = ""
        reader = getattr(self.complete, "reader", {"mode": "api"})
        try:
            try:
                answer = future.result()
                result = parse_json(answer)
            except (ModelProviderError, DocumentError):
                self.engine.record(study_id, task.id, reader, "failed")
                raise
            outcome = self.engine.submit(study_id, task.id, result, reader=reader)
            if not outcome["accepted"]:
                feedback[task.id] = (answer, outcome["problems"])
                failures[task.id] = failures.get(task.id, 0) + 1
                if failures[task.id] >= self.attempts:
                    raise LocalizedError("run.model_failed", task=task.title, detail=" ".join(outcome["problems"])[:400])
        except (ModelProviderError, DocumentError) as error:
            detail = error.localized(language) if isinstance(error, LocalizedError) else str(error)
            failures[task.id] = failures.get(task.id, 0) + 1
            if failures[task.id] < self.attempts:
                if answer:
                    feedback[task.id] = (answer, [detail])
                return
            if task.kind == "segment":
                # Some models refuse in plain words: what they said tells it from a broken answer.
                said = f" «{answer.strip()[:200]}»" if answer and "{" not in answer else ""
                self.engine.fail_segment(study_id, int(task.id.partition(":")[2]), _reason(error), detail + said)
                return
            self.engine.set_status(study_id, "error", detail[:600])
            raise
