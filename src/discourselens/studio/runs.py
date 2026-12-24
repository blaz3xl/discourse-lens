"""Studies and screens being read by a configured model, in background threads of this process."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..cda.engine import StudyEngine
from ..cda.runner import MAX_PARALLEL, Complete, ProviderCompletion, StudyRunner
from ..cda.screening import Screenings
from ..errors import ProjectError

_LOG = logging.getLogger(__name__)


class StudyRuns:
    """At most one runner per study. A restart leaves studies paused, never lost."""

    def __init__(self, completion: Callable[[Path, str], Complete] = ProviderCompletion) -> None:
        self._completion = completion
        self._stops: dict[tuple[str, str], threading.Event] = {}
        self._lock = threading.Lock()

    def active(self, root: Path, study_id: str) -> bool:
        with self._lock:
            return (str(root), study_id) in self._stops

    def start(self, root: Path, study_id: str, preset: str) -> bool:
        key = (str(root), study_id)
        with self._lock:
            if key in self._stops:
                return False
            stop = self._stops[key] = threading.Event()
        threading.Thread(target=self._run, args=(root, study_id, preset, stop), name=f"study-{study_id}", daemon=True).start()
        return True

    def screen(self, root: Path, screening_ids: Sequence[str], preset: str) -> None:
        """Answer several screens with the model, a few texts at a time."""
        fresh: list[tuple[str, threading.Event]] = []
        with self._lock:
            for screening_id in screening_ids:
                key = (str(root), screening_id)
                if key not in self._stops:
                    self._stops[key] = threading.Event()
                    fresh.append((screening_id, self._stops[key]))

        def work() -> None:
            with ThreadPoolExecutor(MAX_PARALLEL - 1, thread_name_prefix="screening") as pool:
                for screening_id, stop in fresh:
                    pool.submit(self._screen, root, screening_id, preset, stop)

        if fresh:
            threading.Thread(target=work, name="screenings", daemon=True).start()

    def _screen(self, root: Path, screening_id: str, preset: str, stop: threading.Event) -> None:
        from ..project import Project

        try:
            project = Project.open(root)
            try:
                screenings = Screenings(project)
                try:
                    screenings.run(screening_id, self._completion(root, preset), stop)
                except Exception:  # noqa: BLE001 - a thread has no one above it to report to
                    _LOG.exception("screening %s stopped", screening_id)
                    screenings.set_status(screening_id, "error")
            finally:
                project.close()
        finally:
            with self._lock:
                self._stops.pop((str(root), screening_id), None)

    def stop(self, root: Path, study_id: str) -> None:
        with self._lock:
            stop = self._stops.get((str(root), study_id))
        if stop is not None:
            stop.set()

    def stop_all(self) -> None:
        with self._lock:
            stops = list(self._stops.values())
        for stop in stops:
            stop.set()

    def _run(self, root: Path, study_id: str, preset: str, stop: threading.Event) -> None:
        from ..project import Project

        key = (str(root), study_id)
        try:
            project = Project.open(root)
            try:
                engine = StudyEngine(project)
                try:
                    StudyRunner(engine, self._completion(root, preset), stop=stop).run(study_id)
                except ProjectError:
                    pass  # already stored in the study, where the person sees it
                except Exception:  # noqa: BLE001 - a thread has no one above it to report to
                    _LOG.exception("study %s stopped", study_id)
                    engine.set_status(study_id, "error")
            finally:
                project.close()
        finally:
            with self._lock:
                self._stops.pop(key, None)
