"""Deterministic Phase 4 task ordering with validated dependencies."""

from collections import defaultdict
from collections.abc import Sequence
from heapq import heappop, heappush

from src.contracts import Task, WorkerId

STAGES: tuple[tuple[WorkerId, ...], ...] = (("W1",), ("W2",), ("W4",), ("W5", "W6"), ("W8",), ("W3", "W7"))
STAGE_OF = {worker: index for index, group in enumerate(STAGES) for worker in group}


def schedule(tasks: Sequence[Task]) -> list[Task]:
    """Add stage edges, reject bad dependencies, and return topological order."""

    if len({task.snapshot for task in tasks}) > 1:
        raise ValueError("Schedule tasks against a single snapshot")
    by_id = {}
    groups: dict[int, list[str]] = defaultdict(list)
    for task in tasks:
        if not task.task_id or task.task_id in by_id or not task.issue_ids or task.worker_id not in STAGE_OF:
            raise ValueError("Invalid task or duplicate task ID")
        by_id[task.task_id] = task
        groups[STAGE_OF[task.worker_id]].append(task.task_id)
    children: dict[str, list[str]] = defaultdict(list)
    indegree = {}
    prepared = {}
    previous: list[str] = []
    for position, group in sorted(groups.items()):
        for identifier in sorted(group):
            task = by_id[identifier]
            explicit = set(task.depends_on)
            if identifier in explicit or explicit - by_id.keys():
                raise ValueError("Self or missing task dependency")
            if any(STAGE_OF[by_id[parent].worker_id] > position for parent in explicit):
                raise ValueError("Dependency contradicts the worker stages")
            dependencies = sorted(explicit | set(previous))
            prepared[identifier] = task.model_copy(update={"depends_on": dependencies})
            indegree[identifier] = len(dependencies)
            for parent in dependencies:
                children[parent].append(identifier)
        previous = group

    ready = []
    for identifier, count in indegree.items():
        if not count:
            task = by_id[identifier]
            heappush(ready, (STAGE_OF[task.worker_id], task.worker_id, identifier))
    ordered = []
    while ready:
        _, _, identifier = heappop(ready)
        ordered.append(prepared[identifier])
        for child in children[identifier]:
            indegree[child] -= 1
            if indegree[child] == 0:
                task = by_id[child]
                heappush(ready, (STAGE_OF[task.worker_id], task.worker_id, child))
    if len(ordered) != len(tasks):
        raise ValueError("Task dependencies contain a cycle")
    return ordered
