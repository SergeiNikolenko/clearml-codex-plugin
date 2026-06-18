#!/usr/bin/env python3
from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from scripts.clearml_api import (
    ClearMLInspector,
    build_compare_url,
    choose_auto_target_step,
    compare_tasks,
    comparisons_to_dict,
    experiment_slice,
    parse_metric_specs,
    project_snapshot,
)

mcp = FastMCP("clearml")


def inspector(max_events: int = 200_000) -> ClearMLInspector:
    return ClearMLInspector(max_events=max_events)


@mcp.tool()
def clearml_search_tasks(
    project: str | list[str] | None = None,
    name: str | None = None,
    tags: list[str] | None = None,
    status: list[str] | None = None,
    limit: int = 50,
    max_events: int = 200_000,
) -> list[dict[str, Any]]:
    """Search ClearML tasks by project id/name, task name filter, tags, and status."""
    api = inspector(max_events=max_events)
    return api.search_tasks(
        project=project,
        name=name,
        tags=tags,
        status=status,
        page_size=limit,
    )


@mcp.tool()
def clearml_project_snapshot(
    project: str | list[str] | None = None,
    name: str | None = None,
    tags: list[str] | None = None,
    status: list[str] | None = None,
    preset: str | None = None,
    metric_specs: dict[str, list[str]] | None = None,
    limit: int = 20,
    max_events: int = 200_000,
) -> dict[str, Any]:
    """Summarize recent ClearML tasks and optional latest metrics."""
    api = inspector(max_events=max_events)
    return project_snapshot(
        inspector=api,
        project=project,
        name=name,
        tags=tags,
        status=status,
        preset=preset,
        metric_specs=metric_specs,
        limit=limit,
    )


@mcp.tool()
def clearml_experiment_slice(
    tasks: dict[str, str],
    metric_specs: dict[str, list[str]] | None = None,
    preset: str | None = None,
    target_step: int | None = None,
    anchor_metric: str = "train_loss",
    series: list[str] | None = None,
    series_limit: int = 20,
    logs_limit: int = 0,
    events_limit: int = 0,
    project_id: str | None = None,
    web_server: str = "https://app.clear.ml",
    max_events: int = 200_000,
) -> dict[str, Any]:
    """Export a compact experiment slice."""
    api = inspector(max_events=max_events)
    return experiment_slice(
        tasks=tasks,
        inspector=api,
        metric_specs=metric_specs,
        preset=preset,
        target_step=target_step,
        anchor_metric=anchor_metric,
        series=series,
        series_limit=series_limit,
        logs_limit=logs_limit,
        events_limit=events_limit,
        project_id=project_id,
        web_server=web_server,
    )


@mcp.tool()
def clearml_metrics(
    tasks: dict[str, str], max_events: int = 200_000
) -> dict[str, dict[str, list[str]]]:
    """List scalar metric names and variants for ClearML tasks."""
    api = inspector(max_events=max_events)
    return {alias: api.get_metric_variants(task_id) for alias, task_id in tasks.items()}


@mcp.tool()
def clearml_latest_scalars(
    tasks: dict[str, str], max_events: int = 200_000
) -> dict[str, dict[str, dict[str, float]]]:
    """Fetch latest scalar values for ClearML tasks. tasks maps alias to task id."""
    api = inspector(max_events=max_events)
    return {alias: api.get_latest_scalars(task_id) for alias, task_id in tasks.items()}


@mcp.tool()
def clearml_scalar_series(
    task_id: str, metric_path: str, limit: int | None = 100, max_events: int = 200_000
) -> list[dict[str, Any]]:
    """Fetch a scalar series by ClearML metric/variant path, for example train/loss."""
    points = inspector(max_events=max_events).get_series(task_id, metric_path)
    if limit is not None:
        points = points[-limit:]
    return [point.__dict__ for point in points]


@mcp.tool()
def clearml_compare_tasks(
    tasks: dict[str, str],
    metric_specs: dict[str, list[str]] | None = None,
    preset: str | None = None,
    target_step: int | None = None,
    anchor_metric: str = "train_loss",
    project_id: str | None = None,
    web_server: str = "https://app.clear.ml",
    max_events: int = 200_000,
) -> dict[str, Any]:
    """Compare ClearML tasks at a shared step."""
    api = inspector(max_events=max_events)
    specs = parse_metric_specs(metric_specs, preset)
    step = (
        target_step
        if target_step is not None
        else choose_auto_target_step(list(tasks.values()), specs, api, anchor_metric)
    )
    comparisons = compare_tasks(tasks, specs, api, step)
    url = (
        build_compare_url(project_id, list(tasks.values()), web_server)
        if project_id
        else None
    )
    return comparisons_to_dict(step, comparisons, url)


@mcp.tool()
def clearml_compare_url(
    task_ids: list[str],
    project_id: str,
    web_server: str = "https://app.clear.ml",
) -> str:
    """Build a ClearML compare-tasks scalars URL."""
    return build_compare_url(project_id, task_ids, web_server)


@mcp.tool()
def clearml_task_info(
    tasks: dict[str, str], max_events: int = 200_000
) -> dict[str, dict[str, Any]]:
    """Fetch task metadata for ClearML tasks. tasks maps alias to task id."""
    api = inspector(max_events=max_events)
    return {alias: api.get_task_info(task_id) for alias, task_id in tasks.items()}


@mcp.tool()
def clearml_task_logs(
    tasks: dict[str, str],
    limit: int = 100,
    order: str = "desc",
    max_events: int = 200_000,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch recent ClearML task log events. tasks maps alias to task id."""
    api = inspector(max_events=max_events)
    return {
        alias: api.get_task_logs(task_id, batch_size=limit, order=order)
        for alias, task_id in tasks.items()
    }


@mcp.tool()
def clearml_task_events(
    tasks: dict[str, str],
    event_type: str | None = None,
    limit: int = 100,
    order: str = "desc",
    max_events: int = 200_000,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch raw ClearML task events, optionally filtered by event_type."""
    api = inspector(max_events=max_events)
    return {
        alias: api.get_task_events(
            task_id, event_type=event_type, batch_size=limit, order=order
        )
        for alias, task_id in tasks.items()
    }


if __name__ == "__main__":
    mcp.run()
