from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any

TRAINING_BASIC_METRICS: dict[str, list[str]] = {
    "train_loss": ["train/loss", "train_loss/train_loss", "loss/train"],
    "val_loss": ["val/loss", "validation/loss", "val_loss/val_loss"],
    "learning_rate": ["lr/lr", "learning_rate/learning_rate"],
}

GENERATION_BASIC_METRICS: dict[str, list[str]] = {
    "validity": ["sampling/validity", "sampling/Validity", "validity/validity"],
    "uniqueness": ["sampling/uniqueness", "sampling/Uniqueness"],
    "novelty": ["sampling/novelty", "sampling/Novelty"],
}

METRIC_PRESETS: dict[str, dict[str, list[str]]] = {
    "training-basic": TRAINING_BASIC_METRICS,
    "generation-basic": GENERATION_BASIC_METRICS,
}


@dataclass(frozen=True)
class ScalarPoint:
    step: int
    value: float
    timestamp: int | None = None
    metric: str | None = None
    variant: str | None = None


@dataclass(frozen=True)
class MetricValue:
    step: int | None
    value: float | None
    source: str | None


@dataclass(frozen=True)
class TaskComparison:
    alias: str
    task_id: str
    latest: dict[str, MetricValue]
    equal_step: dict[str, MetricValue]


def get_attr_or_item(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def response_to_dict(response: Any) -> Any:
    if hasattr(response, "to_dict"):
        return response.to_dict()
    return response


def json_default(value: Any) -> str:
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=json_default))


def task_to_dict(task: Any) -> dict[str, Any]:
    if isinstance(task, Mapping):
        return dict(task)
    fields = [
        "id",
        "name",
        "project",
        "status",
        "created",
        "started",
        "completed",
        "last_update",
        "last_iteration",
        "tags",
        "system_tags",
        "type",
    ]
    return {field: getattr(task, field) for field in fields if hasattr(task, field)}


def normalize_point(raw: Any, variant: str | None = None) -> ScalarPoint | None:
    raw_variant = get_attr_or_item(raw, "variant")
    if variant is not None and raw_variant not in (None, variant):
        return None
    step = (
        get_attr_or_item(raw, "x")
        if get_attr_or_item(raw, "x") is not None
        else get_attr_or_item(raw, "iter")
    )
    value = (
        get_attr_or_item(raw, "y")
        if get_attr_or_item(raw, "y") is not None
        else get_attr_or_item(raw, "value")
    )
    if step is None or value is None:
        return None
    return ScalarPoint(
        step=int(step),
        value=float(value),
        timestamp=get_attr_or_item(raw, "timestamp"),
        metric=get_attr_or_item(raw, "metric"),
        variant=raw_variant,
    )


def normalize_points(raw_points: Any, variant: str | None = None) -> list[ScalarPoint]:
    if raw_points is None:
        return []
    raw_points = response_to_dict(raw_points)
    if isinstance(raw_points, Mapping):
        if "events" in raw_points:
            raw_points = raw_points["events"]
        elif "data" in raw_points:
            raw_points = raw_points["data"]
        elif "points" in raw_points:
            raw_points = raw_points["points"]
    points = [normalize_point(point, variant=variant) for point in raw_points]
    return sorted(
        (point for point in points if point is not None), key=lambda p: p.step
    )


def metric_variant_from_path(path: str) -> tuple[str, str]:
    if "/" not in path:
        raise ValueError(f"Metric path must be '<metric>/<variant>', got {path!r}")
    return path.rsplit("/", 1)


def latest(points: Sequence[ScalarPoint]) -> MetricValue:
    if not points:
        return MetricValue(step=None, value=None, source=None)
    point = points[-1]
    return MetricValue(step=point.step, value=point.value, source=None)


def nearest(points: Sequence[ScalarPoint], target_step: int) -> MetricValue:
    if not points:
        return MetricValue(step=None, value=None, source=None)
    point = min(points, key=lambda item: (abs(item.step - target_step), item.step))
    return MetricValue(step=point.step, value=point.value, source=None)


def with_source(value: MetricValue, source: str | None) -> MetricValue:
    return MetricValue(step=value.step, value=value.value, source=source)


class ClearMLInspector:
    def __init__(self, client: Any | None = None, max_events: int = 200_000) -> None:
        if client is None:
            from clearml.backend_api.session.client import APIClient

            client = APIClient()
        self.client = client
        self.max_events = max_events
        self.metric_events_cache: dict[tuple[str, str], list[Any]] = {}

    def get_metric_variants(self, task_id: str) -> dict[str, list[str]]:
        response = self.client.events.get_scalar_metrics_and_variants(task=task_id)
        payload = response_to_dict(response)
        metrics = payload.get("metrics", {}) if isinstance(payload, Mapping) else {}
        return {
            str(metric): [str(variant) for variant in variants]
            for metric, variants in metrics.items()
        }

    def get_latest_scalars(self, task_id: str) -> dict[str, dict[str, float]]:
        response = self.client.events.get_task_latest_scalar_values(task=task_id)
        payload = response_to_dict(response)
        result: dict[str, dict[str, float]] = {}
        for metric in (
            payload.get("metrics", []) if isinstance(payload, Mapping) else []
        ):
            metric_name = str(metric.get("name"))
            variants: dict[str, float] = {}
            for variant in metric.get("variants", []):
                if "last_value" in variant:
                    variants[str(variant.get("name"))] = float(variant["last_value"])
            result[metric_name] = variants
        return result

    def get_series(self, task_id: str, metric_path: str) -> list[ScalarPoint]:
        metric, variant = metric_variant_from_path(metric_path)
        raw_events = self.get_metric_events(task_id=task_id, metric=metric)
        return normalize_points(raw_events, variant=variant)

    def get_task_info(self, task_id: str) -> dict[str, Any]:
        return jsonable(response_to_dict(self.client.tasks.get_by_id(task=task_id)))

    def search_tasks(
        self,
        project: str | Sequence[str] | None = None,
        name: str | None = None,
        tags: Sequence[str] | None = None,
        status: Sequence[str] | None = None,
        order_by: Sequence[str] | None = None,
        page: int = 0,
        page_size: int = 50,
        only_fields: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"page": page, "page_size": page_size}
        if project is not None:
            kwargs["project"] = [project] if isinstance(project, str) else list(project)
        if name is not None:
            kwargs["name"] = name
        if tags:
            kwargs["tags"] = list(tags)
        if status:
            kwargs["status"] = list(status)
        kwargs["order_by"] = list(order_by) if order_by else ["-last_update"]
        if only_fields:
            kwargs["only_fields"] = list(only_fields)
        response = self.client.tasks.get_all(**kwargs)
        payload = response_to_dict(response)
        if isinstance(payload, Mapping):
            tasks = payload.get("tasks", payload)
        else:
            tasks = [task_to_dict(task) for task in response]
        return jsonable(list(tasks or []))

    def get_task_logs(
        self, task_id: str, batch_size: int, order: str = "desc"
    ) -> list[dict[str, Any]]:
        response = self.client.events.get_task_log(
            task=task_id, batch_size=batch_size, order=order
        )
        payload = response_to_dict(response)
        events = (
            payload.get("events", [])
            if isinstance(payload, Mapping)
            else (payload or [])
        )
        return jsonable(list(events))

    def get_task_events(
        self, task_id: str, event_type: str | None, batch_size: int, order: str = "desc"
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "task": task_id,
            "batch_size": batch_size,
            "order": order,
        }
        if event_type:
            kwargs["event_type"] = event_type
        response = self.client.events.get_task_events(**kwargs)
        payload = response_to_dict(response)
        events = (
            payload.get("events", [])
            if isinstance(payload, Mapping)
            else (payload or [])
        )
        return jsonable(list(events))

    def get_metric_events(self, task_id: str, metric: str) -> list[Any]:
        cache_key = (task_id, metric)
        if cache_key in self.metric_events_cache:
            return self.metric_events_cache[cache_key]
        raw_events: list[Any] = []
        scroll_id: str | None = None
        while True:
            response = self.get_scalar_metric_data_page(
                task_id=task_id, metric=metric, scroll_id=scroll_id
            )
            response_dict = response_to_dict(response)
            events = (
                response_dict.get("events", [])
                if isinstance(response_dict, Mapping)
                else response_dict
            )
            raw_events.extend(events)
            if len(raw_events) >= self.max_events:
                break
            returned = (
                response_dict.get("returned", 0)
                if isinstance(response_dict, Mapping)
                else len(events)
            )
            scroll_id = (
                response_dict.get("scroll_id")
                if isinstance(response_dict, Mapping)
                else None
            )
            if not scroll_id or not returned:
                break
        self.metric_events_cache[cache_key] = raw_events
        return raw_events

    def get_scalar_metric_data_page(
        self, task_id: str, metric: str, scroll_id: str | None
    ) -> Any:
        kwargs = {"task": task_id, "metric": metric}
        if scroll_id:
            kwargs["scroll_id"] = scroll_id
        return self.client.events.get_scalar_metric_data(**kwargs)


def resolve_metric_series(
    inspector: ClearMLInspector, task_id: str, candidates: Sequence[str]
) -> tuple[list[ScalarPoint], str | None]:
    for path in candidates:
        points = inspector.get_series(task_id=task_id, metric_path=path)
        if points:
            return points, path
    return [], None


def choose_auto_target_step(
    task_ids: Sequence[str],
    metric_specs: Mapping[str, Sequence[str]],
    inspector: ClearMLInspector,
    anchor_metric: str,
) -> int:
    if anchor_metric not in metric_specs:
        raise ValueError(f"Unknown anchor metric {anchor_metric!r}")
    latest_steps: list[int] = []
    for task_id in task_ids:
        points, _source = resolve_metric_series(
            inspector, task_id, metric_specs[anchor_metric]
        )
        if points:
            latest_steps.append(points[-1].step)
    if not latest_steps:
        raise RuntimeError(
            f"Cannot choose auto target step: no data found for {anchor_metric!r}"
        )
    return min(latest_steps)


def compare_tasks(
    tasks: Mapping[str, str],
    metric_specs: Mapping[str, Sequence[str]],
    inspector: ClearMLInspector,
    target_step: int,
) -> list[TaskComparison]:
    comparisons: list[TaskComparison] = []
    for alias, task_id in tasks.items():
        latest_values: dict[str, MetricValue] = {}
        equal_step_values: dict[str, MetricValue] = {}
        for metric_name, candidates in metric_specs.items():
            points, source = resolve_metric_series(inspector, task_id, candidates)
            latest_values[metric_name] = with_source(latest(points), source)
            equal_step_values[metric_name] = with_source(
                nearest(points, target_step), source
            )
        comparisons.append(
            TaskComparison(
                alias=alias,
                task_id=task_id,
                latest=latest_values,
                equal_step=equal_step_values,
            )
        )
    return comparisons


def parse_metric_specs(
    metric_specs: dict[str, list[str]] | None, preset: str | None
) -> dict[str, list[str]]:
    if metric_specs:
        for candidates in metric_specs.values():
            for candidate in candidates:
                metric_variant_from_path(candidate)
        return metric_specs
    if preset:
        if preset not in METRIC_PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}. Available: {sorted(METRIC_PRESETS)}"
            )
        return METRIC_PRESETS[preset]
    raise ValueError("Provide metric_specs or preset")


def build_compare_url(
    project_id: str,
    task_ids: Sequence[str],
    web_server: str = "https://app.clear.ml",
) -> str:
    task_part = ",".join(task_ids)
    base = web_server.rstrip("/")
    return f"{base}/projects/{project_id}/compare-tasks;ids={task_part}/scalars"


def comparisons_to_dict(
    target_step: int,
    comparisons: Sequence[TaskComparison],
    compare_url: str | None = None,
) -> dict[str, Any]:
    return {
        "target_step": target_step,
        "compare_url": compare_url,
        "tasks": [
            {
                "alias": item.alias,
                "task_id": item.task_id,
                "latest": {name: asdict(value) for name, value in item.latest.items()},
                "equal_step": {
                    name: asdict(value) for name, value in item.equal_step.items()
                },
            }
            for item in comparisons
        ],
    }


DEFAULT_TASK_FIELDS = [
    "id",
    "name",
    "project",
    "status",
    "created",
    "started",
    "completed",
    "last_update",
    "last_iteration",
    "tags",
    "system_tags",
    "type",
]


def task_summary(task: Mapping[str, Any]) -> dict[str, Any]:
    return {field: task.get(field) for field in DEFAULT_TASK_FIELDS if field in task}


def project_snapshot(
    inspector: ClearMLInspector,
    project: str | Sequence[str] | None = None,
    name: str | None = None,
    tags: Sequence[str] | None = None,
    status: Sequence[str] | None = None,
    preset: str | None = None,
    metric_specs: dict[str, list[str]] | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    specs = parse_metric_specs(metric_specs, preset) if (metric_specs or preset) else {}
    tasks = inspector.search_tasks(
        project=project,
        name=name,
        tags=tags,
        status=status,
        page_size=limit,
        only_fields=DEFAULT_TASK_FIELDS,
    )
    rows: list[dict[str, Any]] = []
    for task in tasks:
        task_id = task.get("id")
        row = {"task": task_summary(task), "latest": {}}
        if task_id and specs:
            for metric_name, candidates in specs.items():
                points, source = resolve_metric_series(
                    inspector, str(task_id), candidates
                )
                row["latest"][metric_name] = asdict(with_source(latest(points), source))
        rows.append(row)
    return {"count": len(rows), "tasks": rows}


def experiment_slice(
    tasks: Mapping[str, str],
    inspector: ClearMLInspector,
    metric_specs: dict[str, list[str]] | None = None,
    preset: str | None = None,
    target_step: int | None = None,
    anchor_metric: str = "train_loss",
    series: Sequence[str] | None = None,
    series_limit: int = 20,
    logs_limit: int = 0,
    events_limit: int = 0,
    project_id: str | None = None,
    web_server: str = "https://app.clear.ml",
) -> dict[str, Any]:
    specs = parse_metric_specs(metric_specs, preset) if (metric_specs or preset) else {}
    compare: dict[str, Any] | None = None
    if specs:
        anchor = anchor_metric if anchor_metric in specs else next(iter(specs))
        step = (
            target_step
            if target_step is not None
            else choose_auto_target_step(list(tasks.values()), specs, inspector, anchor)
        )
        compare = comparisons_to_dict(
            step,
            compare_tasks(tasks, specs, inspector, step),
            build_compare_url(project_id, list(tasks.values()), web_server)
            if project_id
            else None,
        )
    task_payload: dict[str, dict[str, Any]] = {}
    for alias, task_id in tasks.items():
        payload: dict[str, Any] = {
            "info": inspector.get_task_info(task_id),
            "metrics": inspector.get_metric_variants(task_id),
            "latest_scalars": inspector.get_latest_scalars(task_id),
        }
        if series:
            payload["series"] = {
                metric_path: [
                    point.__dict__
                    for point in inspector.get_series(task_id, metric_path)[
                        -series_limit:
                    ]
                ]
                for metric_path in series
            }
        if logs_limit > 0:
            payload["logs"] = inspector.get_task_logs(task_id, logs_limit)
        if events_limit > 0:
            payload["events"] = inspector.get_task_events(task_id, None, events_limit)
        task_payload[alias] = payload
    return {"compare": compare, "tasks": task_payload}
