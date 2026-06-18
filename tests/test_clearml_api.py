from __future__ import annotations

from datetime import datetime

from scripts.clearml_api import (
    ClearMLInspector,
    MetricValue,
    build_compare_url,
    choose_auto_target_step,
    compare_tasks,
    experiment_slice,
    jsonable,
    parse_metric_specs,
    project_snapshot,
)


class FakeEvents:
    def __init__(self, data):
        self.data = data

    def get_scalar_metric_data(self, task, metric, scroll_id=None):
        if scroll_id is not None:
            return self.data.get((task, metric, scroll_id), [])
        return self.data.get((task, metric), [])

    def get_scalar_metrics_and_variants(self, task):
        return self.data.get((task, "metrics"), {"metrics": {}})

    def get_task_latest_scalar_values(self, task):
        return self.data.get((task, "latest"), {"metrics": []})

    def get_task_log(self, task, batch_size, order):
        return self.data.get((task, "logs"), {"events": []})

    def get_task_events(self, task, batch_size, order, event_type=None):
        return self.data.get((task, "events", event_type), {"events": []})


class FakeTasks:
    def __init__(self, data):
        self.data = data

    def get_by_id(self, task):
        return self.data.get((task, "task-info"), {})

    def get_all(self, project=None, name=None, tags=None, status=None, **kwargs):
        key = project[0] if isinstance(project, list) else project
        return self.data.get((key, "tasks"), {"tasks": []})


class FakeClient:
    def __init__(self, data):
        self.events = FakeEvents(data)
        self.tasks = FakeTasks(data)


def test_series_filters_variant_and_follows_scroll_pages():
    api = ClearMLInspector(
        FakeClient(
            {
                ("task", "train"): {
                    "events": [
                        {"iter": 20, "variant": "loss", "value": 0.2},
                        {"iter": 20, "variant": "ce_loss", "value": 0.3},
                    ],
                    "returned": 2,
                    "scroll_id": "next",
                },
                ("task", "train", "next"): {
                    "events": [{"iter": 10, "variant": "loss", "value": 0.4}],
                    "returned": 1,
                },
            }
        )
    )
    assert [(p.step, p.value) for p in api.get_series("task", "train/loss")] == [
        (10, 0.4),
        (20, 0.2),
    ]


def test_compare_tasks_uses_fallback_and_nearest_step():
    api = ClearMLInspector(
        FakeClient(
            {
                ("baseline", "train"): [
                    {"x": 10, "variant": "loss", "y": 0.7},
                    {"x": 20, "variant": "loss", "y": 0.5},
                ],
                ("latent", "train"): [
                    {"x": 10, "variant": "loss", "y": 0.8},
                    {"x": 15, "variant": "loss", "y": 0.6},
                ],
            }
        )
    )
    result = compare_tasks(
        {"baseline": "baseline", "latent": "latent"},
        {"train_loss": ["missing/path", "train/loss"]},
        api,
        14,
    )
    assert result[0].latest["train_loss"] == MetricValue(
        step=20, value=0.5, source="train/loss"
    )
    assert result[1].equal_step["train_loss"] == MetricValue(
        step=15, value=0.6, source="train/loss"
    )


def test_discovery_latest_task_info_logs_and_events():
    api = ClearMLInspector(
        FakeClient(
            {
                ("task", "metrics"): {"metrics": {"train": ["loss"]}},
                ("task", "latest"): {
                    "metrics": [
                        {
                            "name": "train",
                            "variants": [{"name": "loss", "last_value": 0.1}],
                        }
                    ]
                },
                ("task", "task-info"): {
                    "task": {"id": "task", "created": datetime(2026, 6, 19)}
                },
                ("task", "logs"): {"events": [{"msg": "hello"}]},
                ("task", "events", "training_stats_scalar"): {
                    "events": [{"metric": "train"}]
                },
            }
        )
    )
    assert api.get_metric_variants("task") == {"train": ["loss"]}
    assert api.get_latest_scalars("task") == {"train": {"loss": 0.1}}
    assert api.get_task_info("task")["task"]["created"] == "2026-06-19T00:00:00"
    assert api.get_task_logs("task", 1) == [{"msg": "hello"}]
    assert api.get_task_events("task", "training_stats_scalar", 1) == [
        {"metric": "train"}
    ]


def test_auto_target_and_url_and_presets():
    api = ClearMLInspector(
        FakeClient(
            {
                ("a", "train"): [{"x": 100, "variant": "loss", "y": 0.1}],
                ("b", "train"): [{"x": 80, "variant": "loss", "y": 0.2}],
            }
        )
    )
    assert (
        choose_auto_target_step(
            ["a", "b"], {"train_loss": ["train/loss"]}, api, "train_loss"
        )
        == 80
    )
    assert parse_metric_specs(None, "training-basic")["train_loss"]
    assert (
        build_compare_url("project", ["a", "b"], "https://clearml.example/")
        == "https://clearml.example/projects/project/compare-tasks;ids=a,b/scalars"
    )
    assert jsonable({"t": datetime(2026, 6, 19)}) == {"t": "2026-06-19T00:00:00"}


def test_search_snapshot_and_experiment_slice():
    api = ClearMLInspector(
        FakeClient(
            {
                ("project", "tasks"): {
                    "tasks": [
                        {
                            "id": "task",
                            "name": "run",
                            "project": "project",
                            "status": "completed",
                            "tags": ["tag"],
                            "last_iteration": 10,
                        }
                    ]
                },
                ("task", "train"): [{"x": 10, "variant": "loss", "y": 0.3}],
                ("task", "metrics"): {"metrics": {"train": ["loss"]}},
                ("task", "latest"): {
                    "metrics": [
                        {
                            "name": "train",
                            "variants": [{"name": "loss", "last_value": 0.3}],
                        }
                    ]
                },
                ("task", "task-info"): {"id": "task", "name": "run"},
                ("task", "logs"): {"events": [{"msg": "ok"}]},
                ("task", "events", None): {"events": [{"metric": "train"}]},
            }
        )
    )
    found = api.search_tasks(project="project", tags=["tag"], status=["completed"])
    assert found[0]["id"] == "task"
    snapshot = project_snapshot(
        api,
        project="project",
        preset=None,
        metric_specs={"loss": ["train/loss"]},
    )
    assert snapshot["tasks"][0]["latest"]["loss"] == {
        "step": 10,
        "value": 0.3,
        "source": "train/loss",
    }
    sliced = experiment_slice(
        {"run": "task"},
        api,
        metric_specs={"loss": ["train/loss"]},
        series=["train/loss"],
        logs_limit=1,
        events_limit=1,
    )
    assert sliced["compare"]["target_step"] == 10
    assert sliced["tasks"]["run"]["series"]["train/loss"][0]["value"] == 0.3
    assert sliced["tasks"]["run"]["logs"] == [{"msg": "ok"}]
    assert sliced["tasks"]["run"]["events"] == [{"metric": "train"}]
