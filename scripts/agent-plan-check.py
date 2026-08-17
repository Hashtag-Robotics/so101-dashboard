"""Run a hand-written plan against real local data.

This proves the execution chain without a planner model by constructing the
same structure a model would produce and passing it to the real executor. Only
the model layer is skipped; the dataset table, gateway, and safety gates are
real.
"""

from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, "src")
os.environ.setdefault("HASHTAG_DATA_DIR", ".local-data")

from hashtag_robotics.agents import ROLE_PERMISSIONS  # noqa: E402
from hashtag_robotics.api import Runtime  # noqa: E402
from hashtag_robotics.config import get_settings  # noqa: E402
from hashtag_robotics.models import AgentPlan, AgentPlanStep  # noqa: E402
from hashtag_robotics.strands_runtime import execute_plan  # noqa: E402

PLAN = AgentPlan(
    rationale="Determine whether the available recordings can be trained together.",
    steps=[
        AgentPlanStep(action="inspect_datasets", rationale="Inspect what is available first."),
        AgentPlanStep(
            action="compare_datasets",
            rationale="Check whether the discovered datasets are compatible for training.",
            parameters={"dataset_ids": "$0.datasets.*.id"},
        ),
        AgentPlanStep(
            action="publish_dataset",
            rationale="Publish the result to the Hub.",
            parameters={"dataset_id": "dataset_cotrain_real"},
        ),
    ],
)

STATUS = {
    "planned": "not run",
    "completed": "COMPLETED",
    "blocked": "blocked",
    "failed": "failed",
    "awaiting_human": "AWAITING HUMAN APPROVAL",
    "skipped": "skipped",
}


async def main() -> None:
    runtime = Runtime(get_settings())
    steps, stopped = await execute_plan(
        PLAN,
        "agent_dataset_curator",
        runtime.agents,
        set(ROLE_PERMISSIONS["dataset_curator"]),
    )

    print(f"\nPLAN: {PLAN.rationale}\n")
    for step in steps:
        print(f"  {step.index + 1}. {step.action:<22} {STATUS.get(step.state, step.state)}")
        print(f"      {step.message}")
        data = (step.command_result.data if step.command_result else {}) or {}
        if step.action == "inspect_datasets" and data.get("datasets"):
            names = [item["name"] for item in data["datasets"]]
            print(f"      -> found {len(names)} recordings: {', '.join(names[:3])} ...")
        if step.action == "compare_datasets" and data.get("total_episodes") is not None:
            print(
                f"      -> {data['total_episodes']} episodes / {data['total_frames']} frames, "
                f"status: {data['status']}, blockers: {len(data['blockers'])}"
            )
        for warning in step.warnings:
            print(f"      warning: {warning}")
    print(f"\nSTOP REASON: {stopped}\n")


if __name__ == "__main__":
    asyncio.run(main())
