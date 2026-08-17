"""Compare two Strands structured-output paths with the same model.

A) Agent(structured_output_model=...) + agent(prompt)
   -> the event loop creates a synthetic tool and forces the model to call it.
      Small local models can be unreliable at tool calling.

B) agent.structured_output(Model, prompt)
   -> the provider's native structured output. With Ollama this adds
      `format: <JSON schema>` to the request, constraining generation to the
      schema without requiring the model to perform a tool call.
"""

from __future__ import annotations

import os
import sys
import time
import warnings

sys.path.insert(0, "src")
os.environ.setdefault("HASHTAG_DATA_DIR", ".local-data")

from strands import Agent  # noqa: E402
from strands.models.ollama import OllamaModel  # noqa: E402

from hashtag_robotics.models import AgentPlan  # noqa: E402

MODEL = os.environ.get("PROBE_MODEL", "qwen2.5:3b")
OPTIONS = {"num_gpu": 0} if os.environ.get("CPU") else None

SYSTEM = "\n".join(
    [
        "You are a planning component inside Hashtag Robotics.",
        "Return one structured plan. A plan is an ordered list of steps.",
        "Available actions:",
        "- inspect_datasets: list the recordings",
        "- compare_datasets: can these be trained together? "
        "required: dataset_ids",
        "A parameter may read an earlier step with $<step>.<path>, '*' for each item.",
        'Example: {"dataset_ids": "$0.datasets.*.id"}',
    ]
)
PROMPT = "Which of my recordings can be trained together? Look at what I have, then compare."


def compare(label: str, runner) -> None:
    print(f"\n--- {label} ---")
    started_at = time.monotonic()
    try:
        plan = runner()
        duration = time.monotonic() - started_at
        print(f"  SUCCESS ({duration:.0f} s)")
        for index, step in enumerate(plan.steps):
            print(f"    {index}. {step.action}  {step.parameters}")
    except Exception as error:  # noqa: BLE001 - diagnostic probe
        duration = time.monotonic() - started_at
        print(f"  FAILED ({duration:.0f} s): {type(error).__name__}: {str(error)[:200]}")


def main() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    print(f"model: {MODEL}   options: {OPTIONS}")

    def path_a() -> AgentPlan:
        agent = Agent(
            model=OllamaModel("http://localhost:11434", model_id=MODEL, options=OPTIONS),
            system_prompt=SYSTEM,
            structured_output_model=AgentPlan,
            tools=[],
        )
        return agent(PROMPT).structured_output

    def path_b() -> AgentPlan:
        agent = Agent(
            model=OllamaModel("http://localhost:11434", model_id=MODEL, options=OPTIONS),
            system_prompt=SYSTEM,
            tools=[],
        )
        return agent.structured_output(AgentPlan, PROMPT)

    compare("A) structured_output_model (forced tool call)", path_a)
    compare("B) agent.structured_output (provider schema constraint)", path_b)


if __name__ == "__main__":
    main()
