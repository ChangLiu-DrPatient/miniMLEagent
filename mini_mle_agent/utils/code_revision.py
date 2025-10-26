from pathlib import Path

import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model
from minisweagent.run.mini import save_traj
from strands import tool


class SummarizingAgent(DefaultAgent):
    def run(self, task: str, **kwargs) -> tuple[str, str]:
        """Run and then ask for a summary."""
        exit_status, result = super().run(task, **kwargs)

        if exit_status == "Submitted":
            # Ask the agent to summarize its own changes
            self.add_message(
                "user",
                "Please provide a brief summary (3-5 bullet points) of the specific "
                "line-by-line code changes you made to resolve the issue. "
                "Format: filename.py, line X: what you changed and why.",
            )

            summary_response = self.model.query(self.messages)
            summary = summary_response["content"]

            print("\n" + "=" * 60)
            print("CHANGES SUMMARY:")
            print("=" * 60)
            print(summary)
            print("=" * 60 + "\n")

            self.add_message("assistant", summary)

        return exit_status, result


@tool
def code_revision(
    code_dir: str,
    config_path: str,
    log_dir: str,
    model_name: str,
    issue_prompt: str,
    iter_id: int,
):
    _config = yaml.safe_load(Path(config_path).read_text())
    _agent_config = _config.setdefault("agent", {})
    agent = SummarizingAgent(
        get_model(input_model_name=model_name, config=_config.get("model", {})),
        LocalEnvironment(cwd=code_dir),
        **_agent_config,
    )
    exit_status, result = agent.run(issue_prompt)
    save_traj(
        agent,
        Path(log_dir, f"code_revision_iter_{iter_id}.json"),
        exit_status=exit_status,
        result=result,
    )
    return agent.messages[-1]


if __name__ == "__main__":
    model_name = "gemini/gemini-2.5-flash"
    config_path = (
        "/home/changl8/TimeSeriesGym-research/agents/tsagent/"
        "TimeSeriesAgent/mini_swe_agent/src/minisweagent/config/github_issue.yaml"
    )
    code_dir = (
        "/home/changl8/TimeSeriesGym-research/runs/"
        "2025-10-22T04-49-50-GMT_run-group_tsagent/"
        "ventilator-pressure-prediction_4018139d-65f9-4de1-84f0-8867c8a26594/code"
    )
    log_dir = (
        "/home/changl8/TimeSeriesGym-research/runs/"
        "2025-10-22T04-49-50-GMT_run-group_tsagent/"
        "ventilator-pressure-prediction_4018139d-65f9-4de1-84f0-8867c8a26594/logs"
    )
    issue_prompt = "Please use random forest instead of xgboost in submission.py."
    iter_id = 0
    message_history = code_revision(
        code_dir, config_path, log_dir, model_name, issue_prompt, iter_id
    )
    # print(message_history[-1])
