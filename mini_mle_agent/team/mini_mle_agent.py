import json
import os
import shutil
import subprocess
import sys
import time

from strands import Agent
from strands_tools import editor, file_read, file_write

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from execution_prompts import (
    DRAFT_INITIAL_CODE_PROMPT,
    DRAFT_PLAN_PROMPT,
    EPISODIC_MEMORY_UPDATE_PROMPT,
    GITHUB_BUG_REPORT_PROMPT,
    GITHUB_FEATURE_REQUEST_PROMPT,
    SUMMARIZE_COMPETITION_PROMPT,
    SYSTEM_PROMPT,
)

from ..utils import code_revision, create_model, generate_data_preview


class miniMLEAgent:
    def __init__(
        self,
        model_name="gpt-5-nano",
        max_tokens=8192,
        temperature=0.7,
        refiner_config_path=None,
        refiner_model_name="gemini/gemini-2.5-flash",
        competition_directory=None,
        code_dir=None,
        submission_dir=None,
        logs_dir=None,
        exec_timeout=800,
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system_prompt = SYSTEM_PROMPT
        self.refiner_config_path = refiner_config_path
        self.refiner_model_name = refiner_model_name
        self.competition_directory = competition_directory
        self.code_dir = code_dir
        self.submission_dir = submission_dir
        self.logs_dir = logs_dir
        self.exec_timeout = exec_timeout
        self.iter_id = 0
        self.model = create_model(
            model_name=model_name, max_tokens=max_tokens, temperature=temperature
        )
        self.agent = Agent(
            model=self.model,
            system_prompt=self.system_prompt,
            tools=[file_read, file_write, editor, code_revision],
            trace_attributes=self.get_tracing_attributes(),
        )
        # list of dicts, each dict contains the execution results of a plan
        self.execution_history = []
        # online summary of what has been tried
        self.episodic_memory = ""
        self.pkg_str = ", ".join(
            [
                "numpy",
                "pandas",
                "scikit-learn",
                "transformers",
                "xgboost",
                "lightGBM",
                "torch",
                "torchvision",
                "catboost",
            ]
        )
        self.ts_pkg_str = ", ".join(
            [
                "sktime",
                "statsforecast",
                "neuralforecast",
            ]
        )

    def get_tracing_attributes(self):
        """
        Get the tracing attributes for the agent
        """
        service_name = os.getenv("OTEL_SERVICE_NAME", "miniMLEAgent")
        user_name = os.getenv("USER_NAME", "unknown")
        timestamp = os.getenv("SESSION_TIMESTAMP", "")

        # Create session ID with timestamp
        session_id = f"{service_name}-{timestamp}" if timestamp else service_name
        trace_attributes = {
            "session.id": session_id,
            "user.id": user_name,
            "langfuse.tags": ["miniMLEAgent"],
        }
        return trace_attributes

    async def summarize_competition_directory(self):
        self.directory_preview = generate_data_preview(base_path=self.competition_directory)
        prompt = SUMMARIZE_COMPETITION_PROMPT.format(directory_preview=self.directory_preview)
        summary = ""
        async for event in self.agent.stream_async(prompt):
            if event.get("data"):
                summary += event["data"]
        return summary

    async def draft_plan(self):
        prompt = DRAFT_PLAN_PROMPT.format(pkg_str=self.pkg_str, ts_pkg_str=self.ts_pkg_str)
        plan = ""
        async for event in self.agent.stream_async(prompt):
            if event.get("data"):
                plan += event["data"]
        return plan

    async def draft_initial_code(self):
        code_can_read = self.directory_preview["code_files_to_read_later"]
        prompt = DRAFT_INITIAL_CODE_PROMPT.format(
            code_can_read=code_can_read, code_dir=self.code_dir, submission_dir=self.submission_dir
        )
        coding_output = ""
        async for event in self.agent.stream_async(prompt):
            if event.get("data"):
                coding_output += event["data"]
        self.episodic_memory = coding_output
        return coding_output

    async def execute_code_and_capture_log(self):
        """
        Execute the code "submission.py" under self.code_dir using subprocess.run
        and format the execution results
        """
        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, "submission.py"],
                cwd=self.code_dir,
                capture_output=True,
                text=True,
                timeout=self.exec_timeout,
            )
            duration = time.time() - start
            log = {
                "returncode": proc.returncode,
                "duration_sec": round(duration, 3),
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except subprocess.TimeoutExpired as e:
            duration = time.time() - start
            log = {
                "returncode": -1,
                "duration_sec": round(duration, 3),
                "stdout": e.stdout,
                "stderr": f"Timeout after {duration:.1f}s: {e.stderr}",
            }
        except Exception as e:
            duration = time.time() - start
            log = {
                "returncode": -2,
                "duration_sec": round(duration, 3),
                "stdout": "",
                "stderr": f"Error executing code: {e}",
            }
        self.execution_history.append(log)
        if self.iter_id == 0:
            # initial episodic memory
            self.episodic_memory += str(log)
        # save thie log to the self.logs_dir/exec_results/ using json.dump
        with open(
            os.path.join(self.logs_dir, "exec_results", f"iter_{self.iter_id}.json"), "w"
        ) as f:
            json.dump(log, f, indent=2, ensure_ascii=False)
        # save a copy of the code to self.logs_dir/code_history
        shutil.copytree(
            self.code_dir, os.path.join(self.logs_dir, "code_history", f"iter_{self.iter_id}")
        )
        return log

    async def format_log_as_github_issue(self, log):
        """
        Use the LLM to format execution log as a GitHub issue
        """
        if not log:
            return "No execution log provided"

        # Create a prompt for the LLM to format the log
        return_code = log.get("returncode", "Unknown")

        if return_code == 0:
            # Success case - generate feature request
            prompt = GITHUB_FEATURE_REQUEST_PROMPT.format(
                return_code=return_code,
                duration_sec=log.get("duration_sec", "Unknown"),
                code_dir=self.code_dir,
                exec_timeout=self.exec_timeout,
                stdout=log.get("stdout", ""),
                stderr=log.get("stderr", ""),
                episodic_memory=self.episodic_memory,
            )
        else:
            # Error case - generate bug report
            prompt = GITHUB_BUG_REPORT_PROMPT.format(
                return_code=return_code,
                duration_sec=log.get("duration_sec", "Unknown"),
                code_dir=self.code_dir,
                exec_timeout=self.exec_timeout,
                stdout=log.get("stdout", ""),
                stderr=log.get("stderr", ""),
                episodic_memory=self.episodic_memory,
            )

        try:
            # Use the agent's model to generate the GitHub issue
            response = ""
            async for event in self.agent.stream_async(prompt):
                if event.get("data"):
                    response += event["data"]
            return response
        except Exception as e:
            return f"Error formatting GitHub issue: {e}"

    async def refine_code(self, issue_prompt: str):
        """
        Refine the code "submission.py" under self.code_dir using the code revision tool
        """
        result = self.agent.tool.code_revision(
            code_dir=self.code_dir,
            config_path=self.refiner_config_path,
            logs_dir=self.logs_dir,
            model_name=self.refiner_model_name,
            issue_prompt=issue_prompt,
            iter_id=self.iter_id,
        )
        return result

    async def update_episodic_memory(self, revision_summary, exec_log):
        prompt = EPISODIC_MEMORY_UPDATE_PROMPT.format(
            prev_episodic=self.episodic_memory, revision_summary=revision_summary, log=exec_log
        )
        new_episodic_memory = ""
        async for event in self.agent.stream_async(prompt):
            if event.get("data"):
                new_episodic_memory += event["data"]
        self.episodic_memory = new_episodic_memory
        return new_episodic_memory
