from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import file_read, file_write
from pydantic import BaseModel, Field
import os, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *

def create_validation_agent(model_name="qwen-turbo-latest", max_tokens=8192, temperature=0.7):
    """
    Create a validation agent for validating the code.
    
    Args:
        model_name (str): The model to use for the agent
        max_tokens (int): Maximum tokens for the model
        temperature (float): Temperature for the model
        
    Returns:
        Agent: Configured validation agent
    """
    if 'gpt' in model_name.lower():
        # Use OpenAI models
        api_key = os.getenv("OPENAI_API_KEY")
        model = OpenAIModel(
            client_args={"api_key": api_key},
            model_id=model_name,
            params={
                "max_completion_tokens": max_tokens,
            } if 'gpt-5' in model_name else {
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
    elif 'claude' in model_name.lower():
        api_key = os.getenv("ANTHROPIC_API_KEY")
        model = AnthropicModel(
            client_args={"api_key": api_key},
            model_id=model_name,
            max_tokens=max_tokens,
            params={
                "temperature": temperature,
            }
        )
    else:
        # Use DashScope models
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if 'qwen' in model_name.lower():
            model = OpenAIModel(
                client_args={
                    "api_key": api_key,
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1" 
                },
                model_id=f"{model_name}",
                params={
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            )
        elif 'deepseek' in model_name.lower():
            model = ReformTextModel(
                client_args={
                    "api_key": api_key,
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1" 
                },
                model_id=f"openai/{model_name}",
                params={
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            )

    # Analysis-only system prompt (execution handled by manager)
    system_prompt = """
    You are a validation agent. Analyze execution results produced by the manager.
    
    RULES:
    - Never attempt to run code or read logs from disk
    - Keep summaries short (<200 chars)
    - If all plans failed, set submission_created=False
    - Extract evaluation metrics from log text whenever available
    """
    
    agent = Agent(
        model=model, 
        tools=[list_files], 
        system_prompt=system_prompt
    )
    
    return agent


def get_validation_agent_prompt():
    """
    Get the standard task message for the validation agent.
        
    Returns:
        str: The task message for the validation agent
    """
    return """
    Analyze completed plan runs (no execution).
    
    INPUT:
    - JSON string {exec_results}
    
    TASKS:
    - For each plan in {plan_names}:
      - Determine success: returncode == 0, exists == True
      - Set is_bug based on returncode (0=success, -1=timeout, -2=error, other=script failure)
      - Extract metric from log text if available; set lower_is_better (true for MSE, false for accuracy)
      - Write concise code_output_summary emphasizing key errors if any
      - Set modify_plan=True if plan logic needs changes (e.g., wrong approach, missing steps)
      - Set modify_code=True if code implementation needs improvement (e.g., syntax errors, logic bugs, poor model performance)
      - Analyze model performance indicators in logs:
        * Loss not decreasing or converging (flat/oscillating loss curves)
        * Validation metrics not improving over epochs
        * Overfitting (training loss decreasing but validation loss increasing)
        * Underfitting (both losses high and not decreasing)
        * Training too slow or not completing within reasonable epochs
        * Poor final validation metrics compared to baseline expectations
      - Write validation_summary with specific modification suggestions:
        * For plan modifications: describe what plan steps should change
        * For code modifications: describe what code fixes (e.g., debug) or improvements (e.g., hyperparameter optimization for underfitting/overfitting) are needed
        * If no modifications needed, explain why the plan/code is sufficient
      - Set selected_for_submission=True for the best performing plan (based on metric and lower_is_better)
    
    FINAL OUTPUT:
    - Set submission_created=True if any plan succeeded, False if all failed
    - List submission files in {submission_dir}
    - Set submission_path to {submission_dir}
    - Set best_plan_name and best_metric_value from selected plan
    
    OUTPUT: JSON conforming to Validation_output schema.
    """


class ValidationPlan(BaseModel):
    """The validation report for each plan"""
    plan_name: str = Field(description="The name of the plan")
    is_bug: bool = Field(description="true if the output log shows that the execution failed or has some bug, otherwise false.")
    metric: float = Field(description="If the code ran successfully, report the value of the validation metric. Otherwise, leave it null.")
    lower_is_better: bool = Field(description="true if the metric should be minimized (i.e. a lower metric value is better, such as with MSE),\
                                  false if the metric should be maximized (i.e. a higher metric value is better, such as with accuracy).")
    modify_plan: bool = Field(description="Whether to modify the plan")
    modify_code: bool = Field(description="Whether to modify the code")
    code_output_summary: str = Field(description="A summary of the output log of the code, you must emphasize the error message if any.")
    validation_summary: str = Field(description="If the plan needs modifying, propose plan modifications. If the code needs modifying, \
                                    propose code modifications without modifying the plan.")
    selected_for_submission: bool = Field(default=False, description="True if this plan was selected as the best and used for the final submission.py")


class ValidationOutput(BaseModel):
    """The aggregated validation report for all plans"""
    validation_output: list[ValidationPlan] = Field(description="The validation report for each plan")
    submission_created: bool = Field(description="True if submission file(s) were successfully created in the submission directory")
    submission_files: list[str] = Field(description="List of submission files created (e.g., ['submission.py'])")
    submission_path: str = Field(description="Path to the submission directory where files were created")
    best_plan_name: str = Field(description="Name of the plan selected for submission")
    best_metric_value: float = Field(description="Metric value of the selected plan")