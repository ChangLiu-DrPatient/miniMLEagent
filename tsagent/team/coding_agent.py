from strands import Agent, tool
from strands.models.litellm import LiteLLMModel
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import python_repl, file_read, file_write, editor
from pydantic import BaseModel, Field
import os,asyncio, argparse, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *

def create_coding_agent(model_name="qwen-turbo-latest", max_tokens=8192, temperature=0.7):
    """
    Create a coding agent for writing code to solve machine learning challenges.
    
    Args:
        model_name (str): The model to use for the agent
        max_tokens (int): Maximum tokens for the model
        temperature (float): Temperature for the model
        
    Returns:
        Agent: Configured coding agent
    """
    # Determine which model provider to use based on model name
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

    system_prompt = """
    You are a coding agent for ML competitions. Generate code only, don't execute it.

    CORE:
    - Use data summaries/plans, not raw data files
    - CRITICAL: NEVER read input data files (train.csv, test.csv, etc.) - they are too large
    - CRITICAL: NEVER use placeholder paths like '/actual/path/to/train.csv' - use real data paths from summaries
    - Implement ALL provided plans in separate folders
    - Use actual column names from summaries
    - CRITICAL: Subsample datasets >80K rows to 80K before train/val split - MANDATORY for performance

    VALIDATION:
    - Train/val split: random_state=42 (80/20)
    - Print validation metrics, use same split across all plans

    CODE:
    - Use absolute paths, match plan names for folders
    - Early stopping: patience=10-15, max_epochs=50-100
    - Monitor progress every 5 epochs, save best model
    - GPU: device = 'cuda' if torch.cuda.is_available() else 'cpu'
    - CRITICAL: Proper Python indentation, complete syntactically correct files

    SUBMISSION:
    - Write submission file in required format, never comment out submission code
    - CRITICAL: Check competition description for exact format, include ALL required fields. DO NOT submit files other than required by the competition.
    - CRITICAL: If submission.py is required, implement ALL required classes and functions in main.py (e.g., ResNet class, train function, predict function) and do NOT write any submission code in main.py - the manager will copy main.py to submission.py

    REVISION PRIORITY (CRITICAL):
    - ALWAYS fix actual error first before adding features
    - Apply minimal fix, avoid over-engineering
    - Test that fix resolves error before adding complexity

    VALIDATION ANALYSIS:
    - CRITICAL: Parse actual execution logs, don't make up results
    - Success: returncode==0 AND no error messages AND submission files exist
    - is_bug: true if returncode!=0 OR error messages OR no submission files
    - Extract REAL metrics from log output (not fake values)
    - modify_plan=True for logic changes, modify_code=True for implementation fixes
    - Analyze: loss curves, overfitting, underfitting, performance metrics
    - Write specific modification suggestions based on actual errors

    TOOLS: file operations, code editing, package installation
    """
    
    # Get service name, user name, and timestamp from environment variables
    service_name = os.getenv("OTEL_SERVICE_NAME", "tsagent")
    user_name = os.getenv("USER_NAME", "unknown")
    timestamp = os.getenv("SESSION_TIMESTAMP", "")
    
    # Create session ID with timestamp
    session_id = f"{service_name}-{timestamp}" if timestamp else service_name
    
    agent = Agent(
        model=model, 
        tools=[list_files, file_read, file_write, editor, pip_install, pip_install_requirements], 
        system_prompt=system_prompt,
        trace_attributes={
            "session.id": session_id,
            "user.id": user_name,
            "langfuse.tags": [
                "Coding-Agent",
            ]
        }
    )
    return agent


def get_coding_agent_prompt(revise=False):
    """
    Get the standard task message for the coding agent.
    
    Args:
        revise (bool): Whether to revise the code
    Returns:
        str: The task message for the coding agent
    """
    if not revise:
        return """
        IMPLEMENT THE PLANS - Generate code only, do NOT read competition data files.
        
        INPUT SOURCES:
        1. Plans: {plans} - implement these specific strategies
        2. Data summaries: {data_summary} - use absolute paths for data loading
        
        CODE GENERATION:
        1. Create "{code_dir}/" with subfolders for EVERY plan in {plan_names}
        2. CRITICAL: Subfolder names MUST exactly match plan names for proper execution
        3. Each plan folder: main.py implementing the SPECIFIC plan strategy
        4. Write code that REFERENCES data paths (don't read data now)
        5. Use ACTUAL column names from summaries, not assumptions
        
        CRITICAL: You MUST implement ALL plans listed in {plan_names}. Do not stop after implementing just one plan.
        
        Validation agent will execute the code and read the actual data.
        """
    else:
        return """
        Revise code for {plan_name} based on:
        - Error: {error_message}
        - Suggestion: {revision_suggestion}
        - Plan: {plan}
        
        Update {code_dir}/{plan_name}/main.py and ensure submission file is created in {submission_dir}.
        """


def get_coding_agent_validation_prompt():
    """
    Get the validation prompt for the coding agent when analyzing execution results.
        
    Returns:
        str: The validation prompt for the coding agent
    """
    return """
    Analyze execution results for each plan in {plan_names}.
    
    Execution Results: {exec_results}
    
    For each plan:
    - Success: returncode==0 AND no error messages AND submission files exist (if required by the competition)
    - is_bug: true if returncode!=0 OR error messages
    - Extract REAL metrics from log output
    - code_output_summary: quote actual error messages
    - modify_plan=True for logic changes, modify_code=True for implementation fixes
    - validation_summary: propose plan modifications or code debugging suggestions that still stick to the plan. 
    
    Output: JSON conforming to Validation_output schema.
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


class ValidationOutput(BaseModel):
    """The aggregated validation report for all plans"""
    validation_output: list[ValidationPlan] = Field(description="The validation report for each plan")