from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import file_read, file_write, http_request
from pydantic import BaseModel, Field
import os, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *

class SolutionPlan(BaseModel):
    """Analyze the challenge and the context to generate plans."""
    plan_name: str = Field(description="The name of the plan (no spaces allowed, use underscores or hyphens)")
    plan_description: str = Field(description="The description of the plan")
    plan_steps: list[str] = Field(description="The steps of the plan")
    plan_dependencies: list[str] = Field(description="The dependencies of the plan")

class ContextPlanningOutput(BaseModel):
    """Structured output for combined context analysis and planning."""
    data_summary: str = Field(description="Summary of competition data folder structure and description including absolute paths to all input data files")
    internet_search_results: str = Field(description="Internet search results")
    solution_plans: list[SolutionPlan] = Field(
        description="List of solution strategies to implement",
    )


def create_context_planning_agent(model_name="claude-3-5-sonnet-20241022", max_tokens=8192, temperature=0.7):
    """
    Create a combined context and planning agent for analyzing competition data and generating solution plans.
    
    Args:
        model_name (str): The model to use for the agent
        max_tokens (int): Maximum tokens for the model
        temperature (float): Temperature for the model
        
    Returns:
        Agent: Configured combined context+planning agent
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
    # Streamlined system prompt for combined context analysis and planning
    system_prompt = """
    You are a context analysis and planning agent for ML competitions.
    
    TASK: Analyze competition data to generate data summary and 1-max_plans solution plans.
    
    CORE PLAN REQUIREMENTS:
    - Generate EXACTLY max_plans distinct, implementable plans (not more, not less)
    - Each plan must have unique strategy (deep learning, traditional ML, etc.)
    - Plan names MUST NOT contain spaces (use underscores or hyphens)
    - Plans MUST reference ACTUAL column names from data_summary.txt
    - All plans use same train/validation split (80/20, random_state=42)
    - Include validation metrics calculation and console output
    - Prefer PyTorch for deep learning, prioritize GPU usage
    - Include submission file creation and placement in the plan
    
    DATA SUMMARY REQUIREMENTS:
    - Competition description summary from *.md/README files
    - ABSOLUTE paths to all input data files
    - What each file contains
    - Input format, target variable, expected submission format
    - Complete feature list with data types
    
    Use tools to examine competition files and optionally search the internet for relevant informations and possible solution strategies.
    """
    
    # Get service name, user name, and timestamp from environment variables
    service_name = os.getenv("OTEL_SERVICE_NAME", "tsagent")
    user_name = os.getenv("USER_NAME", "unknown")
    timestamp = os.getenv("SESSION_TIMESTAMP", "")
    
    # Create session ID with timestamp
    session_id = f"{service_name}-{timestamp}" if timestamp else service_name
    
    agent = Agent(
        model=model, 
        tools=[list_files, file_read, file_write, http_request], 
        system_prompt=system_prompt,
        trace_attributes={
            "session.id": session_id,
            "user.id": user_name,
            "langfuse.tags": [
                "Context-Planning-Agent",
            ]
        }
    )
    return agent


def get_context_planning_agent_prompt(retrieve=False, revise=False):
    """
    Get the standard task message for the combined context+planning agent.
    
    Args:
        retrieve (bool): Whether to retrieve information from the internet
        
    Returns:
        str: The task message for the combined agent
    """
    if retrieve:    
        return """
        Analyze "{competition_data_source}" directory:
        1. Directory structure and Description summary → data_summary.txt in "{logs_dir}" (≤200 words)
           MUST INCLUDE:
           - Competition description summary from *.md/README files
           - ABSOLUTE paths to ALL input data files (train.csv, test.csv, etc.)
           - Input format, target variable, submission format
           - List all input features, data types, column names, target variable name
        2. Internet search for relevant informations and possible solution strategies → internet_search_results.txt in "{logs_dir}" (≤550 words, include URLs)
        3. Based on the above results, generate EXACTLY {max_plans} concise coding plans (<150 words each). Each plan MUST address:
            A. Data processing approach (specify ACTUAL column names from data_summary.txt)
            B. Model implementation strategy  
            C. Validation strategy (train/val split with random_state=42, metrics calculation)
            D. Output format and submission file creation
            E. Place what submission files in {submission_dir}

           CRITICAL: Plans MUST reference specific features identified in the Directory structure and Description summary
           CRITICAL: Plan names MUST NOT contain spaces (use underscores or hyphens)
           VALIDATION: All plans must use same split for fair comparison, include validation metrics
           DEEP LEARNING: If using neural networks, prefer PyTorch over TensorFlow
           GPU ACCELERATION: Deep learning plans must prioritize GPU usage for training acceleration
        Output in JSON format
        
        MANDATORY: Use file_write tool for ALL files.
        READ ONLY: Small competition description files (*.md, README files, etc.)
        DO NOT READ: Input files (e.g., *.csv) - analyze structure only.
        """
    elif not revise:
        return """
        Analyze "{competition_data_source}" directory:
        1. Directory structure and Description summary → data_summary.txt in "{logs_dir}" (≤200 words)
           MUST INCLUDE:
           - Competition description summary from *.md/README files
           - ABSOLUTE paths to ALL input data files (train.csv, test.csv, etc.)
           - Input format, target variable, submission format
           - List all input features, data types, column names, target variable name
        2. Generate EXACTLY {max_plans} concise coding plans (<100 words each). Each plan MUST address:
            A. Data processing approach (specify ACTUAL column names from data_summary.txt)
            B. Model implementation strategy  
            C. Validation strategy (train/val split with random_state=42, metrics calculation, SAME across plans)
            D. Output format and submission file creation
            E. Place what submission files in {submission_dir}

           CRITICAL: Plans MUST reference specific features identified in the Directory structure and Description summary
           CRITICAL: Plan names MUST NOT contain spaces (use underscores or hyphens)
           VALIDATION: All plans must use same split for fair comparison, include validation metrics
           DEEP LEARNING: If using neural networks, prefer PyTorch over TensorFlow
           GPU ACCELERATION: Deep learning plans must prioritize GPU usage for training acceleration
        Output in JSON format
        
        MANDATORY: Use file_write tool for ALL files.
        READ ONLY: Small competition description files (*.md, README files, etc.)
        DO NOT READ: Input files (e.g., *.csv) - analyze structure only.
        """
    else:
        return """
        Given the error message {error_message} and the revision suggestion {revision_suggestion},
        Refine the solution plan for {plan_name}. Keep concise. Output in JSON.
        """