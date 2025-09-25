from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import file_read, file_write, http_request
from pydantic import BaseModel, Field
import os, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *
from system_prompts import CONTEXT_PLANNING_AGENT_SYSTEM_PROMPT

class SolutionPlan(BaseModel):
    """Analyze the challenge and the context to generate plans."""
    plan_name: str = Field(description="The name of the plan (no spaces allowed, use underscores or hyphens)")
    plan_description: str = Field(description="The description of the plan")
    plan_steps: list[str] = Field(description="The steps of the plan")
    plan_dependencies: list[str] = Field(description="The dependencies of the plan")

class ReferenceCode(BaseModel):
    """Reference code that solutions should reuse/reference/translate, their corresponding usage, and any notes"""
    path: str = Field(description="The absolute path to the reference code")
    usage: str = Field(description="The usage of the reference code")
    notes: str = Field(description="Any notes about the reference code")

class ContextPlanningOutput(BaseModel):
    """Structured output for combined context analysis and planning."""
    data_summary: str = Field(description="Summary of competition data folder structure and description including absolute paths to all input data files")
    reference_code: list[ReferenceCode] = Field(description="Absolute paths to the reference code that solutions should reuse/reference/translate, their corresponding usage, and any notes")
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
    system_prompt = CONTEXT_PLANNING_AGENT_SYSTEM_PROMPT
    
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
Analyze ONLY "{competition_data_source}" directory recursively using **list_files** and **file_read**.


1. Write data_summary.txt (≤200 words) in "{logs_dir}". Include:  
   - Competition description (from README/*.md).  
   - Absolute paths to all input data files (.csv, .tsv, .parquet, .json) strictly UNDER "{competition_data_source}".  
   - MUST Use `file_read(mode="lines", start_line=0, end_line=5)` for datasets (.csv, .tsv) and `file_read(mode="view")` for description files (.md, .txt, README).  
   - Input format, target variable, expected submission format.  
   - Feature list with data types.  
   - Description of data/description files only (exclude code).  
   - For reference code files (.py, .R, .cpp, .ipynb) strictly UNDER "{competition_data_source}":   
     • List absolute paths.  
     • Classify each with `usage = import | template | translate | unknown`.  
     • Add brief `notes` if classification is uncertain.

2. Write internet search results (≤550 words with URLs) → internet_search_results.txt in "{logs_dir}".

3. Generate EXACTLY {max_plans} solution plans. Each must:  
   - Use lowercase plan_name (underscores/hyphens).  
   - ≤300 words, include plan_steps + plan_dependencies (Python only).  
   - Reference actual columns from data_summary.  
   - Use 80/20 split (random_state=42), report metrics.  
   - Create submission file in "{submission_dir}".  
   - Deep learning → PyTorch + GPU.  
   - If reference code exists → explain how to use it (based on usage classification).

**Output:** JSON with:  
{{
  "data_summary": "string",
  "reference_code": [
    {{
      "path": "absolute path",
      "usage": "import | template | translate | unknown",
      "notes": "optional rationale"
    }}
  ],
  "internet_search_results": "string",
  "solution_plans": [ ... ]
}}
"""
    elif not revise:
        return """
Analyze ONLY "{competition_data_source}" directory recursively using **list_files** and **file_read**.


1. Write data_summary.txt (≤200 words) in "{logs_dir}". Include:  
   - Competition description (from README/*.md).  
   - Absolute paths to all input data files (.csv, .tsv, .parquet, .json) strictly UNDER "{competition_data_source}".  
   - MUST Use `file_read(mode="lines", start_line=0, end_line=5)` for datasets (.csv, .tsv) and `file_read(mode="view")` for description files (.md, .txt, README).  
   - Input format, target variable, expected submission format.  
   - Feature list with data types.  
   - Description of data/description files only (exclude code).  
   - For reference code files (.py, .R, .cpp, .ipynb) strictly UNDER "{competition_data_source}":  
     • List absolute paths.  
     • Classify each with `usage = import | template | translate | unknown`.  
     • Add brief `notes` if classification is uncertain.

2. Set internet_search_results = "".

3. Generate EXACTLY {max_plans} solution plans. Each must:  
   - Use lowercase plan_name (underscores/hyphens).  
   - ≤300 words, include plan_steps + plan_dependencies (Python only).  
   - Reference actual columns from data_summary.  
   - Use 80/20 split (random_state=42), report metrics.  
   - Create submission file in "{submission_dir}".  
   - Deep learning → PyTorch + GPU.  
   - If reference code exists → explain how to use it (based on usage classification).

**Output:** JSON with:  
{{
  "data_summary": "string",
  "reference_code": [
    {{
      "path": "absolute path",
      "usage": "import | template | translate | unknown",
      "notes": "optional rationale"
    }}
  ],
  "internet_search_results": "",
  "solution_plans": [ ... ]
}}
"""

    else:
        return """
Given the error message: {error_message}  
And the revision suggestion: {revision_suggestion}  
Refine ONLY the solution plan for "{plan_name}".

Requirements:  
- Keep JSON schema consistency:  
  {{
    "plan_name": "string (lowercase, no spaces, underscores or hyphens)",
    "plan_description": "string (≤300 words)",
    "plan_steps": ["detailed steps"],
    "plan_dependencies": ["Python packages only"]
  }}  
- Keep plan ≤300 words.  
- Align corrections with the revision suggestion.  
- Maintain consistency (80/20 split, GPU for DL, etc.).  
- If reference code is used:  
  • Do not read/summarize code files.  
  • Reference only their absolute paths and usage classification.  
  • Ensure fidelity to intended logic (preserve function/class names, preprocessing, I/O behavior).

**Output:**  
Return valid JSON for the **revised plan only**.
"""

