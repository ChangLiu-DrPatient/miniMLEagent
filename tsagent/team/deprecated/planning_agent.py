from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import file_read, file_write, editor
from pydantic import BaseModel, Field
import os, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *

def create_planning_agent(model_name="gpt-4o-mini", max_tokens=8192, temperature=0.7):
    """
    Create a planning agent for planning the step of the workflow.
    
    Args:
        model_name (str): The model to use for the agent
        max_tokens (int): Maximum tokens for the model
        temperature (float): Temperature for the model
        
    Returns:
        Agent: Configured planning agent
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

    # Enhanced system prompt that includes file writing capabilities
    system_prompt = """
    You are a planning agent. Generate concise plans with distinct strategies (<150 words each). Output in JSON.
    Focus on submission format requirements and file placement.
    """
    
    agent = Agent(
        model=model, 
        tools=[list_files, file_read, file_write, editor], 
        system_prompt=system_prompt
    )
    
    return agent


def get_planning_agent_prompt(revise=False):
    """
    Get the standard task message for the planning agent.
    
    Args:
        revise (bool): Whether to revise the plan
        
    Returns:
        str: The task message for the planning agent
    """
    if not revise:
        return """
        Data: "{competition_data_source}"
        Context: "{context_agent_output}"
        Read summaries from "{logs_dir}"
        
        Generate 1-{max_plans} concise plans (<150 words each). Each plan should address:
        1. Data processing approach
        2. Model implementation strategy  
        3. Output format and submission file creation
        4. Where submission files should be placed
        
        Output in JSON format.
        """
    else:
        return """
        Error: "{error_message}"
        Refine plans. Keep concise. Output in JSON.
        """


class Plan(BaseModel):
    """Analyze the challenge and the context to generate plans."""
    plan_name: str = Field(description="The name of the plan")
    plan_description: str = Field(description="The description of the plan")
    plan_steps: list[str] = Field(description="The steps of the plan")
    plan_dependencies: list[str] = Field(description="The dependencies of the plan")


class Plan_output(BaseModel):
    """Analyze the challenge and the context to generate plans."""
    plan_output: list[Plan] = Field(description="The generated plans")