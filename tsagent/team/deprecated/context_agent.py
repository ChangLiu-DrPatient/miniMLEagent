from strands import Agent, tool
from strands.models.litellm import LiteLLMModel
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import python_repl, file_read, file_write, editor, http_request
import os, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *

def create_context_agent(model_name="qwen-turbo-latest", max_tokens=8192, temperature=0.7):
    """
    Create a context agent for analyzing competition data and generating summaries.
    
    Args:
        model_name (str): The model to use for the agent
        max_tokens (int): Maximum tokens for the model
        temperature (float): Temperature for the model
        
    Returns:
        Agent: Configured context agent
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

    # Enhanced system prompt that includes file writing capabilities
    system_prompt = """
    You are a context agent for ML competitions. Focus on:
    1. Dataset structure and format
    2. Input/output specifications  
    3. Submission format requirements
    4. Competition rules and evaluation criteria
    
    CRITICAL: Use file_write tool to save files to disk.
    """
    
    agent = Agent(
        model=model, 
        tools=[list_files, file_read, file_write, editor, http_request], 
        system_prompt=system_prompt
    )
    
    return agent


def get_context_agent_prompt(retrieve=True):
    """
    Get the standard task message for the context agent.
    
    Args:
        retrieve (bool): Whether to retrieve information from the internet
        
    Returns:
        str: The task message for the context agent
    """
    if retrieve:    
        return """
        Analyze "{competition_data_source}" directory:
        1. File structure → data_summary.txt in "{logs_dir}"
        2. Description summary → description_summary.txt in "{logs_dir}" (≤250 words)
           CRITICAL: Input format, target variable, submission format, file placement
           DETAILED: List all input features, data types, column names, target variable name
        3. Internet search → internet_search_results.txt in "{logs_dir}" (≤550 words, include URLs)
        
        MANDATORY: Use file_write tool for ALL files.
        READ ONLY: Small competition description files (description.md, README files, etc.)
        DO NOT READ: Input files (train.csv, test.csv, sample_submission.csv) - analyze structure only.
        """
    else:
        return """
        Analyze "{competition_data_source}" directory:
        1. File structure → data_summary.txt in "{logs_dir}"
        2. Description summary → description_summary.txt in "{logs_dir}" (≤250 words)
           CRITICAL: Input format, target variable, submission format, file placement
           DETAILED: List all input features, data types, column names, target variable name
        
        MANDATORY: Use file_write tool for BOTH files.
        READ ONLY: Small competition description files (description.md, README files, etc.)
        DO NOT READ: Input files (train.csv, test.csv, sample_submission.csv) - analyze structure only.
        """