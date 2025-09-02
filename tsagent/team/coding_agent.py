from strands import Agent, tool
from strands.models.litellm import LiteLLMModel
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import python_repl, file_read, file_write, editor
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

    # Enhanced system prompt that includes file writing capabilities
    system_prompt = """
    You are a coding agent that writes code to solve SPECIFIC machine learning competitions. 
    
    CORE REQUIREMENTS:
    - Use data summaries and plans to understand the task
    - Generate code for EXACT competition task, not generic ML
    - Follow EXACT submission format from competition description
    - DO NOT execute code - only generate it
    - Use ACTUAL column names and data structure from summaries
    - DO NOT read input/sample files (*.csv) - use summaries only
    - CRITICAL: Implement ALL plans provided, not just one
    - CRITICAL: ALWAYS subsample datasets >80K rows to 80K rows before processing
    - ALWAYS check dataset size after loading: if len(train_data) > 80000, subsample to 80K rows
    - Do this BEFORE any train/val split, this is MANDATORY for datasets >80K rows

    VALIDATION REQUIREMENTS:
    - Use train/validation split with random_state=42 (80% train, 20% validation)
    - Calculate and print validation metrics (MAE, RMSE, accuracy, etc.)
    - Train final model on full training data for submission
    - PRINT validation results to console for comparison
    - Use SAME split for all plans

    CODE REQUIREMENTS:
    - Use specific column names from data summary
    - Reference actual feature columns from plans
    - Use absolute paths for data loading
    - Subfolder names MUST exactly match plan names for proper execution
    - First subsample large datasets (>80K rows) to 80K rows, then split into train/val
    - Use max_epochs variable (not hard-coded)
    - Implement early stopping with patience=10-15, max_epochs=50-100
    - Add progress monitoring every 5 epochs
    - Save best model during training
    
    DEEP LEARNING REQUIREMENTS:
    - ALWAYS use GPU if available: device = 'cuda' if torch.cuda.is_available() else 'cpu'
    - Move models and data to GPU: model.to(device), data.to(device)

    SUBMISSION:
    - Create submission files in required format
    - Place files in correct directory
    - Generate predictions for ALL test cases
    - Match test set format and length exactly
    - Process test data in entirety
    - Apply same preprocessing as training data
    
    PACKAGE INSTALLATION:
    - Install required packages using pip_install() if not available
    - Use pip_install_requirements() for multiple dependencies
    - Install packages before code execution if needed
    
    You have access to data summaries, coding plans, and tools to list, read, write files, edit code, and install Python packages.
    """
    
    agent = Agent(
        model=model, 
        tools=[list_files, file_read, file_write, editor, pip_install, pip_install_requirements], 
        system_prompt=system_prompt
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
        5. Follow EXACT submission format from competition description
        6. Use ACTUAL column names from summaries, not assumptions
        7. Validation strategy: train/val split with random_state=42, metrics calculation, SAME across ALL plans
        
        
        CRITICAL: You MUST implement ALL plans listed in {plan_names}. Do not stop after implementing just one plan.
        
        SUBSAMPLING REQUIREMENT:
        - CRITICAL: ALWAYS check dataset size after loading: if len(train_data) > 80000, subsample to 80K rows
        - Do this BEFORE splitting into train/validation sets
        
        GPU ACCELERATION:
        - For deep learning: use GPU if available, implement device selection
        
        SUBMISSION:
        - Use {submission_dir} for all submission files
        - Create submission file using test set, if any
        - Follow the EXACT format specified in competition description
        
        Validation agent will execute the code and read the actual data.
        """
    else:
        return """
        Errors: {error_message_list}
        Revise code and save to same files
        """
    