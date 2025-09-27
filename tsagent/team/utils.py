from strands.models.litellm import LiteLLMModel
from strands import tool
from glob import glob
import os
class ReformTextModel(LiteLLMModel):
    """LiteLLM model with DeepSeek-compatible message formatting."""
    
    def format_request_messages(self, messages, system_prompt=None):
        """Format messages for DeepSeek API by flattening content blocks to strings."""
        # First get the parent's formatted messages
        parent_messages = super().format_request_messages(messages, system_prompt)
        
        # Then flatten the content field for each message
        # if 'deepseek' in self.config['model_id']:
        flattened_messages = []
        for message in parent_messages:
            flattened_message = message.copy()
            if "content" in flattened_message:
                # print('###OLD', flattened_message["content"])
                flattened_message["content"] = self._flatten_content(flattened_message["content"])
                # print('###NEW', flattened_message["content"])
                
            flattened_messages.append(flattened_message)
            
        return flattened_messages
    
    def _flatten_content(self, content):
        """Flatten content blocks to a single string for DeepSeek API."""
        if isinstance(content, str):
            return content
        
        if isinstance(content, list):
            # Join all text blocks into a single string
            text_parts = []
            for block in content:
                if isinstance(block, dict):
                    if "text" in block:
                        text_parts.append(block["text"])
                    elif "type" in block and block["type"] == "text" and "text" in block:
                        text_parts.append(block["text"])
                elif isinstance(block, str):
                    text_parts.append(block)
            
            return " ".join(text_parts) if text_parts else ""
        
        # Fallback: convert to string
        return str(content) if content else ""

# Stream the response from the agent
async def process_streaming_response(agent, query):
    tool_count = 0
    previous_tool_use = None

    async for event in agent.stream_async(query):
        # Print reasoning text if present
        if event.get("reasoningText"):
            print(event["reasoningText"], end="")

        # Print text chunk, add newline if complete
        if event.get("data"):
            print(event["data"], end="" if not event.get("complete", False) else "\n", flush=True)

        # Print tool usage if a new tool is being used
        if event.get("current_tool_use") and event["current_tool_use"].get("name"):
            tool = event["current_tool_use"]
            if previous_tool_use != tool:
                previous_tool_use = tool
                tool_count += 1
                print(f"\nTool #{tool_count}: {tool['name']}", flush=True)

        # If complete and data, print a newline (already handled above, but included for clarity)
        if event.get("complete", False) and event.get("data"):
            print("\n")
    
# Callback handler
def tooluse_callback_handler(**kwargs):
    # Process stream data
    # if "data" in kwargs:
    #     print(f"MODEL OUTPUT: {kwargs['data']}")
    if "current_tool_use" in kwargs and kwargs["current_tool_use"].get("name"):
        print(f"\nUSING TOOL: {kwargs['current_tool_use']['name']}")    

# Custom Tools:
@tool
def letter_counter(word: str, letter: str) -> int:
    """
    Count occurrences of a specific letter in a word.

    Args:
        word (str): The input word to search in
        letter (str): The specific letter to count

    Returns:
        int: The number of occurrences of the letter in the word
    """
    if not isinstance(word, str) or not isinstance(letter, str):
        return 0

    if len(letter) != 1:
        raise ValueError("The 'letter' parameter must be a single character")

    return word.lower().count(letter.lower())

# Context agent custom tools:
@tool
def list_files(directory: str) -> list[str]:
    """List all files in a directory recursively"""
    try:
        files = glob(f'{directory}/**/*', recursive=True)
        file_path_list = []
        for file_name in files:
            if os.path.isfile(file_name):  # Only include actual files
                file_path_list.append(os.path.abspath(file_name))
        return file_path_list
    except Exception as e:
        print(f"Error listing files in {directory}: {e}")
        return []

# Validation agent custom tools:

@tool
def pip_install(package_name: str) -> str:
    """
    Install a Python package using pip.
    
    Args:
        package_name (str): The package name to install (e.g., 'torch', 'tensorflow', 'numpy')
        
    Returns:
        str: Success/failure message with details
    """
    import subprocess
    import sys
    
    try:
        # Use the current Python executable to ensure we're installing to the right environment
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", package_name
        ], capture_output=True, text=True, timeout=300)  # 5 minute timeout
        
        if result.returncode == 0:
            return f"Successfully installed {package_name}. Output: {result.stdout}"
        else:
            return f"Failed to install {package_name}. Error: {result.stderr}"
            
    except subprocess.TimeoutExpired:
        return f"Timeout while installing {package_name} (took longer than 5 minutes)"
    except Exception as e:
        return f"Error installing {package_name}: {str(e)}"

@tool
def pip_install_requirements(requirements_file: str) -> str:
    """
    Install packages from a requirements.txt file using pip.
    
    Args:
        requirements_file (str): Path to the requirements.txt file
        
    Returns:
        str: Success/failure message with details
    """
    import subprocess
    import sys
    import os
    
    if not os.path.exists(requirements_file):
        return f"Requirements file not found: {requirements_file}"
    
    try:
        # Use the current Python executable to ensure we're installing to the right environment
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", requirements_file
        ], capture_output=True, text=True, timeout=600)  # 10 minute timeout for multiple packages
        
        if result.returncode == 0:
            return f"Successfully installed packages from {requirements_file}. Output: {result.stdout}"
        else:
            return f"Failed to install packages from {requirements_file}. Error: {result.stderr}"
            
    except subprocess.TimeoutExpired:
        return f"Timeout while installing packages from {requirements_file} (took longer than 10 minutes)"
    except Exception as e:
        return f"Error installing packages from {requirements_file}: {str(e)}"