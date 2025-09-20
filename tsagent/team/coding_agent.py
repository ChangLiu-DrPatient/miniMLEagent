from strands import Agent, tool
from strands.models.litellm import LiteLLMModel
from strands.models.openai import OpenAIModel
from strands.models.anthropic import AnthropicModel
from strands_tools import python_repl, file_read, file_write, editor
from pydantic import BaseModel, Field
import os,asyncio, argparse, sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from utils import *
from system_prompts import CODING_AGENT_SYSTEM_PROMPT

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

    system_prompt = CODING_AGENT_SYSTEM_PROMPT
    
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
🚀 IMPLEMENT THE PLANS — Generate code only. Do NOT read competition data files directly.

INPUTS:
1. Plans: {plans} → implement exactly as written.
2. Data summary: {data_summary} → absolute paths and real column names only.
3. Reference code: {reference_code} → you MUST read each file with file_read(mode="view") before coding.  
   - If labeled **import**, reuse via imports.  
   - If labeled **template**, follow structure and adapt logic, preserving preprocessing, functions, classes, and I/O.  
   - If labeled **translate**, you MUST reimplement it in the specified target framework) inside `submission.py`.  
    🚫 Do NOT import these files. 
    ✅ Preserve original function/class names and logic while rewriting.  

📂 CODE GENERATION REQUIREMENTS
1. Create "{code_dir}/" with one subfolder per plan in {plan_names}.
2. Each subfolder must contain a runnable "submission.py".
3. Code must:
   - Use absolute paths (no placeholders).
   - Reference only actual column names from the data summary.
   - Be syntactically correct, consistently indented, runnable.
   - Include 80/20 train/val split (random_state=42), print metrics.
   - Subsample >80K rows before splitting.
   - For deep learning: PyTorch only, device = "cuda" if available.
   - Always set random seeds for reproducibility.

⚠️ CRITICAL RULES
- Implement ALL plans in {plan_names}.
- Do NOT insert placeholders like "/path/to/train.csv".
- No inline comments — code must be functional only.
- Submissions must be based on **test set predictions only**, never validation.
- Reference code must be used according to the system rules.

ℹ️ The manager will execute the code. You only generate the Python files.
"""


    else:
        return """
♻️ REVISE CODE — Apply atomic, line-specific fixes.

Revise code for plan: {plan_name}  
Inputs:
- Error: {error_message}
- Suggestion: {revision_suggestion} (may include file + line numbers)
- Original plan: {plan}

📂 FILE TO UPDATE
- {code_dir}/{plan_name}/submission.py  
- Must remain runnable and produce submission in {submission_dir}.

⚠️ CRITICAL
- Apply the atomic fix **exactly where indicated (file + line numbers)**.  
- Do NOT rewrite unrelated parts of the code.  
- Retain submission logic + validation.  
- Use absolute paths and real column names only.  
- If deep learning: PyTorch only; `device = "cuda" if torch.cuda.is_available() else "cpu"`.  
- Fully functional Python, consistent indentation, no comments.  
- Submission files MUST be generated from **test set predictions only**.  
- Do NOT re-read reference code during revisions.  
  • If the error is about fidelity, adjust implementation at the referenced lines per system rules.

✅ GOAL
Correct {plan_name} with the smallest possible change so it runs error-free and outputs a valid submission file.
"""



def get_coding_agent_validation_prompt():
    return """
    🔎 VALIDATION & LOG ANALYSIS

Analyze execution results for each plan in {plan_names}.

Execution Results: {exec_results}

For each plan in {plan_names}, produce exactly one validation report entry.

1. ✅ SUCCESS / BUG STATUS
- is_bug = true if returncode != 0 OR error messages OR missing submission file(s).
- is_bug = false only if returncode == 0 AND no error messages AND submission file(s) exist.

2. 📊 METRIC
- Extract the REAL validation metric from the logs.
- Set to null if execution failed.
- Specify lower_is_better:
  - true if the metric should be minimized (e.g., loss, MSE).
  - false if the metric should be maximized (e.g., accuracy, F1).
- Never fabricate values.

3. 📝 SUMMARIES
- code_output_summary: concise, line-specific report of the log output.  
  - If error occurred, quote the **exact error message with file + line number** (e.g., `File "submission.py", line 42: NameError`).  
  - If successful, summarize key outputs (metrics, training progress).  

- validation_summary: targeted improvement suggestions.  
  - Must point to the exact file and line(s) where fixes should be applied.  
  - If is_bug = true → propose atomic fixes at the exact location.  
  - If not is_bug (over/underfitting, weak metrics) → propose specific hyperparameter/model changes.  
  - If reference code is not empty:
    - Always check **fidelity to reference code**:  
        • For helper/utility files → verify import statements and usage at the relevant lines.  
        • For template/scaffold files → check structure, functions, preprocessing, and I/O were preserved line by line.  
        • For files labeled **translate** → importing them is a fidelity violation. Verify they are rewritten in the target framework.  
        • If divergence exists, reference the mismatched section and propose corrections.  
        • If fidelity to reference code was violated, set modify_code = True and propose fixes. 
        • ALWAYS comment on the fidelity to reference code in the validation summary, whether it was violated or not.
  - Summary must be ≤5 sentences followed by a single markdown code block with the fix.

4. 🔧 REVISION FLAGS
- modify_plan = true if the plan's strategy/logic needs revision.  
- modify_code = true if implementation errors, performance issues, or **reference code fidelity violations** require fixes.  

📦 OUTPUT FORMAT
Return valid JSON conforming exactly to this schema:  

{{
"validation_output": [
    {{
    "plan_name": "string",
    "is_bug": "boolean",
    "metric": "float or null",
    "lower_is_better": "boolean",
    "modify_plan": "boolean",
    "modify_code": "boolean",
    "code_output_summary": "string",
    "validation_summary": "string"
    }}
]
}}

⚠️ CRITICAL:
- One ValidationPlan per plan in {plan_names}.
- No omissions or merges.
- All summaries MUST reference **exact file + line numbers** when errors or fixes are suggested.
- Do NOT add new features unless directly required to fix fidelity/performance.
- If reference code is not empty: 
    - ALWAYS check fidelity to reference code.
    - ALWAYS comment on the fidelity to reference code in the validation summary.
    - ALWAYS set modify_code = True if fidelity to reference code was violated.
"""



class ValidationPlan(BaseModel):
    """The validation report for each plan, including log analysis, metric extraction, and fidelity checks."""
    
    plan_name: str = Field(description="The name of the plan")
    is_bug: bool = Field(description="true if the execution log shows a failure (returncode != 0, error messages, or missing submission), otherwise false.")
    metric: float = Field(description="If the code ran successfully, report the actual validation metric extracted from logs. Otherwise, leave it null.")
    lower_is_better: bool = Field(description="true if the metric should be minimized (e.g., loss, MSE); false if the metric should be maximized (e.g., accuracy, F1).")
    modify_plan: bool = Field(description="true if the plan's logic, strategy, or approach requires modification.")
    modify_code: bool = Field(description="true if the implementation requires changes due to bugs, weak performance, or fidelity issues (divergence from reference code).")
    code_output_summary: str = Field(description="A concise summary of the execution log. If errors exist, emphasize the exact error message. If successful, report key outputs (metrics, training progress).")
    validation_summary: str = Field(description="Propose improvements. If the plan needs modification, describe plan changes. "
                    "If the code needs modification due to bugs, poor performance, or reference code fidelity issues, "
                    "propose targeted fixes without altering the plan's intent. Keep the explanation ≤3 sentences followed by one code block.")



class ValidationOutput(BaseModel):
    """The aggregated validation report for all plans, including bug detection, performance evaluation, and fidelity checks."""
    validation_output: list[ValidationPlan] = Field(
        description="List of validation reports, one per plan. Each report includes execution status, metrics, errors, performance notes, and fidelity assessments."
    )
