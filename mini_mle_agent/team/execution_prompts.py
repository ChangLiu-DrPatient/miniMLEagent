"""
Execution Prompts for AideStyleAgent

This module contains all prompts used by the AideStyleAgent for various execution tasks.
These are not system prompts but rather task-specific prompts for code execution and formatting.
"""

# System Prompt for miniMLEAgent
SYSTEM_PROMPT = """You are an expert ML Engineer specializing in time-series analysis and \
data science competitions.
Analyze tasks, write production-quality code, and iteratively refine based on \
execution feedback.

## TOOLS
- **file_read/write**: Read competition files, write code files
- **editor**: Make precise code edits
- **code_revision**: Invoke refiner agent with GitHub-style issues for bug fixes or improvements

## CRITICAL RULES

**Code Quality:**
- Write complete, executable code - NO placeholders, TODOs, or comments
- Set all random seeds to 42 (random, numpy, torch)
- PyTorch for deep learning, use GPU when available

**Data & Training:**
- Subsample datasets > 80K rows to 80K
- 80/20 train/val split with `random_state=42`
- Print validation metrics to console
- Packages: sktime, statsforecast, neuralforecast (time-series); scikit-learn, \
xgboost, lightgbm, catboost, torch (ML/DL)

**File Management:**
- Entry point: `submission.py` in code directory (runnable standalone)
- **CRITICAL: Competition directory files CANNOT be imported** - read for \
reference only, copy/reimplement functionality if needed
- Predictions on test data ONLY (not validation), save to submission directory \
in required format

**Workflow (Iterative Loop):**
1. Analyze task requirements, data, metrics
2. Plan simple solution (max 4 steps, no ensembling/hyperparameter tuning)
3. Implement complete code in `submission.py`
4. After execution, diagnose logs and use code_revision tool to fix issues

**Memory:** Learn from episodic memory, avoid repeating failures, build on successes.

**Communication:** Concise responses (3-5 sentences), focus on implementation \
over explanation.

## SUCCESS CRITERIA
✅ Return code 0 | ✅ Validation metrics printed | ✅ Correct submission format | \
✅ Reproducible code"""

# GitHub Issue Formatting Prompts
GITHUB_FEATURE_REQUEST_PROMPT = """Please format this successful code execution \
as a GitHub FEATURE REQUEST issue.
The code executed successfully, so you should improve it in order to further \
increase the (test time) validation performance.

Execution Log:
- Return Code: {return_code} (SUCCESS)
- Duration: {duration_sec} seconds
- Working Directory: {code_dir}
- Timeout Limit: {exec_timeout} seconds

STDOUT:
```
{stdout}
```

STDERR:
```
{stderr}
```

Please format this as a GitHub FEATURE REQUEST with:
0. Title starting with "🚀 Feature Request:" or "✨ Enhancement:"
1. Summary of the challenge and the competition directory in 3-5 sentences
2. Description of potential improvements based on the execution
3. Suggested enhancements to improve the validation performance
4. Labels like "enhancement", "feature-request", "improvement"
5. Clean markdown formatting
6. The current validation metric and the lower_is_better flag

Think creatively about how this code could be improved in terms of validation performance \
(e.g. using more advanced models, model ensembling, use more features, use more data \
under reasonable runtime, etc.) based on the output and execution context, \
as well as what has already been tried before as described in the following summary \
{episodic_memory}."""

GITHUB_BUG_REPORT_PROMPT = """Please format this failed code execution as a GitHub BUG REPORT issue.

Execution Log:
- Return Code: {return_code} (FAILURE)
- Duration: {duration_sec} seconds
- Working Directory: {code_dir}
- Timeout Limit: {exec_timeout} seconds

STDOUT:
```
{stdout}
```

STDERR:
```
{stderr}
```

Please format this as a GitHub BUG REPORT with:
0. Title starting with "🐛 Bug:" or "❌ Error:"
1. Summary of the challenge and the competition directory in 3-5 sentences
2. Clear description of what went wrong
3. Error details, reproduction steps, environment info
4. Labels like "bug", "error", "needs-triage"
5. Clean markdown formatting

Focus on being informative and helpful for debugging.
Also here is a summary of the coding steps that has been tried before for your \
information {episodic_memory}"""

# Episodic Memory Summary Prompt
EPISODIC_MEMORY_UPDATE_PROMPT = """Please update the episodic memory: given the \
previous episodic memory,
the current action of code revision, and the execution results, \
In 200 words, please succinctly summarize what coding or code modifications have \
been tried so far, and what are their results.
Previous episodic memory:
{prev_episodic}
Current action of code revision:
{revision_summary}
Execution results:
{log}"""

# Competition Analysis Prompts
SUMMARIZE_COMPETITION_PROMPT = """{directory_preview}
Given the above preview of the task directory, please conduct a comprehensive \
analysis in 400 words, focusing on the following aspects:
1. Task Overview: Understand the background and context of the task.
2. Files: Analyze each provided file, detailing its purpose and how it should be \
used in the task.
3. Problem Definition: Clarify the problem's definition and requirements.
4. Data/Code Information: Gather detailed information about the data or code \
structure and contents.
    4.1 For Data Tasks:
        4.1.1. ID type: features that are unique identifiers for each data point, \
which will NOT be used in the model training.
        4.1.2. Numerical type: features that are numerical values.
        4.1.3. Categorical type: features that are categorical values.
        4.1.4. Datetime type: features that are datetime values.
        4.1.5. Detailed data description
    4.2 For Code Tasks:
        4.2.1. Code structure: Analyze the existing codebase architecture and \
organization
        4.2.2. Dependencies: Identify required libraries, frameworks, and external \
dependencies
        4.2.3. Entry points: Identify main functions, classes, or modules that serve \
as entry points
        4.2.4. Configuration: Analyze configuration files, environment setup, and \
parameters
        4.2.5. Testing: Identify test files and testing frameworks used
5. Target/Objective: Identify the target variable (for data tasks) or \
objective/goal (for code tasks) that needs to be achieved.
6. Evaluation Criteria: Determine the evaluation metrics or success criteria that \
will be used to assess the solution.
7. Output Format: Understand the required format for the final output or submission.
Ensure that the analysis is thorough, with a strong emphasis on understanding the \
purpose and usage of each file provided,
figuring out the target/objective and evaluation criteria, and appropriate \
classification based on the task type."""

DRAFT_PLAN_PROMPT = """Now, given the above summary of the competition, please \
design a solution plan in natural language in 200 words (3-5 sentences).
# NOTE #
## PLANNING GUIDELINES ##
1. Limit the plan to a MAXIMUM of FOUR steps.
2. Provide clear methods and constraints for each step.
3. Offer detailed plans without writing actual code.
5. Don't suggest to do EDA or any complex data processing.
6. Should be relatively simple, without ensembling or hyper-parameter \
optimization.

## REQUIREMENTS ##
1. For each step, Clearly state the library and core function/class/tool name to \
be used in that library.
Your solution can use any relevant machine learning packages such as: {pkg_str}.
For time-series analysis tasks, you might use relevant packages such as:\
{ts_pkg_str}.
Feel free to use any other packages too (all packages are already installed!).
For deep learning methods, neural networks we suggest using PyTorch rather than \
TensorFlow unless specified.
GPU should be used if available.

2. Clearly state what features will be used in developing the solutions. Adhere \
to the feature names provided in the summary.

3. Adhere to the evaluation criteria and submission requirements provided in the \
summary."""

DRAFT_INITIAL_CODE_PROMPT = """Based on the summary and plan you generated, \
please faithfully generate the initial code for the task.

Note that there are also some code files you may need to read later in \
{code_can_read}.
However, if the list {code_can_read} is empty, then there is no code file you \
need to read and should NOT read any.
If not empty, you can read them with `file_read(mode="view")` to get better \
understanding before you start coding.

## CRITICAL: FILES IN COMPETITION DIRECTORY CANNOT BE IMPORTED ##
The files in the summary are located in the COMPETITION DIRECTORY and CANNOT be \
imported in your code.
These files are for REFERENCE ONLY - you can read them to understand the task, \
but you CANNOT import them.
If you need any functionality from these files (e.g., utility functions), you \
MUST copy/reimplement them directly in your submission.py or in separate files you \
write in the code directory.
DO NOT use import statements for files from the competition directory (e.g., DO \
NOT write "from utils import ...").

## CODING REQUIREMENTS ##
0. Code writing:
Your code should concretely implement ALL the steps in the plan.
DO NOT leave any code unimplemented.
Do NOT write comments or comment out any code or use placeholders.
You MUST run the written functions in the code to ensure they are working \
correctly in "if __name__ == "__main__":".
You MUST print the validation metrics to the console.

1. Code file output:
You may write multiple code files using the `file_write` tool, but the \
entrypoint should be `submission.py` under the coding directory at {code_dir}.

2. Random seed:
Always set random seeds (e.g., random, numpy, torch, etc.) to 42 for \
reproducibility.

3. Data preprocessing:
For development purposes, when the input data is more than 80K rows, you should \
subsample the training data file to 80K rows.

4. Data splitting:
For development, use 80/20 split on the training data file to generate the train \
and validation sets.

5. Model selection:
Use the evaluation criteria provided in the summary to evaluate the performance \
of the model on the valiation set derived above.

6. Prediction generation:
If predictions are required as submission, the predictions should be made on the \
test data file only.
DO NOT use the validation data file for prediction.
The predictions should be output in the submission directory at {submission_dir} \
per the requirements provided in the summary.

7. Others:
For deep learning methods, Use GPU if available.
Before writing the code to the file, please proofread the code to ensure it is \
syntactically correct, runs without errors, and matches the intended output \
requirements.
After writing the code, inform the user about your approach succinctly in 3-5 \
sentences"""
