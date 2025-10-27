# miniMLEAgent

A lightweight, agentic system for automated machine learning engineering on time series competitions. miniMLEAgent uses AI-powered agents to analyze competition data, generate solution code, execute it, and iteratively refine based on feedback.

## 🚀 Features

- **Single-Agent Architecture with Iterative Refinement**: Main agent drafts solutions and coordinates with a refiner agent for bug fixes and improvements
- **Automated ML Pipeline**:
  - Competition data analysis and summarization
  - Solution planning with dependency tracking
  - Code generation with production-quality standards
  - Automated execution with timeout handling
  - Iterative refinement based on execution logs
- **Comprehensive Time Series Support**: Built-in integration with sktime, statsforecast, neuralforecast, and classical ML libraries
- **Multi-Model Provider Support**: Compatible with OpenAI, Anthropic, DashScope, OpenRouter, and Google Gemini models
- **Agentic Tools**: File I/O, code editing, and automated code revision via mini-SWE-agent integration
- **Telemetry & Observability**: OpenTelemetry integration with Langfuse support for agent tracing

## 📋 Requirements

- Python >= 3.11
- API keys for your chosen AI providers (at least one of: OpenAI, Anthropic, DashScope, OpenRouter)

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd TimeSeriesAgent
```

2. Install the package:
```bash
pip install -e .
```

3. Set up your environment variables:
```bash
# For OpenAI models
export OPENAI_API_KEY="your-openai-api-key"

# For Anthropic models
export ANTHROPIC_API_KEY="your-anthropic-api-key"

# For DashScope models (Qwen)
export DASHSCOPE_API_KEY="your-dashscope-api-key"

# For OpenRouter models
export OPENROUTER_API_KEY="your-openrouter-api-key"

# Optional: Enable telemetry (Langfuse)
export ENABLE_TELEMETRY="true"
export OTEL_EXPORTER_OTLP_ENDPOINT="your-otlp-endpoint"
export LANGFUSE_PUBLIC_KEY="your-public-key"
export LANGFUSE_SECRET_KEY="your-secret-key"
```

## 🎯 Usage

### Basic Usage

```bash
tsagent
```

### Advanced Configuration

```bash
# Configure main agent model and parameters
tsagent agent.model=claude-3-5-sonnet-20241022 agent.temperature=0.5

# Configure refiner agent model
tsagent agent.refiner.model=gpt-4o-mini

# Set execution and workflow parameters
tsagent exec.timeout=7200 revision_max_steps=3 agent.time_limit=1800

# Combine multiple options
tsagent agent.model=qwen-turbo-2025-04-28 agent.max_tokens=16384 revision_max_steps=5
```

### Available Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `agent.model` | Model for main agent | gpt-5-nano |
| `agent.max_tokens` | Max tokens for main agent | 8192 |
| `agent.temperature` | Model temperature | 0.7 |
| `agent.refiner.model` | Model for refiner agent (code revision) | gemini/gemini-2.5-flash |
| `exec.timeout` | Code execution timeout (seconds) | 3600 |
| `revision_max_steps` | Maximum revision iterations | 2 |
| `agent.time_limit` | Overall time limit (seconds) | 3600 |
| `copy_data` | Copy data flag | false |
| `agent.cost_limit` | Cost limit for agents | null |
| `agent.remind_resource_limit` | Remind about resource limits | true |

### Help

```bash
tsagent help
```

## 🏗️ Architecture

### Agent Workflow

miniMLEAgent follows an iterative workflow with two phases:

#### 1. **Drafting Phase** (Initial Solution)

1. **Competition Analysis**:
   - Generates detailed preview of competition data directory
   - Identifies file types, data schemas, and key statistics
   - Creates readable summaries for CSV, JSON, and code files

2. **Solution Planning**:
   - Analyzes competition requirements and metrics
   - Drafts a 4-step solution plan focusing on simplicity
   - Leverages time-series specific libraries when appropriate

3. **Code Implementation**:
   - Generates complete, executable `submission.py`
   - Follows production-quality standards (no TODOs, complete implementations)
   - Implements proper train/validation splits with reproducible seeds

4. **Execution & Logging**:
   - Executes code with timeout protection
   - Captures stdout, stderr, return codes, and execution time
   - Saves execution history and code snapshots

#### 2. **Revision Phase** (Iterative Refinement)

1. **Issue Formatting**:
   - Formats execution logs as GitHub-style issues (bug reports or feature requests)
   - Provides context from episodic memory

2. **Code Revision**:
   - Invokes refiner agent (mini-SWE-agent) with the GitHub issue
   - Refiner agent analyzes code and makes targeted fixes
   - Produces summary of changes made

3. **Re-execution & Memory Update**:
   - Executes revised code
   - Updates episodic memory with lessons learned
   - Repeats revision loop until max iterations or success

### Agent Tools

- **file_read**: Read competition files and existing code
- **file_write**: Write new code files
- **editor**: Make precise edits to existing code
- **code_revision**: Invoke refiner agent with GitHub-style issues (uses mini-SWE-agent internally)

### Directory Structure

```
TimeSeriesAgent/
├── mini_mle_agent/
│   ├── manager.py                  # CLI entry point and workflow orchestration
│   ├── team/
│   │   ├── mini_mle_agent.py      # Main agent implementation
│   │   ├── execution_prompts.py   # Task-specific prompts
│   │   └── refiner.yaml           # Refiner agent configuration
│   └── utils/
│       ├── code_revision.py       # Code revision tool (mini-SWE-agent wrapper)
│       ├── data_preview.py        # Data analysis and preview generation
│       └── model_factory.py       # Model provider factory
├── mini_swe_agent/                # Mini-SWE-agent for code revision
├── setup.py                       # Package configuration
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## 🔧 Environment & Directory Structure

The system expects the following directory structure:

- `/home/data` - Competition data directory (input) - **Required**
- `/home/code` - Generated code directory (default: `/home/code`)
- `/home/logs` - Execution logs and results (default: `/home/logs`)
  - `exec_results/` - JSON logs of each execution iteration
  - `refinement_logs/` - Refiner agent execution traces
  - `code_history/` - Snapshots of code at each iteration
- `/home/submission` - Final submission files (output, default: `/home/submission`)

These directories can be customized via environment variables:
```bash
export CODE_DIR="/custom/code"
export LOGS_DIR="/custom/logs"
export SUBMISSION_DIR="/custom/submission"
```

## 📊 Supported Libraries

### Core Data Science
- **numpy** >= 1.26.2
- **pandas** >= 2.1.4
- **scikit-learn** >= 1.2.2
- **scipy** >= 1.11.4

### Deep Learning
- **torch** >= 2.2.0
- **torchvision** >= 0.17.0
- **tensorflow** >= 2.6.0
- **transformers** >= 4.44.2
- **pytorch-lightning** >= 2.4.0
- **torchmetrics** >= 1.3.1

### Time Series Specialized
- **sktime** >= 0.21.0
- **statsforecast** >= 1.7.0
- **neuralforecast** >= 3.0.0

### Gradient Boosting
- **xgboost** >= 1.5.0
- **lightgbm** >= 4.5.0
- **catboost** >= 1.0.0

### Visualization
- **matplotlib** >= 3.9.2
- **seaborn** >= 0.13.2
- **plotly** >= 5.24.0

### Additional Tools
- **optuna** >= 4.0.0 (hyperparameter optimization)
- **shap** >= 0.40.0 (model interpretation)
- **joblib** >= 1.1.0 (model persistence)
- **h5py** >= 3.11.0 (HDF5 data format)
- **pyarrow** >= 17.0.0 (Parquet support)
- **fastparquet** >= 0.8.0 (Parquet I/O)

## 📝 Output & Logging

The system generates comprehensive outputs:

- **Execution Logs** (`/home/logs/exec_results/`): JSON files with return codes, stdout/stderr, and timing
- **Code History** (`/home/logs/code_history/`): Snapshots of code at each iteration
- **Refinement Logs** (`/home/logs/refinement_logs/`): Detailed traces of refiner agent executions
- **Generated Code** (`/home/code/submission.py`): Main executable submission file
- **Final Submissions** (`/home/submission/`): Competition submission files in required format

## 🔍 Key Design Principles

1. **Simplicity First**: Agents focus on simple, working solutions before optimization
2. **Reproducibility**: All random seeds set to 42, deterministic train/val splits
3. **Production Quality**: No TODOs, placeholders, or incomplete code
4. **Iterative Learning**: Episodic memory tracks what worked and failed
5. **Efficient Data Handling**: Auto-subsampling for large datasets (>80K rows → 80K)
6. **GPU Awareness**: PyTorch with CUDA support when available

## 🤖 Supported AI Models

The system uses LiteLLM for unified model access:

### OpenAI
- `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `o1-mini`, `o1-preview`

### Anthropic
- `claude-3-5-sonnet-20241022`, `claude-3-5-haiku-20241022`, `claude-3-opus-20240229`

### Google
- `gemini/gemini-2.5-flash`, `gemini/gemini-1.5-pro`, `gemini/gemini-1.5-flash`

### Alibaba DashScope
- `qwen-turbo-2025-04-28`, `qwen-plus`, `qwen-max`

### OpenRouter
- Various models via OpenRouter API

## 🧪 Example Workflow

```bash
# 1. Prepare competition data in /home/data
ls /home/data
# train.csv  test.csv  sample_submission.csv

# 2. Run miniMLEAgent with custom settings
tsagent agent.model=claude-3-5-sonnet-20241022 \
        agent.refiner.model=gpt-4o-mini \
        revision_max_steps=3 \
        exec.timeout=1800

# 3. Monitor progress in logs
tail -f /home/logs/exec_results/iter_0.json

# 4. Collect submission file
ls /home/submission
# submission.csv
```

## 🛠️ Development

### Running Tests

```bash
python test_model_factory_and_agent.py
```

### Code Quality

The project uses Ruff for linting and formatting:
```bash
ruff check .
ruff format .
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes following the existing code style
4. Add tests if applicable
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2025 Chang Liu

## 🙏 Acknowledgments

- Built on the [Strands](https://github.com/strands-agents/sdk-python) agentic framework
- Uses [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) for code revision
- Designed for automated ML engineering on time series competitions

## 📚 Citation

If you use miniMLEAgent in your research or projects, please cite:

```bibtex
@software{minimleagent2025,
  title = {miniMLEAgent: Automated Machine Learning Engineering for Time Series},
  author = {Auton Lab},
  year = {2025},
  url = {https://github.com/moment-timeseries-foundation-model/TimeSeriesAgent/tree/main}
}
```

---

**Note**: This tool is designed for automated machine learning competition solutions. Ensure you have appropriate API keys, sufficient computational resources, and proper competition data setup before running.

For issues, questions, or contributions, please visit the [GitHub repository](https://github.com/moment-timeseries-foundation-model/TimeSeriesAgent/tree/main) or open an issue.
