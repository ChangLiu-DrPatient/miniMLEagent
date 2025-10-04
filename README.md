# TimeSeriesAgent

A sophisticated multi-agent system for automated time series analysis and machine learning competition solutions. TimeSeriesAgent leverages multiple AI agents working in coordination to analyze competition data, generate solution plans, implement code, and validate results.

## 🚀 Features

- **Multi-Agent Architecture**: Three specialized agents working in coordination:
  - **Context Planning Agent**: Analyzes competition data and generates solution strategies
  - **Coding Agent**: Implements machine learning solutions based on generated plans
  - **Validation Agent**: Evaluates and validates implemented solutions

- **Comprehensive ML Stack**: Built-in support for:
  - Deep learning frameworks (PyTorch, TensorFlow)
  - Time series specific libraries (statsmodels, tslearn, pyts)
  - Gradient boosting (XGBoost, LightGBM, CatBoost)
  - Data science tools (pandas, scikit-learn, numpy)

- **Flexible Model Support**: Compatible with multiple AI providers:
  - OpenAI (GPT models)
  - Anthropic (Claude models)
  - DashScope (Qwen models)

- **Automated Execution**: Manager-controlled execution with timeout handling and result tracking

## 📋 Requirements

- Python >= 3.11
- API keys for your chosen AI providers (OpenAI, Anthropic, or DashScope)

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

# For DashScope models
export DASHSCOPE_API_KEY="your-dashscope-api-key"

# For OpenRouter models
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

## 🎯 Usage

### Basic Usage

```bash
tsagent
```

### Advanced Configuration

```bash
# Configure model parameters
tsagent max_tokens=4096 temperature=0.5

# Specify different models for different agents
tsagent agent.context_planning.model=claude-3-5-sonnet-20241022 agent.coding.model=qwen-turbo-2025-04-28

# Set execution limits
tsagent agent.steps=25 agent.time_limit=1800 exec.timeout=32400

# Enable retrieval for context planning
tsagent agent.context_planning.retrieve=true
```

### Available Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `max_tokens` | Maximum tokens for models (legacy fallback) | 8192 |
| `agent.context_planning.max_tokens` | Max tokens for context planning agent | 8192 |
| `agent.coding.max_tokens` | Max tokens for coding agent | 8192 |
| `agent.validation.max_tokens` | Max tokens for validation agent | 4096 |
| `temperature` | Model temperature | 0.7 |
| `max_plans` | Maximum number of solution plans | 2 |
| `agent.context_planning.model` | Model for context planning | claude-3-5-sonnet-20241022 |
| `agent.coding.model` | Model for coding | qwen-turbo-2025-04-28 |
| `agent.validation.model` | Model for validation | claude-3-5-haiku-20241022 |
| `agent.steps` | Maximum agent steps | 50 |
| `agent.time_limit` | Time limit in seconds | 3600 |
| `exec.timeout` | Execution timeout in seconds | 32400 |
| `copy_data` | Copy data flag | false |
| `agent.cost_limit` | Cost limit for agents | null |
| `agent.remind_resource_limit` | Remind about resource limits | true |

### Help

```bash
tsagent help
```

## 🏗️ Architecture

### Agent Workflow

1. **Context Planning Phase**:
   - Analyzes competition data structure
   - Generates multiple solution strategies
   - Provides data summaries and plan dependencies

2. **Coding Phase**:
   - Implements solution plans as executable code
   - Creates modular, well-structured implementations
   - Handles data preprocessing and model training

3. **Execution Phase**:
   - Manager-controlled execution of generated plans
   - Timeout handling and error management
   - Result capture and logging

4. **Validation Phase**:
   - Analyzes execution results
   - Selects the best performing solution
   - Moves submission files to output directory

### Directory Structure

```
TimeSeriesAgent/
├── tsagent/
│   ├── manager.py          # Main orchestration logic
│   └── team/
│       ├── context_planning_agent.py  # Data analysis and planning
│       ├── coding_agent.py            # Code implementation
│       ├── validation_agent.py        # Solution validation
│       └── utils.py                   # Shared utilities
├── setup.py                # Package configuration
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## 🔧 Environment Variables

The system expects the following directory structure:

- `/home/data` - Competition data directory (input)
- `/home/code` - Generated code directory
- `/home/logs` - Execution logs and results
- `/home/submission` - Final submission files (output)

## 📊 Supported Libraries

### Core Data Science
- **numpy** >= 1.26.2
- **pandas** >= 2.1.4
- **scikit-learn** >= 1.2.2
- **scipy** >= 1.11.4

### Deep Learning
- **torch** >= 2.2.0
- **tensorflow** >= 2.6.0
- **pytorch-lightning** >= 2.4.0
- **transformers** >= 4.44.2

### Time Series
- **statsmodels** >= 0.13.0
- **tslearn** >= 0.5.0
- **pyts** >= 0.12.0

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

## 📝 Output

The system generates:

- **Execution logs** in `/home/logs/`
- **Generated code** in `/home/code/`
- **Final submissions** in `/home/submission/`
- **Structured outputs** (JSON) for analysis and debugging

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built on the [Strands](https://github.com/strands-ai/strands) agent framework
- Integrates with multiple AI providers for flexible model selection
- Designed for time series and machine learning competitions

---

**Note**: This tool is designed for automated machine learning competition solutions. Ensure you have appropriate API keys and sufficient resources for your chosen models.
