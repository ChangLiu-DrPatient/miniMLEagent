import os, logging, asyncio, sys
import subprocess, json, time
from strands.telemetry import StrandsTelemetry
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from importlib.metadata import version
# Bypass tool consent
os.environ["BYPASS_TOOL_CONSENT"] = "true"

# Import Strands modules (service name set dynamically in setup_telemetry)
from .team import *
class CustomStrandsTelemetry(StrandsTelemetry):
    def __init__(
        self,
        service_name: str = "strands-agents",
        tracer_provider: SDKTracerProvider | None = None,
    ) -> None:
        """Initialize with custom service name.
        
        Args:
            service_name: Custom service name for OpenTelemetry
            tracer_provider: Optional pre-configured tracer provider
        """
        # Create custom resource with the service name
        self.resource = Resource.create({
            "service.name": service_name,
            "service.version": version("strands-agents"),
            "telemetry.sdk.name": "opentelemetry",
            "telemetry.sdk.language": "python",
        })
        
        if tracer_provider:
            self.tracer_provider = tracer_provider
        else:
            self._initialize_tracer()
# OpenTelemetry setup
def setup_telemetry():
    """Setup OpenTelemetry tracing based on environment variables"""
    try:
        # Check if telemetry is enabled
        # Environment variables from YAML booleans become strings like "True"/"False"
        enable_telemetry = os.getenv("ENABLE_TELEMETRY", "False").lower() in ("true", "1")
        enable_console_tracing = os.getenv("ENABLE_CONSOLE_TRACING", "False").lower() in ("true", "1")
        
        if not enable_telemetry and not enable_console_tracing:
            return None
            
        print("Setting up OpenTelemetry tracing...")
        
        # Create dynamic service name
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        base_service_name = os.getenv("OTEL_SERVICE_NAME", "tsagent")
        dynamic_service_name = f"{base_service_name}-{timestamp}"
        
        print(f"Service name: {dynamic_service_name}")
        
        # Initialize telemetry and override resource
        strands_telemetry = CustomStrandsTelemetry(service_name=dynamic_service_name)
        
        # Setup OTLP exporter if endpoint is provided
        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if otlp_endpoint and enable_telemetry:
            print(f"Configuring OTLP export to: {otlp_endpoint}")
            strands_telemetry.setup_otlp_exporter()
            # Note: Metrics disabled as Jaeger doesn't support OTLP metrics endpoint
            # strands_telemetry.setup_meter(enable_otlp_exporter=True)
        
        # Setup console exporter for development
        if enable_console_tracing:
            print("Enabling console trace output...")
            strands_telemetry.setup_console_exporter()
            if not otlp_endpoint:
                strands_telemetry.setup_meter(enable_console_exporter=True)
        
        return strands_telemetry
        
    except ImportError:
        print("Warning: OpenTelemetry dependencies not available. Install with: pip install 'strands-agents[otel]'")
        return None
    except Exception as e:
        print(f"Warning: Failed to setup telemetry: {e}")
        return None



# Enables Strands debug log level
DEBUG = False
if DEBUG:
    logging.getLogger("strands").setLevel(logging.DEBUG)
    # Sets the logging format and streams logs to stderr
    logging.basicConfig(
        format="%(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler()]
    )


def get_args_from_kv(args_list):
    """Parse arguments in the format arg1=xxx arg2=xxx"""
    parsed_args = {}
    for arg in args_list:
        if '=' in arg:
            key, value = arg.split('=', 1)
            # Handle null values
            if value.lower() == 'null':
                parsed_args[key] = None
            else:
                # Try to convert to appropriate type
                try:
                    if value.lower() in ['true', 'false']:
                        parsed_args[key] = value.lower() == 'true'
                    elif '.' in value:
                        parsed_args[key] = float(value)
                    else:
                        parsed_args[key] = int(value)
                except ValueError:
                    parsed_args[key] = value
        else:
            # Handle boolean flags without values
            if arg.startswith('--'):
                parsed_args[arg[2:]] = True
            else:
                parsed_args[arg] = True
    return parsed_args


def create_args_object(kv_args):
    """Create an args object from key-value arguments (AIDE-style)"""
    class Args:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)
    
    # Simple defaults - no config loading, everything comes from CLI args like AIDE
    defaults = {
        'max_tokens': 8192,  # Legacy fallback
        'agent.context_planning.max_tokens': 8192,
        'agent.coding.max_tokens': 8192,
        'agent.validation.max_tokens': 4096,
        'temperature': 0.7,
        'max_plans': 2,
        'agent.context_planning.model': 'claude-3-5-sonnet-20241022',
        'agent.coding.model': 'qwen-turbo-2025-04-28',
        'agent.validation.model': 'claude-3-5-haiku-20241022',
        'agent.steps': 50,
        'agent.time_limit': 3600,
        'exec.timeout': 32400,
        'copy_data': False,
        'agent.cost_limit': None,
        'agent.remind_resource_limit': True
    }
    
    # Update with provided arguments (from registry config)
    defaults.update(kv_args)
    
    return Args(**defaults)


def run_plan(plan_name: str, code_dir: str, logs_dir: str, args):
    """Execute {code_dir}/{plan_name}/main.py with cwd, capture logs and meta, return summary."""
    plan_dir = os.path.join(code_dir, plan_name)
    main_path = os.path.join(plan_dir, "main.py")
    plan_log_dir = os.path.join(logs_dir, plan_name)
    os.makedirs(plan_log_dir, exist_ok=True)
    exec_results_path = os.path.join(plan_log_dir, "exec_results.json")

    summary = {"plan": plan_name, "exists": os.path.exists(main_path), "returncode": None, "duration_sec": None, "log": None, "submission_file_paths": []}
    if not os.path.exists(main_path):
        summary["log"] = f"main.py not found at {main_path}\n"
        # persist summary immediately for missing-script case
        with open(exec_results_path, "w") as f:
            json.dump(summary, f)
        return summary

    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, main_path],
            cwd=plan_dir,
            capture_output=True,
            text=True,
            timeout=min(getattr(args, 'exec.timeout', 300), 800),
        )
        duration = time.time() - start
        summary["returncode"] = proc.returncode
        summary["duration_sec"] = round(duration, 3)
        summary["log"] = f"==== STDOUT ====\n{proc.stdout or ''}\n\n==== STDERR ====\n{proc.stderr or ''}\n\n"
    except subprocess.TimeoutExpired as e:
        duration = time.time() - start
        summary["returncode"] = -1
        summary["duration_sec"] = round(duration, 3)
        summary["log"] = (
            f"==== STDOUT ====\n{(e.stdout or '')}\n[manager] Timeout after {duration:.1f}s\n\n"
            f"==== STDERR ====\n{(e.stderr or '')}\n[manager] Execution timed out\n\n"
        )
    except Exception as e:
        duration = time.time() - start
        summary["returncode"] = -2
        summary["duration_sec"] = round(duration, 3)
        summary["log"] = f"==== STDERR ====\n[manager] Error executing plan: {e}\n\n==== STDOUT ====\n"
    
    # Check for submission files and move them to plan_log_dir
    submission_dir = os.getenv("SUBMISSION_DIR", "/home/submission")
    if os.path.exists(submission_dir):
        submission_files = [f for f in os.listdir(submission_dir) if os.path.isfile(os.path.join(submission_dir, f))]
        if submission_files:
            for file_name in submission_files:
                src_path = os.path.join(submission_dir, file_name)
                dst_path = os.path.join(plan_log_dir, f"submission_{file_name}")
                try:
                    import shutil
                    shutil.move(src_path, dst_path)
                    summary["submission_file_paths"].append(dst_path)
                except Exception as e:
                    summary["log"] += f"\n[manager] Failed to move submission file {file_name}: {e}\n"
        else:
            summary["log"] += "\n[manager] No submission files found after execution\n"
    
    # persist summary
    with open(exec_results_path, "w") as f:
        json.dump(summary, f)
    return summary


async def run_workflow(model_dict, prompt_dict, competition_data_source, submission_dir, logs_dir, code_dir, args):
    # #! CONTEXT + PLANNING AGENT
    print("\n---------- Running the combined context+planning agent ----------")
    context_planning_agent = model_dict["context_planning_agent"]
    context_planning_agent_prompt = prompt_dict["context_planning_agent"].format(
        competition_data_source=competition_data_source, 
        logs_dir=logs_dir,
        max_plans=args.max_plans,
        submission_dir=submission_dir
    )
    context_planning_agent_response = ""
    async for event in context_planning_agent.stream_async(
        context_planning_agent_prompt
    ):
        if event.get("data"):
            context_planning_agent_response += event["data"]
    print("\n---------- Combined context+planning agent completed ----------")
    
    # Get structured output from combined agent
    context_planning_output = await context_planning_agent.structured_output_async(
        ContextPlanningOutput,
        "return a structured output with context summary and solution plans that conforms to the ContextPlanningOutput pydantic model."
    )
    with open(f"{logs_dir}/context_planning_output.json", "w") as f:
        json.dump(context_planning_output.dict(), f, indent=2)
    
    # Extract context and plans from combined output
    data_summary = context_planning_output.data_summary
    plans_initial = context_planning_output.solution_plans
    
    # Convert plans to the expected format for compatibility
    plan_names = []
    print('\n')
    for i, plan in enumerate(plans_initial):
        print(f"Plan {i+1}: {plan.plan_name}")
        print(f"  Plan Description: {plan.plan_description}")
        print(f"  Plan Steps: {plan.plan_steps}")
        print(f"  Plan Dependencies: {plan.plan_dependencies}")
        print()
        plan_names.append(plan.plan_name)
    print("\n---------- Context+planning completed ----------")


    #! CODING AGENT
    print("\n---------- Running the coding agent ----------")
    coding_agent = model_dict["coding_agent"]
    coding_agent_prompt = prompt_dict["coding_agent"].format(
        data_summary=data_summary,
        plans=plans_initial, 
        plan_names=plan_names,
        code_dir=code_dir,
        submission_dir=submission_dir
    )
    coding_agent_response = ""
    async for event in coding_agent.stream_async(
        coding_agent_prompt
    ):
        if event.get("data"):
            coding_agent_response += event["data"]
    print("\n---------- Coding agent completed ----------")

    #! EXECUTION (AIDE-style, manager-controlled)
    print("\n---------- Executing plans (manager-controlled) ----------")
    os.makedirs(logs_dir, exist_ok=True)
    exec_results = {}

    for plan_name in plan_names:
        print(f"Executing plan: {plan_name}")
        exec_results[plan_name] = run_plan(plan_name, code_dir, logs_dir, args)

    print("\n---------- Execution completed ----------")

    # Save execution results to logs directory
    exec_results_path = os.path.join(logs_dir, "exec_results.json")
    with open(exec_results_path, "w") as f:
        json.dump(exec_results, f, indent=2)
    print(f"Execution results saved to: {exec_results_path}")

    #! VALIDATION (analysis-only) AGENT
    print("\n---------- Running the validation agent (analysis-only) ----------")
    validation_agent = model_dict["validation_agent"]
    validation_agent_prompt = prompt_dict["validation_agent"].format(
        plan_names=plan_names,
        submission_dir=submission_dir,
        exec_results=json.dumps(exec_results),
    )
    validation_agent_response = ""
    async for event in validation_agent.stream_async(
        validation_agent_prompt
    ):
        if event.get("data"):
            validation_agent_response += event["data"]
    # structured output
    validation_agent_structured_output = await validation_agent.structured_output_async(
        ValidationOutput,
        "return a structured output based on analyzing the provided execution results that conforms to the ValidationOutput pydantic model."
    )
    
    # Move the best plan's submission files back to submission_dir
    best_plan_name = validation_agent_structured_output.best_plan_name
    if best_plan_name and best_plan_name in exec_results:
        best_plan_result = exec_results[best_plan_name]
        if best_plan_result.get("submission_file_paths"):
            print(f"\nMoving submission files from best plan '{best_plan_name}' to submission directory...")
            for file_path in best_plan_result["submission_file_paths"]:
                if os.path.exists(file_path):
                    file_name = os.path.basename(file_path)
                    # Remove "submission_" prefix if it exists
                    if file_name.startswith("submission_"):
                        file_name = file_name[11:]  # Remove "submission_" prefix
                    dst_path = os.path.join(submission_dir, file_name)
                    try:
                        import shutil
                        shutil.move(file_path, dst_path)
                        print(f"  Moved {file_name} to submission directory")
                    except Exception as e:
                        print(f"  Failed to move {file_name}: {e}")
                else:
                    print(f"  Warning: submission file {file_path} not found")
        else:
            print(f"\nBest plan '{best_plan_name}' has no submission files")
    else:
        print(f"\nNo valid best plan found for submission file moving")
    
    print('\n')
    for item in validation_agent_structured_output.validation_output:
        print(item, end="\n\n")
    print("\n---------- Validation agent completed ----------")

    # Save validation output to logs directory
    validation_output_path = os.path.join(logs_dir, "validation_output.json")
    with open(validation_output_path, "w") as f:
        json.dump(validation_agent_structured_output.dict(), f, indent=2)
    print(f"Validation output saved to: {validation_output_path}")


def main():
    """Main function for the tsagent command-line tool (AIDE-style)"""
    # Check for help command
    if len(sys.argv) == 2 and sys.argv[1] in ['help', '--help', '-h']:
        print("Usage: tsagent arg1=value1 arg2=value2 ...")
        print("Available arguments:")
        print("  max_tokens=number                 (default: 8192, legacy fallback)")
        print("  agent.context_planning.max_tokens=number   (default: 8192)")
        print("  agent.coding.max_tokens=number    (default: 8192)")
        print("  agent.validation.max_tokens=number (default: 4096)")
        print("  temperature=float                 (default: 0.7)")
        print("  max_plans=number                  (default: 2)")
        print("  agent.context_planning.model=model_name    (default: claude-3-5-sonnet-20241022)")
        print("  agent.coding.model=model_name     (default: qwen-plus-0806)")
        print("  agent.validation.model=model_name (default: claude-3-5-haiku-20241022)")
        print("  agent.context_planning.retrieve=true/false (default: false)")
        print("  agent.steps=number                (default: 50)")
        print("  agent.time_limit=seconds          (default: 3600)")
        print("  exec.timeout=seconds              (default: 32400)")
        print("  copy_data=true/false              (default: false)")
        print("  agent.cost_limit=amount           (default: null)")
        print("  agent.remind_resource_limit=true/false (default: true)")
        print("\nExamples:")
        print("  tsagent max_tokens=4096 temperature=0.5")
        print("  tsagent agent.context_planning.max_tokens=16384 agent.coding.max_tokens=8192")
        print("  tsagent agent.context_planning.model=gpt-4o-mini agent.coding.model=claude-3-5-sonnet-20241022")
        print("  tsagent agent.context_planning.retrieve=true")
        print("  tsagent agent.steps=25 agent.time_limit=1800")
        print("\nNote: Configuration comes from the registry config.yaml and CLI arguments.")
        print("Use the registry's agent profiles (tsagent, tsagent/dev, etc.) to set defaults.")
        sys.exit(0)
    
    # Parse key-value arguments
    kv_args = get_args_from_kv(sys.argv[1:])
    args = create_args_object(kv_args)
    
    # Setup OpenTelemetry tracing
    telemetry = setup_telemetry()
    
    # Get environment variables for directory structure (AIDE-style)
    instructions_file = os.getenv("INSTRUCTIONS_FILE", "")
    competition_data_dir = "/home/data"  # Fixed like AIDE - competition data always at /home/data
    submission_dir = os.getenv("SUBMISSION_DIR", "/home/submission")  # Output directory
    logs_dir = os.getenv("LOGS_DIR", "/home/logs")
    code_dir = os.getenv("CODE_DIR", "/home/code")
    
    # Competition data directory is available for reference, but coding agent should NOT read these files
    # The plans from the planning agent provide the strategy, summaries provide the data structure
    print(f"Competition data directory: {competition_data_dir}")
    competition_data_source = competition_data_dir

    # Initialize agents using configuration
    agent_dict, prompt_dict = {}, {}
    
    # Get model names from arguments (which include config defaults and CLI overrides)
    context_planning_model = getattr(args, 'agent.context_planning.model')
    coding_model = getattr(args, 'agent.coding.model')
    validation_model = getattr(args, 'agent.validation.model')
    
    # Create agents with configured models
    context_planning_agent = create_context_planning_agent(
        model_name=context_planning_model, 
        max_tokens=getattr(args, 'agent.context_planning.max_tokens', args.max_tokens), 
        temperature=args.temperature,
    )
    context_planning_agent_prompt = get_context_planning_agent_prompt(
        retrieve=getattr(args, 'agent.context_planning.retrieve', False)
    )
    agent_dict["context_planning_agent"] = context_planning_agent
    prompt_dict["context_planning_agent"] = context_planning_agent_prompt

    coding_agent = create_coding_agent(
        model_name=coding_model, 
        max_tokens=getattr(args, 'agent.coding.max_tokens', args.max_tokens), 
        temperature=args.temperature
    )
    coding_agent_prompt = get_coding_agent_prompt()
    agent_dict["coding_agent"] = coding_agent
    prompt_dict["coding_agent"] = coding_agent_prompt

    validation_agent = create_validation_agent(
        model_name=validation_model, 
        max_tokens=getattr(args, 'agent.validation.max_tokens', args.max_tokens), 
        temperature=args.temperature
    )
    validation_agent_prompt = get_validation_agent_prompt()
    agent_dict["validation_agent"] = validation_agent
    prompt_dict["validation_agent"] = validation_agent_prompt

    # Run workflow
    asyncio.run(run_workflow(agent_dict, prompt_dict, competition_data_source, submission_dir, logs_dir, code_dir, args))


if __name__ == "__main__":
    main()
