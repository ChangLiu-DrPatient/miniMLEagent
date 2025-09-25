import os, logging, asyncio, sys, shutil, subprocess, json, time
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
        'agent.remind_resource_limit': True,
        'revision_max_steps': 2
    }
    
    # Update with provided arguments (from registry config)
    defaults.update(kv_args)
    
    return Args(**defaults)


# custom helper functions
def run_plan(plan_name: str, code_dir: str, logs_dir: str, timeout: int):
    """Execute {code_dir}/{plan_name}/submission.py with cwd, capture logs and meta, return summary."""
    plan_dir = os.path.join(code_dir, plan_name)
    main_path = os.path.join(plan_dir, "submission.py")
    plan_log_dir = os.path.join(logs_dir, plan_name)
    os.makedirs(plan_log_dir, exist_ok=True)
    exec_results_path = os.path.join(plan_log_dir, "exec_results.json")

    summary = {"plan": plan_name, "exists": os.path.exists(main_path), "returncode": None, "duration_sec": None, "log": None, "submission_file_paths": []}
    if not os.path.exists(main_path):
        summary["log"] = f"submission.py not found at {main_path}\n"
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
            timeout=timeout,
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
                dst_path = os.path.join(plan_log_dir, file_name)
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


def move_best_plan_submission_files(best_plan_name, exec_results, submission_dir, code_dir):
    if best_plan_name and best_plan_name in exec_results:
        best_plan_result = exec_results[best_plan_name]
        
        # Move submission files if they exist
        if best_plan_result.get("submission_file_paths"):
            print(f"Moving submission files from best plan '{best_plan_name}' to submission directory...")
            for file_path in best_plan_result["submission_file_paths"]:
                if os.path.exists(file_path):
                    file_name = os.path.basename(file_path)
                    dst_path = os.path.join(submission_dir, file_name)
                    try:
                        shutil.move(file_path, dst_path)
                        print(f"  Moved {file_name} to submission directory")
                    except Exception as e:
                        print(f"  Failed to move {file_name}: {e}")
                else:
                    print(f"  Warning: submission file {file_path} not found")
        else:
            print(f"\nBest plan '{best_plan_name}' has no submission files")
        
        # Copy generated code contents from code_dir to submission_dir
        best_plan_code_dir = os.path.join(code_dir, best_plan_name)
        if os.path.exists(best_plan_code_dir):
            print(f"Copying generated code contents from '{best_plan_code_dir}' to submission directory...")
            try:
                # Copy all files from the plan directory to submission_dir (not the directory itself)
                for item in os.listdir(best_plan_code_dir):
                    src_path = os.path.join(best_plan_code_dir, item)
                    dst_path = os.path.join(submission_dir, item)
                    if os.path.isfile(src_path):
                        shutil.copy2(src_path, dst_path)
                        print(f"  Copied {item} to submission directory")
                    elif os.path.isdir(src_path):
                        if os.path.exists(dst_path):
                            shutil.rmtree(dst_path)
                        shutil.copytree(src_path, dst_path)
                        print(f"  Copied directory {item} to submission directory")
            except Exception as e:
                print(f"  Failed to copy code contents: {e}")
        else:
            print(f"  Warning: code directory {best_plan_code_dir} not found")
    else:
        print(f"\nNo valid best plan found for submission file moving")


# workflow steps
async def generate_intial_plans(context_planning_agent, retrieve, competition_data_source, logs_dir, max_plans, submission_dir):
    """
    Generate initial plans for the context planning agent and and structured output
    """

    initial_planning_prompt = get_context_planning_agent_prompt(retrieve=retrieve, revise=False).format(
        competition_data_source=competition_data_source,
        logs_dir=logs_dir,
        max_plans=max_plans,
        submission_dir=submission_dir
    )
    initial_planning_response = ""
    async for event in context_planning_agent.stream_async(
        initial_planning_prompt
    ):
        if event.get("data"):
            initial_planning_response += event["data"]
    
    context_planning_output = await context_planning_agent.structured_output_async(
        ContextPlanningOutput,
        "return a structured output with context summary and solution plans that conforms to the ContextPlanningOutput pydantic model."
    )
    with open(f"{logs_dir}/initial_plans.json", "w") as f:
        json.dump(context_planning_output.dict(), f, indent=2)

    print("\n---------- Initial planning completed ----------")

    return context_planning_output
    

async def generate_initial_code_and_execute(coding_agent, data_summary, reference_code, plans, plan_names, code_dir, submission_dir, logs_dir, timeout):
    """
    Generate initial code for the coding agent and return the structured output
    """
    initial_code_prompt = get_coding_agent_prompt(revise=False).format(
        data_summary=data_summary,
        plans=plans,
        plan_names=plan_names,
        reference_code=reference_code,
        code_dir=code_dir,
        submission_dir=submission_dir
    )
    initial_code_response = ""
    async for event in coding_agent.stream_async(
        initial_code_prompt
    ):
        if event.get("data"):
            initial_code_response += event["data"]
    print("\n---------- Iter 0: Code generated ----------")

    print("\n---------- Iter 0: Executing plans ----------")
    exec_results = {}
    for plan_name in plan_names:
        print(f"Executing plan: {plan_name}")
        exec_results[plan_name] = run_plan(plan_name, code_dir, logs_dir, timeout)

    print("\n---------- Iter 0: Execution completed ----------")
    # Save execution results to logs directory
    exec_results_path = os.path.join(logs_dir, "exec_results", "iter_0.json")
    with open(exec_results_path, "w") as f:
        json.dump(exec_results, f, indent=2)

    return exec_results


async def generate_validation_report(coding_agent, plan_names, exec_results):
    """
    Generate a validation report for the coding agent
    """
    validation_prompt = get_coding_agent_validation_prompt().format(
        plan_names=plan_names,
        exec_results=json.dumps(exec_results),
    )
    validation_agent_response = ""
    async for event in coding_agent.stream_async(
        validation_prompt
    ):
        if event.get("data"):
            validation_agent_response += event["data"]
    validation_agent_structured_output = await coding_agent.structured_output_async(
        ValidationOutput,
        f"return a structured output based on analyzing the provided execution results that conforms to the ValidationOutput pydantic model. Include validation results ONLY for the plans in {plan_names}."
    )
    return validation_agent_structured_output


async def revise_plan(context_planning_agent, plan_name, error_message, revision_suggestion):
    """
    Revise the plan for the context planning agent
    """
    context_planning_agent_revision_prompt = get_context_planning_agent_prompt(revise=True).format(error_message=error_message, 
                                                                                         revision_suggestion=revision_suggestion,
                                                                                        plan_name=plan_name)
    context_planning_agent_revision_response = ""
    async for event in context_planning_agent.stream_async(
        context_planning_agent_revision_prompt
    ):
        if event.get("data"):
            context_planning_agent_revision_response += event["data"]
    
    new_solution_plan = await context_planning_agent.structured_output_async(
        SolutionPlan,
        "return a structured output with context summary and updated solution plan that conforms to the SolutionPlan pydantic model."
    )
    return new_solution_plan


async def revise_code_and_execute(coding_agent, plan_name, solution_plan, error_message, revision_suggestion, code_dir, logs_dir, submission_dir, timeout):
    """
    Revise the code for the coding agent
    """
    coding_agent_revision_prompt = get_coding_agent_prompt(revise=True).format(error_message=error_message, 
                                                                                revision_suggestion=revision_suggestion,
                                                                                plan_name=plan_name,
                                                                                plan=solution_plan,
                                                                                code_dir=code_dir,
                                                                                submission_dir=submission_dir)
    coding_agent_revision_response = ""
    async for event in coding_agent.stream_async(
        coding_agent_revision_prompt
    ):
        if event.get("data"):
            coding_agent_revision_response += event["data"]
    
    exec_results_plan = run_plan(plan_name, code_dir, logs_dir, timeout)
    return exec_results_plan


async def revision(context_planning_agent, coding_agent, num_iters, plans, plan_names, validation_output_dict, exec_results, code_dir, logs_dir, submission_dir, timeout):
    for i in range(num_iters):
        # break if all plans do not need revision
        if all(not validation_output_dict["validation_output"][j]["modify_plan"] and not validation_output_dict["validation_output"][j]["modify_code"] for j in range(len(plan_names))):
            print(f"No revision needed")
            break
        print(f"Revision {i+1} of {num_iters}")
        for j, plan_name in enumerate(plan_names):
            validation_plan_output = validation_output_dict["validation_output"][j]
            if not validation_plan_output["modify_plan"] and not validation_plan_output["modify_code"]:
                continue

            new_solution_plan = None
            if validation_plan_output["modify_plan"]:
                new_solution_plan = await revise_plan(context_planning_agent=context_planning_agent, 
                                                     plan_name=plan_name, 
                                                     error_message=exec_results[plan_name]["log"], 
                                                     revision_suggestion=validation_plan_output["validation_summary"])
                print(f"Revised plan for {new_solution_plan.plan_name}")
                plans[j] = new_solution_plan
                exec_results_plan = await revise_code_and_execute(coding_agent=coding_agent, 
                                                                  plan_name=plan_name, 
                                                                  solution_plan=new_solution_plan, 
                                                                  error_message=exec_results[plan_name]["log"], 
                                                                  revision_suggestion=validation_plan_output["validation_summary"], 
                                                                  code_dir=code_dir, 
                                                                  logs_dir=logs_dir, 
                                                                  submission_dir=submission_dir,
                                                                  timeout=timeout)
                
            elif validation_plan_output["modify_code"]:
                # Use existing plan if no new plan was created
                solution_plan = new_solution_plan if new_solution_plan else plans[j]
                exec_results_plan = await revise_code_and_execute(coding_agent=coding_agent, 
                                                                  plan_name=plan_name, 
                                                                  solution_plan=solution_plan, 
                                                                  error_message=exec_results[plan_name]["log"], 
                                                                  revision_suggestion=validation_plan_output["validation_summary"], 
                                                                  code_dir=code_dir, 
                                                                  logs_dir=logs_dir, 
                                                                  submission_dir=submission_dir,
                                                                  timeout=timeout)
            revised_validation_plan_output = await generate_validation_report(coding_agent=coding_agent, 
                                                                              plan_names=[plan_name], 
                                                                              exec_results=exec_results_plan)
            
            # Update the specific plan in the validation output
            # Find the correct validation result by matching plan_name
            validation_results = revised_validation_plan_output.dict()["validation_output"]
            matching_result = None
            for result in validation_results:
                if result["plan_name"] == plan_name:
                    matching_result = result
                    break
            
            if matching_result is None:
                # Fallback to first result if no match found
                matching_result = validation_results[0]
                matching_result["plan_name"] = plan_name  # Ensure correct plan name
            
            validation_output_dict["validation_output"][j] = matching_result
            exec_results[plan_name] = exec_results_plan
        # save exec_results to logs directory
        
        exec_results_path = os.path.join(logs_dir, "exec_results", f"iter_{i+1}.json")
        with open(exec_results_path, "w") as f:
            json.dump(exec_results, f, indent=2)
        validation_output_path = os.path.join(logs_dir, "validation_output", f"iter_{i+1}.json")
        with open(validation_output_path, "w") as f:
            json.dump(validation_output_dict, f, indent=2)

    return validation_output_dict, exec_results


async def run_workflow(model_dict, competition_data_source, submission_dir, logs_dir, code_dir, args):
    #! CONTEXT + PLANNING AGENT
    print("\n---------- Generating intial context summary and plans ----------")
    context_planning_agent = model_dict["context_planning_agent"]
    context_planning_output = await generate_intial_plans(context_planning_agent=context_planning_agent, 
                                                          retrieve=getattr(args, 'agent.context_planning.retrieve', False), 
                                                          competition_data_source=competition_data_source, 
                                                          logs_dir=logs_dir, 
                                                          max_plans=args.max_plans, 
                                                          submission_dir=submission_dir)

    # Extract context and plans from combined output
    data_summary = context_planning_output.data_summary
    plans_initial = context_planning_output.solution_plans
    reference_code = context_planning_output.reference_code
    reference_code_paths = [x.path for x in reference_code]
    # move the reference code to the code directory
    plan_names = []
    for i, plan in enumerate(plans_initial):
        plan_names.append(plan.plan_name)
        os.makedirs(os.path.join(code_dir, plan.plan_name), exist_ok=True)

    for path in reference_code_paths:
        for plan_name in plan_names:
            shutil.copy(path, os.path.join(code_dir, plan_name, os.path.basename(path)))
    # Convert plans to the expected format for compatibility
    print("\n---------- Initial context summary and planning completed ----------")


    #! CODING AGENT (future: parallel implementation of plans)
    print("\n---------- Generate and execute initial code ----------")
    coding_agent = model_dict["coding_agent"]
    timeout = min(getattr(args, 'exec.timeout', 300), 800)
    exec_results = await generate_initial_code_and_execute(coding_agent=coding_agent, 
                                                        data_summary=data_summary, 
                                                        reference_code=reference_code,
                                                        plans=plans_initial, 
                                                        plan_names=plan_names, 
                                                        code_dir=code_dir, 
                                                        submission_dir=submission_dir,
                                                        logs_dir=logs_dir,
                                                        timeout=timeout)
    print("\n---------- Initial code and execution completed ----------")

    #! VALIDATION (using coding agent)
    print("\n---------- Generate initial validation report ----------")
    validation_agent_structured_output = await generate_validation_report(coding_agent=coding_agent, 
                                                                          plan_names=plan_names, 
                                                                          exec_results=exec_results)
    # Save validation output to logs directory
    validation_output_path = os.path.join(logs_dir, "validation_output_initial.json")
    validation_output_dict = validation_agent_structured_output.dict()
    with open(validation_output_path, "w") as f:
        json.dump(validation_output_dict, f, indent=2)
    print("\n---------- Initial validation report completed ----------")


    #! REVISION
    print("\n---------- Revising ----------")
    validation_output_dict, exec_results = await revision(context_planning_agent=context_planning_agent, 
                                                          coding_agent=coding_agent, 
                                                          num_iters=args.revision_max_steps, 
                                                          plans=plans_initial, 
                                                          plan_names=plan_names, 
                                                          validation_output_dict=validation_output_dict, 
                                                          exec_results=exec_results, 
                                                          code_dir=code_dir, 
                                                          logs_dir=logs_dir, 
                                                          submission_dir=submission_dir,
                                                          timeout=timeout)
    print("\n---------- Revising completed ----------")

    #! BEST PLAN IDENTIFICATION and SUBMISSION
    print("\n---------- Identifying best plan and moving submission files ----------")
    metric_lower_is_better = validation_output_dict["validation_output"][0]["lower_is_better"]
    # Build helper maps (assume metrics are floats)
    plan_name_to_metric = {}
    plan_name_to_success = {}
    for plan_output in validation_output_dict["validation_output"]:
        plan_name = plan_output["plan_name"]
        metric_value = plan_output.get("metric")
        is_bug = str(plan_output.get("is_bug")).lower() == "true"
        if isinstance(metric_value, (int, float)):
            plan_name_to_metric[plan_name] = float(metric_value)
            plan_name_to_success[plan_name] = not is_bug
        else:
            plan_name_to_success[plan_name] = False

    # Prefer successful plans with numeric metrics
    candidate_metrics = {n: m for n, m in plan_name_to_metric.items() if plan_name_to_success.get(n)}

    best_plan_name = None
    if candidate_metrics:
        if str(metric_lower_is_better).lower() == "true":
            best_plan_name = min(candidate_metrics, key=candidate_metrics.get)
        else:
            best_plan_name = max(candidate_metrics, key=candidate_metrics.get)
    else:
        # Fallback: any plan that produced a submission file
        for n, res in exec_results.items():
            if res.get("submission_file_paths"):
                best_plan_name = n
                break
        # Final fallback: first plan name
        if not best_plan_name and validation_output_dict.get("validation_output"):
            best_plan_name = validation_output_dict["validation_output"][0]["plan_name"]
    print(f"Best plan name: {best_plan_name}")
    move_best_plan_submission_files(best_plan_name, exec_results, submission_dir, code_dir)
    print("\n---------- Pipeline completed ----------")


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
        print("  revision_max_steps=number         (default: 2)")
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

    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(os.path.join(logs_dir, "exec_results"), exist_ok=True)
    os.makedirs(os.path.join(logs_dir, "validation_output"), exist_ok=True)
    os.makedirs(code_dir, exist_ok=True)
    os.makedirs(submission_dir, exist_ok=True)
    
    # Competition data directory is available for reference, but coding agent should NOT read these files
    # The plans from the planning agent provide the strategy, summaries provide the data structure
    print(f"Competition data directory: {competition_data_dir}")
    competition_data_source = competition_data_dir

    # Initialize agents using configuration
    agent_dict = {}
    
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
    agent_dict["context_planning_agent"] = context_planning_agent
    # Note: Context+planning agent prompt called directly in workflow

    coding_agent = create_coding_agent(
        model_name=coding_model, 
        max_tokens=getattr(args, 'agent.coding.max_tokens', args.max_tokens), 
        temperature=args.temperature
    )
    agent_dict["coding_agent"] = coding_agent
    # Note: Coding agent now has multiple prompt templates, so we call them directly in the workflow

    # validation_agent = create_validation_agent(
    #     model_name=validation_model, 
    #     max_tokens=getattr(args, 'agent.validation.max_tokens', args.max_tokens), 
    #     temperature=args.temperature
    # )
    # # validation_agent_prompt = get_validation_agent_prompt()
    # agent_dict["validation_agent"] = validation_agent
    # # prompt_dict["validation_agent"] = validation_agent_prompt

    # Run workflow
    asyncio.run(run_workflow(agent_dict, competition_data_source, submission_dir, logs_dir, code_dir, args))


if __name__ == "__main__":
    main()
