import asyncio
import logging
import os
import sys
from importlib.metadata import version

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from strands.telemetry import StrandsTelemetry

# Import Strands modules (service name set dynamically in setup_telemetry)
from .team import miniMLEAgent

# Bypass tool consent
os.environ["BYPASS_TOOL_CONSENT"] = "true"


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
        self.resource = Resource.create(
            {
                "service.name": service_name,
                "service.version": version("strands-agents"),
                "telemetry.sdk.name": "opentelemetry",
                "telemetry.sdk.language": "python",
            }
        )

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
        enable_console_tracing = os.getenv("ENABLE_CONSOLE_TRACING", "False").lower() in (
            "true",
            "1",
        )

        if not enable_telemetry and not enable_console_tracing:
            return None

        print("Setting up OpenTelemetry tracing...")

        # Create dynamic service name
        import datetime

        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        base_service_name = os.getenv("OTEL_SERVICE_NAME", "miniMLEAgent")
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
        print(
            "Warning: OpenTelemetry dependencies not available. "
            "Install with: pip install 'strands-agents[otel]'"
        )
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
        format="%(levelname)s | %(name)s | %(message)s", handlers=[logging.StreamHandler()]
    )


def get_args_from_kv(args_list):
    """Parse arguments in the format arg1=xxx arg2=xxx"""
    parsed_args = {}
    for arg in args_list:
        if "=" in arg:
            key, value = arg.split("=", 1)
            # Handle null values
            if value.lower() == "null":
                parsed_args[key] = None
            else:
                # Try to convert to appropriate type
                try:
                    if value.lower() in ["true", "false"]:
                        parsed_args[key] = value.lower() == "true"
                    elif "." in value:
                        parsed_args[key] = float(value)
                    else:
                        parsed_args[key] = int(value)
                except ValueError:
                    parsed_args[key] = value
        else:
            # Handle boolean flags without values
            if arg.startswith("--"):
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
        # Main agent configuration
        "agent.model": "gpt-5-nano",
        "agent.max_tokens": 8192,
        "agent.temperature": 0.7,
        # Refiner agent configuration
        "agent.refiner.model": "gemini/gemini-2.5-flash",
        # Execution and workflow
        "exec.timeout": 3600,
        "revision_max_steps": 2,
        "agent.time_limit": 3600,
        # Other settings
        "copy_data": False,
        "agent.cost_limit": None,
        "agent.remind_resource_limit": True,
    }

    # Update with provided arguments (from registry config)
    defaults.update(kv_args)

    return Args(**defaults)


async def run_workflow(agent: miniMLEAgent, max_iters: int):
    # Drafting Stage
    _summary = await agent.summarize_competition_directory()
    _plan = await agent.draft_plan()
    _initial_code = await agent.draft_initial_code()
    exec_results = await agent.execute_code_and_capture_log()

    agent.iter_id += 1
    # Revision Stage
    while agent.iter_id <= max_iters:
        github_issue = await agent.format_log_as_github_issue(exec_results)
        revision_summary = await agent.refine_code(github_issue)
        exec_results = await agent.execute_code_and_capture_log()
        _new_episodic_memory = await agent.update_episodic_memory(revision_summary, exec_results)
        agent.iter_id += 1


def main():
    """Main function for the tsagent command-line tool (AIDE-style)"""
    # Check for help command
    if len(sys.argv) == 2 and sys.argv[1] in ["help", "--help", "-h"]:
        print("Usage: tsagent arg1=value1 arg2=value2 ...")
        print("Available arguments:")
        print("\n  Main Agent:")
        print("  agent.model=model_name            (default: gpt-5-nano)")
        print("  agent.max_tokens=number           (default: 8192)")
        print("  agent.temperature=float           (default: 0.7)")
        print("\n  Refiner Agent (code_revision tool):")
        print("  agent.refiner.model=model_name    (default: gemini/gemini-2.5-flash)")
        print("\n  Execution & Workflow:")
        print("  exec.timeout=seconds              (default: 3600)")
        print("  revision_max_steps=number         (default: 2)")
        print("  agent.time_limit=seconds          (default: 3600)")
        print("\n  Other:")
        print("  copy_data=true/false              (default: false)")
        print("  agent.cost_limit=amount           (default: null)")
        print("  agent.remind_resource_limit=true/false (default: true)")
        print("\nExamples:")
        print("  tsagent agent.model=claude-3-5-sonnet-20241022 agent.temperature=0.5")
        print("  tsagent agent.model=qwen-turbo-2025-04-28 agent.max_tokens=16384")
        print("  tsagent agent.refiner.model=gpt-4o-mini revision_max_steps=3")
        print("  tsagent exec.timeout=7200 agent.time_limit=1800")
        print("\nNote: Configuration comes from the registry config.yaml and CLI arguments.")
        print("Use the registry's agent profiles (minimle_agent, etc.) to set defaults.")
        sys.exit(0)

    # Parse key-value arguments
    kv_args = get_args_from_kv(sys.argv[1:])
    args = create_args_object(kv_args)

    # Setup OpenTelemetry tracing
    _telemetry = setup_telemetry()

    # Get environment variables for directory structure (AIDE-style)
    competition_data_dir = "/home/data"  # Fixed like AIDE - competition data always at /home/data
    submission_dir = os.getenv("SUBMISSION_DIR", "/home/submission")  # Output directory
    logs_dir = os.getenv("LOGS_DIR", "/home/logs")
    code_dir = os.getenv("CODE_DIR", "/home/code")

    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(os.path.join(logs_dir, "exec_results"), exist_ok=True)
    os.makedirs(os.path.join(logs_dir, "refinement_logs"), exist_ok=True)
    os.makedirs(os.path.join(logs_dir, "code_history"), exist_ok=True)
    os.makedirs(code_dir, exist_ok=True)
    os.makedirs(submission_dir, exist_ok=True)

    # Initialize agent using configuration
    agent = miniMLEAgent(
        model_name=getattr(args, "agent.model", "gpt-5-nano"),
        max_tokens=getattr(args, "agent.max_tokens", 8192),
        temperature=getattr(args, "agent.temperature", 0.7),
        refiner_model_name=getattr(args, "agent.refiner.model", "gemini/gemini-2.5-flash"),
        refiner_config_path=os.path.abspath(
            os.path.join(os.path.dirname(__file__), "team/refiner.yaml")
        ),
        competition_directory=competition_data_dir,
        code_dir=code_dir,
        submission_dir=submission_dir,
        logs_dir=logs_dir,
        exec_timeout=getattr(args, "exec.timeout", 300),
    )
    asyncio.run(run_workflow(agent, getattr(args, "revision_max_steps", 2)))


if __name__ == "__main__":
    main()
