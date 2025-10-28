import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from strands import Agent, tool
from tsagent.team.model_factory import create_model

load_dotenv()


@tool
def repeat_text(text: str, times: int) -> str:
    if times < 0:
        raise ValueError("times must be non-negative")
    return text * times


class EchoOutput(BaseModel):
    message: str = Field(description="Echoed message from the agent")


def build_agent(model_name) -> Agent:
    model = create_model(model_name=model_name, max_tokens=256, temperature=0.0)
    agent = Agent(
        model=model,
        tools=[repeat_text],
        system_prompt="You are a helpful assistant. Use tools when asked.",
        callback_handler=None,
    )
    return agent


def run_sync_tests():
    preferred_model = os.getenv("TEST_MODEL", "x-ai/grok-code-fast-1")
    agent = build_agent(preferred_model)

    resp1 = agent("Say 'hello' in one word only")
    print("chat response:", str(resp1).rstrip("\n"))

    resp2 = agent("Call repeat_text with text='ha' and times=3, return only the result")
    print("tool response:", str(resp2).rstrip("\n"))

    resp3 = agent.structured_output(
        EchoOutput,
        (
            "Return a structured output that conforms to the EchoOutput "
            "pydantic model with message='done'"
        ),
    )
    assert isinstance(resp3, EchoOutput) and resp3.message == "done"
    print("pydantic response:", resp3.model_dump())


if __name__ == "__main__":
    run_sync_tests()
