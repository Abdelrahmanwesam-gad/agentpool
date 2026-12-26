"""Configured knowledge / resources reach the model (#51)."""

from typing import TYPE_CHECKING

from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentpool import Agent
from agentpool.messaging import ChatMessage
from agentpool.messaging.message_history import MessageHistory
from agentpool.prompts.prompts import FilePrompt, PromptMessage, StaticPrompt
from agentpool.sessions import SessionRegistry
from agentpool_config.knowledge import Knowledge


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from pydantic_ai import ModelMessage


async def test_message_history_loads_its_resources(tmp_path: Path) -> None:
    path = tmp_path / "facts.txt"
    path.write_text("the code word is BANANA")
    async with MessageHistory(resources=[str(path)]) as history:
        assert any("BANANA" in str(p) for p in history.get_pending_parts())


async def test_agent_knowledge_is_in_the_model_context(tmp_path: Path) -> None:
    path = tmp_path / "facts.txt"
    path.write_text("the code word is BANANA")
    seen: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    knowledge = Knowledge(paths=[str(path)])
    agent = Agent(name="a", model=FunctionModel(stream_function=model), knowledge=knowledge)
    async with agent:
        await agent.run("what is the code word?")
    assert "BANANA" in seen[0]


async def test_new_sessions_reuse_agent_knowledge(tmp_path: Path) -> None:
    page = tmp_path / "facts.html"
    page.write_text("<h1>BANANA</h1>")
    style = tmp_path / "style.txt"
    style.write_text('Answer like {"fruit": 1}')
    knowledge = Knowledge(
        paths=[str(tmp_path / "*.html")],
        convert_to_markdown=True,
        prompts=[
            StaticPrompt(
                description="example",
                messages=[PromptMessage(role="user", content='Example {"a": 2}')],
            ),
            FilePrompt(description="style", path=style),
        ],
    )
    seen: list[str] = []

    async def model(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    agent = Agent(name="a", model=FunctionModel(stream_function=model), knowledge=knowledge)
    sessions = SessionRegistry()
    async with agent:
        await agent.run("hello")
        page.write_text("changed")
        session = sessions.create("a")
        await agent.run("hello", session=session)
        await agent.run("again", session=session)
        await agent.run("fork", session=session.fork())
        seeded = sessions.create("a", messages=[ChatMessage.user_prompt(message="previous")])
        await agent.run("hello", session=seeded)

    assert len(seen) == 5
    for request in seen:
        assert request.count("BANANA") == 1
        assert "<h1>" not in request
        assert 'Answer like {"fruit": 1}' in request
        assert 'Example {"a": 2}' in request
