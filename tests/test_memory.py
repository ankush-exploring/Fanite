import unittest
from typing import Any, List, Optional

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.memory import (
    build_memory_middleware,
    get_messages_to_trim,
    make_thread_config,
)


class ScriptedChatModel(BaseChatModel):
    """Deterministic local chat model recording seen prompts for multi-turn unit tests."""

    seen_histories: List[List[str]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-test-chat"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_histories.append([f"{m.type}:{m.content}" for m in messages])
        last_msg = messages[-1]

        # If the user asks to "lookup", invoke the dummy tool once
        if isinstance(last_msg, HumanMessage) and "lookup" in str(last_msg.content).lower():
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "dummy_search",
                        "args": {"query": str(last_msg.content)},
                        "id": f"call_{len(self.seen_histories)}",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=f"Saw {len(messages)} messages in context.")
                )
            ]
        )


class TestConversationMemory(unittest.TestCase):
    def test_get_messages_to_trim_respects_human_turn_boundaries(self):
        msgs = [
            HumanMessage(id="h1", content="q1"),
            AIMessage(id="a1_tc", content="", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
            ToolMessage(id="t1", content="tool1", tool_call_id="c1"),
            AIMessage(id="a1", content="ans1"),
            HumanMessage(id="h2", content="q2"),
            AIMessage(id="a2", content="ans2"),
            HumanMessage(id="h3", content="q3"),
        ]
        # With max_turns=2, turn 1 (including its ToolMessage) is trimmed cleanly
        stale = get_messages_to_trim(msgs, max_turns=2)
        self.assertEqual([m.id for m in stale], ["h1", "a1_tc", "t1", "a1"])

        # With max_turns=3, nothing is trimmed
        self.assertEqual(get_messages_to_trim(msgs, max_turns=3), [])

    def test_in_memory_checkpointer_retains_and_trims_turns(self):
        @tool
        def dummy_search(query: str) -> str:
            """Dummy search tool."""
            return f"Result for {query}"

        llm = ScriptedChatModel()
        agent = create_agent(
            model=llm,
            tools=[dummy_search],
            middleware=[build_memory_middleware(max_turns=2)],
            checkpointer=InMemorySaver(),
        )
        cfg = make_thread_config("test-thread")

        # Turn 1 (with tool call: model sees Human + AI(tool_calls) + ToolMessage = 3 msgs)
        r1 = agent.invoke({"messages": [{"role": "user", "content": "lookup ViT"}]}, config=cfg)
        self.assertIn("Saw 3 messages", r1["messages"][-1].content)

        # Turn 2 (follow-up without tool call sees Turn 1's 4 msgs + Turn 2 Human = 5 msgs)
        r2 = agent.invoke({"messages": [{"role": "user", "content": "compare those"}]}, config=cfg)
        last_seen = llm.seen_histories[-1]
        self.assertTrue(any("lookup ViT" in item for item in last_seen))
        self.assertTrue(any("Result for lookup ViT" in item for item in last_seen))
        self.assertIn("Saw 5 messages", r2["messages"][-1].content)

        # Turn 3 (max_turns=2 trims Turn 1 completely before Turn 3 model call)
        agent.invoke({"messages": [{"role": "user", "content": "third question"}]}, config=cfg)
        turn3_seen = llm.seen_histories[-1]
        self.assertFalse(any("lookup ViT" in item for item in turn3_seen))
        self.assertFalse(any("Result for lookup ViT" in item for item in turn3_seen))
        self.assertTrue(any("compare those" in item for item in turn3_seen))
        self.assertTrue(any("third question" in item for item in turn3_seen))

        # Separate thread_id starts completely isolated
        other_cfg = make_thread_config("other-thread")
        r_other = agent.invoke(
            {"messages": [{"role": "user", "content": "fresh session"}]}, config=other_cfg
        )
        self.assertIn("Saw 1 messages", r_other["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()
