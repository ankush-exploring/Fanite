from langchain.agents.middleware import before_model
from langchain_core.messages import RemoveMessage


def get_messages_to_trim(messages, max_turns=3):
    """
    Return older messages beyond the most recent `max_turns` user turns.
    Trims strictly at HumanMessage boundaries so an AIMessage(tool_calls) and
    its corresponding ToolMessage are never separated.
    """
    if max_turns < 1 or not messages:
        return []

    human_indices = [
        idx
        for idx, msg in enumerate(messages)
        if getattr(msg, "type", None) == "human" or type(msg).__name__ == "HumanMessage"
    ]
    if len(human_indices) <= max_turns:
        return []

    cutoff_idx = human_indices[-max_turns]
    return list(messages[:cutoff_idx])


def build_memory_middleware(max_turns=3):
    """Create a LangChain @before_model middleware enforcing a turn-level sliding window."""

    @before_model
    def trim_conversation_history(state, runtime):
        stale_messages = get_messages_to_trim(state["messages"], max_turns=max_turns)
        removals = [
            RemoveMessage(id=msg.id)
            for msg in stale_messages
            if getattr(msg, "id", None) is not None
        ]
        if removals:
            return {"messages": removals}
        return None

    return trim_conversation_history


def make_thread_config(thread_id="research-session-1"):
    """Build the LangGraph runnable config dictionary for a conversation thread."""
    return {"configurable": {"thread_id": thread_id}}
