"""Who is the agent working for? The /chat endpoint puts the logged-in user's id into the run's config (server side;
the browser cannot set it), and everything the agent touches (prefetch, every tool) reads it from there."""
from langgraph.config import get_config


def current_owner() -> int | None:
    """The user id of the running agent. A real agent run always has a thread_id (the checkpointer needs one), and then
    the user_id must be there too, so a forgotten one fails loudly instead of quietly reading the shared collection.
    Without a thread_id (scripts, a tool called directly) the legacy shared collection (None) is used."""
    try:
        configurable = get_config().get("configurable") or {}
    except RuntimeError:
        return None
    if "user_id" in configurable:
        return configurable["user_id"]
    if "thread_id" in configurable:
        raise RuntimeError("agent run without a user_id in its config")
    return None
