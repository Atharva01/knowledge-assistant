"""Does a passage support a claim? `llm_judge` asks the model; `fake_judge` is a deterministic stand-in for tests and CI.

Caveat: if the judge is the same model that wrote the answers it is known to favour its own wording. Check the judge against
hand labels first (python -m eval.calibrate) and read its numbers as a trend, not as truth."""
import re

from langchain_deepseek import ChatDeepSeek

from app import settings

VERDICTS = ("supported", "partial", "unsupported")
PROMPT = (
    "You check one claim against one passage from a document. Say whether the passage supports the claim.\n"
    "Reply with exactly one word: supported (the passage states or clearly implies the whole claim), "
    "partial (only part of the claim is in the passage), or unsupported (the passage does not say it, or contradicts it).\n\n"
    "Passage:\n{passage}\n\nClaim:\n{claim}"
)


def parse_verdict(reply: str) -> str:
    """The first verdict word in the reply; anything else counts as unsupported (a muddled judge must not flatter the answer)."""
    for word in re.findall(r"[a-z]+", reply.lower()):
        if word in VERDICTS:
            return word
    return "unsupported"


def llm_judge(claim: str, passage: str) -> str:
    model = ChatDeepSeek(model=settings.LLM_MODEL, temperature=0, max_tokens=settings.LLM_MAX_TOKENS)
    return parse_verdict(model.invoke(PROMPT.format(claim=claim, passage=passage)).text)


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def fake_judge(claim: str, passage: str) -> str:
    """Word overlap: no network, no cost, same answer every time. For unit tests and CI only."""
    claim_words = words(claim)
    share = len(claim_words & words(passage)) / len(claim_words) if claim_words else 0
    return "supported" if share >= 0.6 else "partial" if share >= 0.3 else "unsupported"
