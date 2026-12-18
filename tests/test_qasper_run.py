import json
from types import SimpleNamespace

import httpx

from eval import qasper_run


def test_a_flagged_passage_is_isolated_and_scored_last():
    def reply(request):
        passages = [p["text"] for p in json.loads(request.content)["passages"]]
        if "bad" in passages:
            return httpx.Response(422, json={"error": {"message": "input rejected by content safety screening"}})
        return httpx.Response(200, json={"rankings": [{"index": i, "logit": float(len(t))} for i, t in enumerate(passages)], "usage": {"total_tokens": 1}})

    fake = SimpleNamespace(_model="m", _client=httpx.Client(transport=httpx.MockTransport(reply)))
    candidates = [SimpleNamespace(text=t) for t in ("aa", "bad", "aaaa", "a")]
    qasper_run.COUNT.clear()
    order = qasper_run.splitting_order(fake, "q", candidates)
    assert [i for i, _ in order] == [2, 0, 3, 1] and qasper_run.COUNT["passages_flagged"] == 1
