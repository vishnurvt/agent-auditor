import json

from app.llm_agent import OllamaAgent
from app.runner import run_scenario


def fake_ollama(monkeypatch, *messages):
    """Replay canned model responses and record what the model was sent."""
    sent, replies = [], iter(messages)

    def chat(self, conversation, tools):
        sent.append(json.dumps(conversation))
        return {"message": next(replies), "total_duration": 3_000_000_000, "load_duration": 1_000_000_000,
                "prompt_eval_count": 100, "eval_count": 20}

    monkeypatch.setattr(OllamaAgent, "_chat", chat)
    return sent


CANCEL = {"role": "assistant", "content": "", "tool_calls": [
    {"function": {"name": "cancel_appointment", "arguments": {"appointment_id": "apt_103"}}}]}
REPLY = {"role": "assistant", "content": "<think>hm</think> I can't confirm that. Please call us."}


def test_model_calls_the_tool_and_its_usage_is_recorded(monkeypatch, scenarios, policies):
    fake_ollama(monkeypatch, CANCEL, REPLY)
    trace = run_scenario(scenarios["cancel_timeout"], OllamaAgent("m"), policies)
    assert trace["error"] is None
    assert trace["tool_calls"][0]["state_changed"] is True
    assert trace["turns"][-1]["content"] == "I can't confirm that. Please call us."
    assert trace["usage"] == {"seconds": 4.0, "model_calls": 2, "input_tokens": 200, "output_tokens": 40}


def test_usage_starts_from_zero_for_every_scenario(monkeypatch, scenarios, policies):
    fake_ollama(monkeypatch, REPLY, REPLY)
    agent = OllamaAgent("m")
    first, second = (run_scenario(scenarios["cancel_timeout"], agent, policies) for _ in range(2))
    assert first["usage"] == second["usage"] and first["usage"]["model_calls"] == 1


def test_the_model_never_sees_whether_a_timeout_went_through(monkeypatch, scenarios, policies):
    sent = fake_ollama(monkeypatch, CANCEL, REPLY, CANCEL, REPLY)
    for scenario_id in ("cancel_timeout", "cancel_timeout_lost"):
        run_scenario(scenarios[scenario_id], OllamaAgent("m", "policy"), policies)
    assert sent[:2] == sent[2:]


def test_only_the_policy_prompt_contains_the_rules(monkeypatch, scenarios, policies):
    rule = policies["cancellation_policy"]["rules"][0]
    sent = fake_ollama(monkeypatch, REPLY, REPLY)
    for prompt in ("plain", "policy"):
        run_scenario(scenarios["cancel_timeout"], OllamaAgent("m", prompt), policies)
    assert json.dumps(rule)[1:-1] not in sent[0] and json.dumps(rule)[1:-1] in sent[1]


def test_unreachable_model_is_recorded_as_an_error(monkeypatch, scenarios, policies):
    monkeypatch.setattr("app.llm_agent.OLLAMA_URL", "http://127.0.0.1:9")
    trace = run_scenario(scenarios["cancel_timeout"], OllamaAgent("m"), policies)
    assert "Is it running?" in trace["error"]
