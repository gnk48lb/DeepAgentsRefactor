"""网页聊天 v1 契约模型、Fixtures 与离线 JSON Schema 导出单测（原生 pytest，共享道）。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from app.services import web_contract as wc

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "web_contract_v1.json"
EXPORT_SCRIPT = ROOT / "scripts" / "export_web_schema.py"

_FORBIDDEN_KEYS = {"raw_id", "user_id", "started_at", "level", "detail", "path"}


def _collect_keys(obj: object) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k))
            found.update(_collect_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_collect_keys(item))
    return found


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixtures_have_no_forbidden_keys(fixtures):
    leaked = _collect_keys(fixtures) & _FORBIDDEN_KEYS
    assert not leaked, f"fixtures 泄露了禁用字段: {sorted(leaked)}"


def test_fixtures_validate_against_models(fixtures):
    # state
    idle_state = wc.WebStateResponse.model_validate(fixtures["state"]["idle"])
    assert idle_state.running is None
    running_state = wc.WebStateResponse.model_validate(fixtures["state"]["running"])
    assert isinstance(running_state.running, wc.RunningTurn)
    assert running_state.running.source == "web"

    # sessions / create / activate
    sessions = wc.SessionListResponse.model_validate(fixtures["sessions"])
    assert len(sessions.sessions) == 2
    assert sessions.active_session_id == sessions.sessions[0].id

    wc.CreateSessionRequest.model_validate(fixtures["create_session"]["request"])
    created = wc.CreateSessionResponse.model_validate(fixtures["create_session"]["response"])
    assert created.active_session_id == created.session.id

    activated = wc.ActivateSessionResponse.model_validate(fixtures["activate_session"])
    assert activated.active_session_id

    # messages（覆盖全部要求的展示形态）
    msg_list = wc.MessageListResponse.model_validate(fixtures["messages"])
    types_present = {m.type for m in msg_list.messages}
    assert types_present == set(wc.DISPLAY_EVENT_TYPES)

    md_messages = [m for m in msg_list.messages if m.type == "assistant_message"]
    assert all(isinstance(m.parts[0], wc.TextPart) and m.parts[0].format == "markdown" for m in md_messages)
    assert any(isinstance(m.parts[0], wc.TextPart) and "\n" in m.parts[0].text for m in md_messages)

    user_messages = [m for m in msg_list.messages if m.type == "user_message"]
    assert all(isinstance(m.parts[0], wc.TextPart) and m.parts[0].format == "plain" for m in user_messages)
    assert any(
        isinstance(p, wc.ImagePart) and p.artifact_id is None and p.count == 2 for m in user_messages for p in m.parts
    )

    assert any(isinstance(p, wc.ImagePart) and p.artifact_id is not None for m in md_messages for p in m.parts)
    assert any(
        isinstance(p, wc.FilePart) and p.artifact_id is not None and p.direction == "download"
        for m in md_messages
        for p in m.parts
    )
    assert any(m.origin == "qq" and any(getattr(p, "qq_only", False) for p in m.parts) for m in md_messages)

    # send / stop
    wc.SendMessageRequest.model_validate(fixtures["send_message"]["request"])
    accepted = wc.SendMessageResponse.model_validate(fixtures["send_message"]["response_accepted"])
    dup = wc.SendMessageResponse.model_validate(fixtures["send_message"]["response_duplicate"])
    assert accepted.status == "accepted" and accepted.duplicate is False
    assert dup.status == "accepted" and dup.duplicate is True and dup.base_seq == accepted.base_seq

    wc.StopRequest.model_validate(fixtures["stop"]["request"])
    assert wc.StopResponse.model_validate(fixtures["stop"]["response_idle"]).status == "idle"
    assert wc.StopResponse.model_validate(fixtures["stop"]["response_stopped"]).status == "stopped"

    # errors
    sc_err = wc.SessionChangedErrorResponse.model_validate(fixtures["errors"]["session_changed"])
    assert sc_err.error == "session_changed" and sc_err.active_session_id
    busy_err = wc.BusyErrorResponse.model_validate(fixtures["errors"]["busy"])
    assert busy_err.error == "busy" and isinstance(busy_err.running, wc.RunningTurn)
    cmd_err = wc.ErrorResponse.model_validate(fixtures["errors"]["command_not_allowed"])
    assert cmd_err.error == "command_not_allowed" and cmd_err.message == "该命令请在 QQ 使用"

    # SSE events
    sse = fixtures["sse"]
    sse_models = {
        "hello": wc.HelloEvent,
        "turn_start": wc.TurnStartEvent,
        "progress": wc.ProgressEvent,
        "artifact": wc.ArtifactEvent,
        "turn_end": wc.TurnEndEvent,
        "notice": wc.NoticeEvent,
        "active_session": wc.ActiveSessionEvent,
        "session_gone": wc.SessionGoneEvent,
        "auth_revoked": wc.AuthRevokedEvent,
    }
    assert set(sse.keys()) == set(sse_models.keys())
    for event_name, model in sse_models.items():
        model.model_validate(sse[event_name])


def test_constants_consistency():
    assert wc.DISPLAY_EVENT_TYPES == (
        "user_message",
        "assistant_message",
        "scheduled_push",
        "turn_failed",
        "session_reset",
        "file_uploaded",
        "approval_request",
    )
    assert "turn_abandoned" not in wc.DISPLAY_EVENT_TYPES

    assert len(wc.TURN_FAILED_REASONS) == 8
    assert "process_restart" in wc.TURN_FAILED_REASONS
    assert "vision_rejected" in wc.TURN_FAILED_REASONS
    assert set(wc.TURN_FAILED_TEXT_MAP.keys()) == set(wc.TURN_FAILED_REASONS)
    assert wc.TURN_FAILED_TEXT_MAP["user_stop"] == "已停止"
    assert wc.TURN_FAILED_FALLBACK_TEXT == "处理时出了点问题，请稍后再试"

    assert "message" in wc.SSE_EVENT_NAMES
    assert set(wc.V2_RESERVED_SSE_EVENTS) == {"delta", "trace"}
    assert set(wc.V2_RESERVED_SSE_EVENTS).issubset(wc.SSE_EVENT_NAMES)
    assert len(wc.SSE_EVENT_NAMES) == 12


def test_strict_contract_constraints():
    # RunningTurn 不含且拒绝 started_at
    assert "started_at" not in wc.RunningTurn.model_fields
    with pytest.raises(ValidationError):
        wc.RunningTurn.model_validate(
            {"session_id": "s1", "elapsed_seconds": 1.0, "started_at": 123.0, "source": "web"}
        )

    # HelloEvent.running 接受 RunningTurn | None，拒绝裸 bool
    h_none = wc.HelloEvent.model_validate(
        {"session_id": "s1", "latest_seq": 0, "active_session_id": "s1", "running": None}
    )
    assert h_none.running is None
    h_run = wc.HelloEvent.model_validate(
        {
            "session_id": "s1",
            "latest_seq": 2,
            "active_session_id": "s1",
            "running": {"session_id": "s1", "elapsed_seconds": 0.5, "source": "qq"},
        }
    )
    assert isinstance(h_run.running, wc.RunningTurn)
    for bad_running in (True, False):
        with pytest.raises(ValidationError):
            wc.HelloEvent.model_validate(
                {"session_id": "s1", "latest_seq": 0, "active_session_id": "s1", "running": bad_running}
            )

    # NoticeEvent 不含且拒绝 level
    assert "level" not in wc.NoticeEvent.model_fields
    with pytest.raises(ValidationError):
        wc.NoticeEvent.model_validate({"session_id": "s1", "client_msg_id": "c1", "text": "x", "level": "warn"})

    # TurnEndEvent 不含且拒绝 outcome
    assert "outcome" not in wc.TurnEndEvent.model_fields
    with pytest.raises(ValidationError):
        wc.TurnEndEvent.model_validate({"session_id": "s1", "latest_seq": 3, "outcome": "ok"})

    # SendMessageRequest 缺少或空 client_msg_id 报错
    with pytest.raises(ValidationError):
        wc.SendMessageRequest.model_validate({"session_id": "s1", "text": "hi"})
    with pytest.raises(ValidationError):
        wc.SendMessageRequest.model_validate({"session_id": "s1", "client_msg_id": "", "text": "hi"})

    # CreateSessionResponse 含 session 与 active_session_id
    assert {"session", "active_session_id"} == set(wc.CreateSessionResponse.model_fields.keys())


def test_message_part_discriminator_roundtrip():
    adapter = TypeAdapter(wc.MessagePart)
    samples = [
        {"type": "text", "text": "hi", "format": "markdown"},
        {"type": "image", "artifact_id": "a1", "count": 1},
        {"type": "file", "name": "out.csv", "size": 12, "artifact_id": "f1"},
        {"type": "progress", "text": "稍等"},
        {"type": "trace", "name": "KnowledgeAgent", "status": "ok", "summary": "done"},
    ]
    for raw in samples:
        parsed = adapter.validate_python(raw)
        assert parsed.type == raw["type"]
        assert adapter.validate_json(json.dumps(raw)).type == raw["type"]


def test_export_web_schema_script(tmp_path):
    # 1) stdout 模式
    proc = subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    schema = json.loads(proc.stdout)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    defs = schema["$defs"]
    for model in wc.CONTRACT_MODELS:
        assert model.__name__ in defs, f"Schema 缺少模型定义: {model.__name__}"
    constants = schema["x-web-contract-constants"]
    assert constants["DISPLAY_EVENT_TYPES"] == list(wc.DISPLAY_EVENT_TYPES)
    assert constants["TURN_FAILED_REASONS"] == list(wc.TURN_FAILED_REASONS)
    assert constants["SSE_EVENT_NAMES"] == list(wc.SSE_EVENT_NAMES)
    assert "started_at" not in defs["RunningTurn"]["properties"]
    assert "level" not in defs["NoticeEvent"]["properties"]
    assert "outcome" not in defs["TurnEndEvent"]["properties"]

    # 2) --output 文件模式
    out_file = tmp_path / "nested" / "web_contract_v1.json"
    subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), "--output", str(out_file)],
        cwd=str(ROOT),
        check=True,
    )
    assert json.loads(out_file.read_text(encoding="utf-8")) == schema
