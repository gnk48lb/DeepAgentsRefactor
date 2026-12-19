"""/web 与 /web off 斜杠命令单元测试（原生 pytest，共享道）。"""

import re

import pytest

from app import config
from app.infra import session_store, web_store
from app.infra.session_store import SessionStore
from app.services import chat_commands, chat_service, web_auth
from app.utils.identity import cli_member_identity, owner_identity, resolve_platform_user
from app.utils.text import URL_REGEX

OWNER_OID = "OWNEROPENID00001"
MEMBER_A_OID = "MEMBEROPENID0001"
MEMBER_B_OID = "MEMBEROPENID0002"
_CODE_RE = re.compile(r"[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}")


@pytest.fixture
def web_env(tmp_path, monkeypatch):
    """隔离会话库与 web.db 路径（不提前建 web.db，便于断言未开启时不建库）。"""
    sessions = SessionStore(str(tmp_path / "sessions.db"))
    session_store.set_store(sessions)
    web_db = tmp_path / "web.db"
    web_store.close_web_store()
    monkeypatch.setattr(config, "WEB_DB_PATH", str(web_db))
    monkeypatch.setattr(config, "OWNER_USER_IDS", frozenset({OWNER_OID}))
    monkeypatch.setattr(chat_service.chat_state, "_initialized", True)
    try:
        yield sessions, web_db
    finally:
        web_store.close_web_store()
        session_store.set_store(None)
        sessions.close()
        monkeypatch.setattr(chat_service.chat_state, "_initialized", False)


def _assert_not_reset(reply_text: str, sessions: SessionStore, uid: str) -> None:
    assert "对话上下文已清空" not in reply_text
    sid = sessions.peek_active_session_id(user_id=uid)
    if sid is not None:
        events = sessions.get_events(sid)
        assert not any(ev.type == "session_reset" for ev in events)


async def test_parse_web_command_and_no_reexport():
    assert chat_commands._parse_command("/web") == ("/web", "")
    assert chat_commands._parse_command("/WEB off") == ("/web", "off")
    assert chat_commands._parse_command("/webx") is None
    assert "_cmd_web" not in vars(chat_service)


@pytest.mark.parametrize("identity", [owner_identity("cli"), cli_member_identity("alice")])
async def test_cli_identity_rejected_without_creating_db(web_env, monkeypatch, identity):
    sessions, web_db = web_env
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)

    reply = await chat_service.process_message("/web", None, identity=identity)
    assert reply is not None
    assert "命令行里不需要" in reply.text
    _assert_not_reset(reply.text, sessions, identity.user_id)
    assert not web_db.exists()


@pytest.mark.parametrize("deploy_mode, web_enabled", [("cloud", False), ("desktop", True), ("desktop", False)])
async def test_disabled_or_non_cloud_rejected_without_creating_db(web_env, monkeypatch, deploy_mode, web_enabled):
    sessions, web_db = web_env
    monkeypatch.setattr(config, "DEPLOY_MODE", deploy_mode)
    monkeypatch.setattr(config, "WEB_ENABLED", web_enabled)

    member = resolve_platform_user(MEMBER_A_OID)
    reply = await chat_service.process_message("/web", None, identity=member)
    assert reply is not None
    assert "网页入口未开启" in reply.text
    _assert_not_reset(reply.text, sessions, member.user_id)
    assert not web_db.exists()

    off_reply = await chat_service.process_message("/web off", None, identity=member)
    assert off_reply is not None
    assert "网页入口未开启" in off_reply.text
    _assert_not_reset(off_reply.text, sessions, member.user_id)
    assert not web_db.exists()


async def test_blocked_member_intercepted_before_web_command(web_env, monkeypatch):
    sessions, web_db = web_env
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)

    member = resolve_platform_user(MEMBER_A_OID)
    sessions.touch_user(member.user_id)
    sessions.set_user_blocked(member.user_id, True)

    reply = await chat_service.process_message("/web", None, identity=member)
    assert reply is not None
    assert reply.text == chat_service._BLOCKED_TEXT
    assert not web_db.exists()


async def test_web_issue_redeem_and_off_and_unknown_subcommand(web_env, monkeypatch):
    sessions, _web_db = web_env
    monkeypatch.setattr(config, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(config, "WEB_ENABLED", True)

    owner = resolve_platform_user(OWNER_OID)
    member_a = resolve_platform_user(MEMBER_A_OID)
    member_b = resolve_platform_user(MEMBER_B_OID)

    # 先确保各自有活动会话，便于验证不会误落入 /reset
    sessions.get_active_session_id(user_id=owner.user_id)
    sessions.get_active_session_id(user_id=member_a.user_id)

    reply = await chat_service.process_message("/web", None, identity=member_a)
    assert reply is not None
    assert "5 分钟" in reply.text
    assert "只能自己用，别发给别人" in reply.text
    assert URL_REGEX.search(reply.text) is None
    assert "." not in reply.text
    _assert_not_reset(reply.text, sessions, member_a.user_id)

    m = _CODE_RE.search(reply.text)
    assert m is not None, reply.text
    login_a = web_auth.redeem_login_code(m.group(0))
    assert login_a is not None and login_a.role == "member"

    # B 和 owner 也登录，确认 /web off 只撤销发送者自己的会话
    reply_b = await chat_service.process_message("/web", None, identity=member_b)
    assert reply_b is not None
    mb = _CODE_RE.search(reply_b.text)
    assert mb is not None
    login_b = web_auth.redeem_login_code(mb.group(0))
    assert login_b is not None and login_b.role == "member"

    reply_owner = await chat_service.process_message("/web", None, identity=owner)
    assert reply_owner is not None
    mo = _CODE_RE.search(reply_owner.text)
    assert mo is not None
    login_o = web_auth.redeem_login_code(mo.group(0))
    assert login_o is not None and login_o.role == "owner"

    off_reply = await chat_service.process_message("/web off", None, identity=member_a)
    assert off_reply is not None
    _assert_not_reset(off_reply.text, sessions, member_a.user_id)
    assert web_auth.authenticate_session(login_a.token).status == "unauthorized"
    assert web_auth.authenticate_session(login_b.token) == web_auth.SessionAuth("ok", "member")
    assert web_auth.authenticate_session(login_o.token) == web_auth.SessionAuth("ok", "owner")

    # 未知子参数只提示用法，不落入 /reset
    bad_reply = await chat_service.process_message("/web foo", None, identity=owner)
    assert bad_reply is not None and "用法" in bad_reply.text
    _assert_not_reset(bad_reply.text, sessions, owner.user_id)
