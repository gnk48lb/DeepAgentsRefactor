"""主管提示词的【进度说明】（app/agents/prompts.py::with_progress_section）。纯字符串断言，共享道。

设计要点：旧常量一个字节都不动；进度说明在 orchestrator 构图时按开关“纯插入”（和 with_scheduler_section 同一思路），
所以旧的 sha256 基线、only_inserts、`system_prompt is CLOUD_*` 身份断言全都不受影响。
"""
import re

import pytest

from app.agents import prompts as P

CLOUD_INTERACTIVE = [
    "CLOUD_MAIN_AGENT_PROMPT",
    "CLOUD_MAIN_AGENT_PROMPT_CODE",
    "CLOUD_MAIN_AGENT_PROMPT_CODE_FILES",
    "CLOUD_MAIN_AGENT_PROMPT_CODE_FILES_SCHED",
    "CLOUD_MAIN_AGENT_PROMPT_CODE_SCHED",
    "CLOUD_MAIN_AGENT_PROMPT_SCHED",
]
# 同一段文字会被拼进带 / 不带 CodeAgent 的所有 cloud 变体：既不能出现 desktop 专家与宿主机词汇，也不能提 CodeAgent / 沙箱
FORBIDDEN = ("FileAgent", "DesktopAgent", "BrowserAgent", "workspace", "宿主机", "Docker", "CodeAgent", "沙箱", "SQLAgent")


@pytest.mark.parametrize("name", CLOUD_INTERACTIVE)
def test_pure_insertion_after_hidden_process_section(name):
    base = getattr(P, name)
    out = P.with_progress_section(base)
    assert out.count(P._PROGRESS_SECTION) == 1 and out.replace(P._PROGRESS_SECTION, "", 1) == base      # 纯插入：其余一字不变
    assert out.index("【过程不可见】") < out.index("【进度说明】") < out.index("【长期记忆】")
    assert out.index("【进度说明】") == out.index(P._PROGRESS_ANCHOR) + len(P._PROGRESS_ANCHOR)         # 紧跟在【过程不可见】那一节之后


@pytest.mark.parametrize("name", CLOUD_INTERACTIVE)
def test_old_constants_are_untouched(name):
    assert "【进度说明】" not in getattr(P, name)                                                          # 常量本身没有被改写


def test_section_text_constraints():
    section = P._PROGRESS_SECTION
    for word in FORBIDDEN:
        assert word not in section, word
    assert "@@" not in section
    assert not re.search(r"\w\.(?:pdf|docx?|xlsx?|pptx?|csv|txt|png|jpe?g|zip|md|py)\b", section, re.IGNORECASE)   # 不裸写带后缀的文件名
    assert section.startswith("【进度说明】\n") and section.endswith("\n\n")
    assert "唯一例外" in section and "task" in section and "30 字" in section and "不能只说不做" in section


def test_anchor_is_unique_and_scheduled_prompt_is_rejected():
    assert P._MEMBER_PROMPT_TEMPLATE.count(P._PROGRESS_ANCHOR) == 1
    with pytest.raises(AssertionError):
        P.with_progress_section(P.CLOUD_SCHEDULED_MAIN_AGENT_PROMPT)                                    # 无人值守的定时任务没有【过程不可见】，不该拼
    with pytest.raises(AssertionError):
        P.with_progress_section(P.with_progress_section(P.CLOUD_MAIN_AGENT_PROMPT))                      # 不允许拼两次


def test_build_member_main_prompt_signature_and_output_unchanged():
    import inspect
    assert "progress" not in inspect.signature(P.build_member_main_prompt).parameters      # 进度说明不走这个函数：它的签名与输出保持不变
    assert P.build_member_main_prompt(False, web_read=True) == P.CLOUD_MAIN_AGENT_PROMPT
