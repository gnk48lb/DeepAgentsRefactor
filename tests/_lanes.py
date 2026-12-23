"""测试分道清单：conftest.py 与 run_tests.py 共用的唯一来源（只允许 import 标准库）。

- 共享道（默认）：同一个 pytest 进程里一起跑。
- 隔离道：每个文件单独起一个 pytest 进程。这些文件在 import 时会替换 sys.modules 里的真实模块，
  或改写 config / 缓存等进程级全局状态，放进同一进程会互相污染。
- 忽略：不进任何一道（e2e / live）。
文件名都相对 tests/。
"""

ISOLATED = [
    # import 时用 sys.modules 替换真实模块（app.agents.orchestrator / app.memory.* / app.services.startup 等）
    "smoke_chat_service.py",
    "smoke_cloud_service.py",
    "smoke_file_delivery.py",
    "smoke_qq_files.py",
    "smoke_session_archive.py",
    "smoke_steering.py",
    "smoke_vision.py",
    "test_failed_turn_context.py",
    "test_progress_chat.py",
    "test_logging_context.py",
    # import 时改写 config 属性 / models 缓存，或依赖"谁先 import app.config"
    "smoke_knowledge.py",
    "smoke_memory.py",
    "smoke_models.py",
    # 文件头约定：严禁导入 app.infra.models / app.agents.orchestrator，保持在干净进程里跑
    "smoke_skills.py",
]

IGNORED = [
    "smoke_markitdown_e2e.py",  # e2e：真实拉起 MCP 子进程，有意不进一键运行
]

# 旧 runner 在 cdad35d 上每个文件的场景数（合计 505）。迁移时只能增不能减；
# 确需减少（例如合并用例），必须在这里改数字并在旁边写明原因。
EXPECTED_CASES = {
    "smoke_amap_contract.py": 5,
    "smoke_amap_http.py": 13,
    "smoke_architecture.py": 8,
    "smoke_budget.py": 21,
    "smoke_chat_service.py": 49,
    "smoke_cloud_assets.py": 8,
    "smoke_cloud_data.py": 7,
    "smoke_cloud_mode.py": 11,
    "smoke_cloud_service.py": 6,
    "smoke_delivery_tools.py": 23,
    "smoke_file_agent.py": 23,
    "smoke_file_delivery.py": 26,
    "smoke_host_shell.py": 11,
    "smoke_knowledge.py": 6,
    "smoke_lite_paths.py": 5,
    "smoke_memory.py": 12,
    "smoke_modal.py": 24,
    "smoke_models.py": 5,
    "smoke_multiuser.py": 25,
    "smoke_orchestrator.py": 17,
    "smoke_qq_files.py": 25,
    "smoke_sandbox.py": 21,
    "smoke_scheduled_agent.py": 7,
    "smoke_scheduler.py": 33,
    "smoke_session.py": 12,
    "smoke_session_archive.py": 40,
    "smoke_skills.py": 1,
    "smoke_steering.py": 21,
    "smoke_units.py": 19,
    "smoke_vision.py": 21,
}
