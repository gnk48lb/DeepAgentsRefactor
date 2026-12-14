"""专家智能体规范数据结构定义 (所在层: L4)"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.agents.budget import build_budget_middleware, tool_limit_for


@dataclass(frozen=True)
class ExpertSpec:
    name: str
    description: str
    system_prompt: str
    tools_factory: Callable[[], Sequence]  # 延迟取工具
    model_key: str  # app.infra.models 上的属性名
    skills: tuple[str, ...] = ()
    # 叠加在通用预算之上的单工具限次：{工具名: 一次委派内的调用上限}。
    # 通用预算按“全部工具合计”计数，这里按工具名各自计数（ToolCallLimitMiddleware 的 tool_name 参数），两者互不干扰。
    tool_limits: tuple[tuple[str, int], ...] = ()

    def to_subagent(self, models) -> dict:  # 产出 deepagents 的 SubAgent dict
        d = {
            "name": self.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "tools": list(self.tools_factory()),
            "model": getattr(models, self.model_key),
            "middleware": build_budget_middleware(tool_limit_for(self.name)),
        }
        if self.skills:
            d["skills"] = list(self.skills)
        # 追加在通用预算之后：第 2 次起超限的调用被拦截并回一条错误 ToolMessage，模型仍可继续用其他工具并收尾汇报。
        if self.tool_limits:
            from langchain.agents.middleware import ToolCallLimitMiddleware

            d["middleware"] = [
                *d["middleware"],
                *(
                    ToolCallLimitMiddleware(tool_name=tool_name, run_limit=run_limit, exit_behavior="continue")
                    for tool_name, run_limit in self.tool_limits
                ),
            ]
        return d
