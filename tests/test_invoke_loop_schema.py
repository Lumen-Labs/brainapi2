import unittest

from pydantic import BaseModel

from src.core.agents.core import invoke_loop


class _EntitiesOut(BaseModel):
    entities: list[str]


class _PhantomToolModel:
    def __init__(self):
        self.calls = 0

    def invoke(self, *_args, **_kwargs):
        self.calls += 1
        if self.calls > 20:
            raise AssertionError("schema-only invoke loop did not stop")
        return {"content": '{"tool_name": "phantom", "tool_input": {}}'}


class _SchemaAgent:
    tools = []
    output_schema = _EntitiesOut
    thinking = False
    _tools_bound = False
    system_prompt = "system"
    debug = False

    def __init__(self, model):
        self.model = model

    def _model_requires_thought_signatures(self):
        return False

    def _get_effective_output_schema(self):
        return _EntitiesOut


class SchemaOnlyInvokeLoopTests(unittest.TestCase):
    def test_phantom_tool_json_does_not_spin_when_tools_empty(self):
        model = _PhantomToolModel()
        result = invoke_loop.run_invoke_loop(
            _SchemaAgent(model),
            [{"role": "user", "content": "extract"}],
            {"metadata": {"agent": "scout_agent"}},
        )
        self.assertLessEqual(model.calls, 8)
        self.assertGreaterEqual(model.calls, 1)
        self.assertIn("messages", result)


if __name__ == "__main__":
    unittest.main()
