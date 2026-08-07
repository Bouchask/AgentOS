"""
Integration tests for LLMManager.

Run:

    python tests/test_llm_manager.py

Requirements:

- Ollama must be running.
- qwen2.5:3b must be installed.
- qwen2.5-coder:3b must be installed.
- oroboroslabs/claude-fable-5Q must be installed.
"""
import pytest
import pytest_asyncio
from agents.llm_manager import LLMManager

@pytest_asyncio.fixture
async def manager():
    manager = LLMManager()
    if not await manager.health_check():
        await manager.shutdown()
        pytest.skip("Ollama is not running or is unreachable")
    yield manager
    await manager.shutdown()
import asyncio
import traceback

from agents.llm_manager import LLMManager


async def separator(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

@pytest.mark.asyncio
async def test_health(manager: LLMManager):
    await separator("Health Check")

    ok = await manager.health_check()

    print("Health:", ok)

    assert ok is True

@pytest.mark.asyncio
async def test_models(manager: LLMManager):
    
    await separator("Registered Models")

    models = manager.list_models()

    print(models)

    assert len(models) > 0

@pytest.mark.asyncio
async def test_generate(manager: LLMManager):
    await separator("Generate")

    response = await manager.generate(
        prompt="Say Hello in one sentence."
    )

    print(response)

    assert response.success
    assert len(response.content) > 0

@pytest.mark.asyncio
async def test_chat(manager: LLMManager):
    await separator("Chat")

    response = await manager.chat(
        user_prompt="Who are you?"
    )

    print(response.content)

    assert response.success

@pytest.mark.asyncio
async def test_json(manager: LLMManager):
    await separator("JSON Mode")

    response = await manager.chat_json(
        user_prompt="Return JSON with name and age.",
        system_prompt="""
Return ONLY JSON.

{
    "name":"",
    "age":0
}
"""
    )

    print(response.content)

    assert response.success

@pytest.mark.asyncio
async def test_switch(manager: LLMManager):
    await separator("Switch Model")

    manager.switch_model("qwen2.5-coder:3b")

    response = await manager.chat(
        user_prompt="Write Python function fibonacci."
    )

    print(response.content)

    assert response.success

@pytest.mark.asyncio
async def test_stream(manager: LLMManager):
    await separator("Streaming")

    async for chunk in manager.stream(
        user_prompt="Count from 1 to 10."
    ):
        print(chunk, end="", flush=True)

    print()

@pytest.mark.asyncio
async def test_benchmark(manager: LLMManager):
    await separator("Benchmark")

    result = await manager.benchmark(runs=3)

    print(result)

@pytest.mark.asyncio
async def run_all():

    manager = LLMManager()

    try:

        await test_health(manager)

        await test_models(manager)

        await test_generate(manager)

        await test_chat(manager)

        await test_json(manager)

        await test_switch(manager)

        await test_stream(manager)

        await test_benchmark(manager)

        print("\n")
        print("=" * 70)
        print("ALL TESTS PASSED")
        print("=" * 70)

    except Exception:

        traceback.print_exc()

    finally:

        await manager.shutdown()


if __name__ == "__main__":
    asyncio.run(run_all())
