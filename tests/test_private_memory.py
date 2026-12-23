import os
import sys
import subprocess
from pathlib import Path

import pytest


_EXERCISE_MEMORY = """
import asyncio
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

from reachy_mini_conversation_app.config import config, get_hf_connection_selection, set_custom_profile
from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.memory import add_memory_fact
from reachy_mini_conversation_app.tools.core_tools import (
    ToolDependencies, dispatch_tool_call, get_tool_specs, initialize_tools,
)

instance = Path(sys.argv[1])
phase = sys.argv[2]
marker = 'Prefers the synthetic violet planet'
deps = ToolDependencies(MagicMock(), MagicMock(), instance_path=instance)


def new_session():
    handler = HuggingFaceRealtimeHandler(deps, instance_path=str(instance))
    return handler._get_session_config(get_tool_specs())


async def main():
    initialize_tools(instance_path=instance)
    if phase == 'public':
        assert get_hf_connection_selection().mode == 'deployed'
        assert marker not in new_session()['instructions']
        set_custom_profile('private_memory')
        initialize_tools(force=True)
        assert marker not in new_session()['instructions']
        assert all(tool['name'] not in {'remember', 'forget'} for tool in get_tool_specs())
        return

    set_custom_profile('default')
    assert config.REACHY_MINI_CUSTOM_PROFILE == 'private_memory'
    config.HF_REALTIME_CONNECTION_MODE = 'deployed'
    config.HF_REALTIME_WS_URL = 'ws://example.invalid:8765/v1/realtime'
    target = get_hf_connection_selection()
    assert target.mode == 'local' and target.direct_ws_url == 'ws://127.0.0.1:8765/v1/realtime'
    initialize_tools(force=True)
    assert {tool['name'] for tool in get_tool_specs()} == {
        'camera', 'head_tracking', 'go_to_sleep', 'remember', 'forget',
    }
    assert all('only when the user asks' in tool['description'] for tool in get_tool_specs()
               if tool['name'] in {'remember', 'forget'})
    assert 'error' in await dispatch_tool_call('public_lookup', '{}', deps)
    if phase == 'write':
        handler = HuggingFaceRealtimeHandler(deps, instance_path=str(instance))
        handler.client = MagicMock()
        connect = handler.client.realtime.connect
        connect.return_value.__aenter__.side_effect = ConnectionError('test transport')
        try:
            await handler._run_realtime_session_unlocked()
        except ConnectionError:
            pass
        assert connect.call_args.kwargs['websocket_connection_options'] == {
            'host': '127.0.0.1', 'port': 8765, 'proxy': None,
        }
        logging.basicConfig(level=logging.INFO)
        error = type('BackendError', (), {'message': marker, 'code': marker})()
        await handler._handle_realtime_error(error)
        stream = LocalStream(handler, MagicMock())
        stream._set_backend_connection_state('disconnected', ConnectionError(marker))
        assert stream._backend_connection_status()['backend_error'] == 'ConnectionError'
        assert marker not in new_session()['instructions']
        result = await dispatch_tool_call('remember', '{"fact": "' + marker + '"}', deps)
        assert result['saved'] == marker
        assert marker in new_session()['instructions']
        return

    assert marker in new_session()['instructions']
    result = await dispatch_tool_call('forget', '{"query": "violet planet"}', deps)
    assert result['removed'] == marker
    assert marker not in new_session()['instructions']
    for index in range(60):
        add_memory_fact(instance / 'private_memory', ('🐦' * 270) + str(index))
    assert len(new_session()['instructions'].encode('utf-8')) < 4600


asyncio.run(main())
"""


def _process_env(private_url: str = "", **settings: str) -> dict[str, str]:
    return {
        **os.environ,
        "REACHY_MINI_SKIP_DOTENV": "1",
        "REACHY_MINI_PRIVATE_MEMORY_URL": private_url,
        "REACHY_MINI_CUSTOM_PROFILE": "",
        "REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY": "",
        "REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY": "",
        "HF_REALTIME_CONNECTION_MODE": "deployed",
        **settings,
    }


def test_private_memory_survives_fresh_sessions_and_processes(tmp_path: Path) -> None:
    """Verify fresh sessions recall private facts while the public profile cannot read them."""
    tools_path = tmp_path / "tools"
    tools_path.mkdir()
    (tools_path / "public_lookup.py").write_text("raise AssertionError('loaded external tool')\n", encoding="utf-8")
    (tmp_path / "profile_toolsets.json").write_text(
        '{"version":1,"profiles":{"private_memory":["public_lookup"]}}', encoding="utf-8"
    )
    for phase in ("write", "public", "recall"):
        url = "" if phase == "public" else "ws://127.0.0.1:8765/v1/realtime"
        env = _process_env(url, REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY=str(tools_path), AUTOLOAD_EXTERNAL_TOOLS="1")
        result = subprocess.run(
            [sys.executable, "-c", _EXERCISE_MEMORY, str(tmp_path), phase],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "synthetic violet planet" not in result.stderr
    assert (tmp_path / "private_memory").stat().st_mode & 0o777 == 0o700
    assert not (tmp_path / "memory.v1.json").exists()


@pytest.mark.parametrize("url", ["wss://cloud.invalid:8765/v1/realtime", "ws://127.0.0.1:8765/v1?token=secret"])
def test_private_memory_rejects_unapproved_transport(url: str) -> None:
    """Reject remote and credential-bearing endpoints before the app can start a session."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from reachy_mini_conversation_app.config import get_hf_connection_selection; get_hf_connection_selection()",
        ],
        env=_process_env(url),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "requires a direct, unproxied loopback websocket" in result.stderr
