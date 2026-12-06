import shutil

import pytest

from gpt_oss.tools.python_docker.docker_tool import call_python_script_with_uv

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")


def test_uv_backend_keeps_stdout_when_script_raises():
    output = call_python_script_with_uv(
        'print("partial result")\nraise ValueError("boom")\n'
    )

    assert "partial result" in output
    assert "ValueError: boom" in output


def test_uv_backend_returns_stderr_of_successful_script():
    output = call_python_script_with_uv(
        'import sys\nprint("to stdout")\nprint("to stderr", file=sys.stderr)\n'
    )

    assert "to stdout" in output
    assert "to stderr" in output
