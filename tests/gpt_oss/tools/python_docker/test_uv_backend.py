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


def test_uv_backend_survives_non_utf8_stderr_on_success():
    output = call_python_script_with_uv(
        'import sys\nprint("to stdout")\nsys.stderr.buffer.write("caf\\xe9".encode("cp1252"))\n'
    )

    assert "to stdout" in output


def test_uv_backend_survives_non_utf8_stdout_on_failure():
    output = call_python_script_with_uv(
        'import sys\nsys.stdout.buffer.write("caf\\xe9".encode("cp1252"))\nsys.stdout.flush()\nraise ValueError("boom")\n'
    )

    assert "ValueError: boom" in output
