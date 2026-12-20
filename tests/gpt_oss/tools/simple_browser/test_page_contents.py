import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gpt_oss.tools.simple_browser import page_contents


def test_html_to_text_restores_escape_helpers_after_failure(monkeypatch) -> None:
    original_escape_md = page_contents.html2text.utils.escape_md
    original_escape_md_section = page_contents.html2text.utils.escape_md_section

    def fail_handle(self, html):
        raise RuntimeError("conversion failed")

    monkeypatch.setattr(page_contents.html2text.HTML2Text, "handle", fail_handle)

    with pytest.raises(RuntimeError, match="conversion failed"):
        page_contents.html_to_text("<p>test</p>")

    assert page_contents.html2text.utils.escape_md is original_escape_md
    assert page_contents.html2text.utils.escape_md_section is original_escape_md_section


@pytest.mark.parametrize("first_fails", [False, True])
def test_overlapping_conversions_restore_escape_helpers(monkeypatch, first_fails):
    utils = page_contents.html2text.utils
    originals = utils.escape_md, utils.escape_md_section
    entered = threading.Event()
    contended = threading.Event()
    lock = page_contents._HTML2TEXT_ESCAPE_LOCK

    # Hold the first conversion until the second actually tries to take the lock.
    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=5)

        def __exit__(self, *args):
            lock.release()

    def handle(self, html):
        if html == "first":
            entered.set()
            assert contended.wait(timeout=5)
        assert utils.escape_md is page_contents._escape_md
        assert utils.escape_md_section is page_contents._escape_md_section
        if html == "first" and first_fails:
            raise RuntimeError("first conversion failed")
        return html

    monkeypatch.setattr(page_contents, "_HTML2TEXT_ESCAPE_LOCK", ObservedLock())
    monkeypatch.setattr(page_contents.html2text.HTML2Text, "handle", handle)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(page_contents.html_to_text, "first")
        assert entered.wait(timeout=5)
        second = pool.submit(page_contents.html_to_text, "second")
        if first_fails:
            with pytest.raises(RuntimeError, match="first conversion failed"):
                first.result()
        else:
            assert first.result() == "first"
        assert second.result() == "second"

    assert utils.escape_md is originals[0]
    assert utils.escape_md_section is originals[1]
