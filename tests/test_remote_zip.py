import io
import urllib.request
import zipfile
from email.message import Message

import pytest

from drawing_photos import remote_zip


class Reply(io.BytesIO):
    status = 206

    def __init__(self, data: bytes, headers: Message) -> None:
        super().__init__(data)
        self.headers = headers


def test_files_are_read_through_a_server_that_sometimes_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.txt", "hello")
    whole, calls = buffer.getvalue(), []

    def urlopen(request: urllib.request.Request, timeout: int) -> Reply:
        calls.append(request)
        if len(calls) % 2:  # every first attempt fails
            raise TimeoutError("The read operation timed out")
        first, last = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        headers = Message()
        headers["Content-Range"] = f"bytes {first}-{last}/{len(whole)}"
        return Reply(whole[first : last + 1], headers)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(remote_zip, "PAUSES", (0, 0))
    assert remote_zip.open_remote_zip("http://test").read("a.txt") == b"hello"
