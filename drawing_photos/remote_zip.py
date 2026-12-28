"""Read single files out of a zip on a web server, without downloading the whole zip.

A zip keeps its table of contents at the end. Python's zipfile only needs an object that
can seek and read, so we give it one that turns every read into an HTTP range request.
"""

import io
import time
import urllib.request
import zipfile
from email.message import Message
from http.client import HTTPException

URL = "https://zenodo.org/api/records/14803338/files/PID2Graph.zip/content"
BUFFER_BYTES = 4 * 1024 * 1024  # one request fetches this much, so small reads stay cheap
PAUSES = (5, 15, 30, 60, 120)  # seconds between attempts


class HttpRangeFile(io.RawIOBase):
    """A read-only file whose bytes live on a web server."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.position = 0
        _, headers = self._fetch(0, 0)
        # Content-Range looks like "bytes 0-0/9303633645"
        self.size = int(headers["Content-Range"].split("/")[1])

    def _fetch(self, first: int, last: int) -> tuple[bytes, Message]:
        """These bytes and the reply's headers. A busy server gets five more chances."""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        for pause in (*PAUSES, None):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:  # 200 means it is sending the whole file
                        raise ValueError(f"server ignored the range (status {response.status})")
                    return response.read(), response.headers
            except (OSError, HTTPException) as error:  # timeouts, dropped lines, 429 and 5xx
                if pause is None:
                    raise
                print(f"{error!r}, trying again in {pause} s", flush=True)
                time.sleep(pause)
        raise AssertionError("not reached")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        last = min(self.position + len(buffer), self.size) - 1
        if last < self.position:
            return 0
        data, _ = self._fetch(self.position, last)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def open_remote_zip(url: str = URL) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), BUFFER_BYTES))
