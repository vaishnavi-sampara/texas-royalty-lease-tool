"""Download the RRC Production Data Query dump (PDQ_DSV.zip) with a script.

RRC shares the dump through a GoAnywhere MFT page, not a direct file link. This
loads the page, sends the same request the download link does, and saves the
zip. It checks that the file starts with the zip header and that the number of
bytes saved equals the Content-Length the server sent, and stops with an error
if either is wrong. Based on mft_probe.py from task 15.

The share link comes from RRC's data sets page and may change, and the request
depends on the page layout, so a failure here usually means RRC changed it.
"""

from __future__ import annotations

import argparse
import http.cookiejar
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SHARE_URL = "https://mft.rrc.texas.gov/link/1f5ddb8d-329a-4459-b7f8-177b4f5ee60d"
DOWNLOAD_URL = "https://mft.rrc.texas.gov/webclient/godrive/PublicGoDrive.xhtml"
USER_AGENT = "Mozilla/5.0 (compatible; data-refresh-check)"
ZIP_START = b"PK\x03\x04"  # every zip file starts with these 4 bytes
CHUNK_SIZE = 1024 * 1024
DEFAULT_OUTPUT_PATH = Path("data/raw/PDQ_DSV.zip")


def open_share_page() -> tuple[urllib.request.OpenerDirector, str]:
    """Load the share page. The download only works with this session's cookie."""
    cookies = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookies))
    opener.addheaders = [("User-Agent", USER_AGENT)]
    html = opener.open(SHARE_URL, timeout=30).read().decode("utf-8", "replace")
    return opener, html


def listed_file(html: str) -> str:
    """The file's date and size as listed on the page (tags removed first)."""
    page_text = re.sub(r"<[^>]+>", " ", html)
    match = re.search(
        r"PDQ_DSV\.zip.{0,200}?(\d+/\d+/\d+ [\d:]+ [AP]M).{0,80}?([\d.]+ GB)", page_text, re.S
    )
    return f"{match.group(1)}, {match.group(2)}" if match else "not found"


def build_download_request(html: str) -> urllib.request.Request:
    """Build the request the file link sends: the form's ViewState plus the link's id."""
    form = re.search(r'<form id="fileList".*?</form>', html, re.S)
    view_state = form and re.search(r'name="javax\.faces\.ViewState"[^>]*value="([^"]+)"', form.group(0))
    link = re.search(r"addSubmitParam\('fileList',\{'(fileTable:0:[^']+)'", html)
    if not (form and view_state and link):
        raise ValueError("Could not find the file link on the RRC page; the page layout may have changed")
    link_id = link.group(1)
    form_data = urllib.parse.urlencode(
        {
            "fileList": "fileList",
            "fileList_SUBMIT": "1",
            "javax.faces.ViewState": view_state.group(1),
            link_id: link_id,
        }
    ).encode()
    return urllib.request.Request(
        DOWNLOAD_URL,
        data=form_data,
        headers={"Content-Type": "application/x-www-form-urlencoded", "Referer": SHARE_URL},
    )


def check_zip_start(first_bytes: bytes) -> None:
    if first_bytes != ZIP_START:
        raise ValueError("The download is not a zip file (wrong first bytes)")


def check_size(bytes_written: int, content_length: str | None) -> None:
    if content_length is None or not content_length.isdigit():
        raise ValueError("RRC did not send a Content-Length, so the size can't be checked")
    expected = int(content_length)
    if bytes_written != expected:
        raise ValueError(f"Downloaded {bytes_written:,} bytes but RRC said {expected:,}")


def download(dest: Path) -> int:
    """Save the zip to dest and return the number of bytes. A bad file is deleted."""
    opener, html = open_share_page()
    print("Listed on the RRC page:", listed_file(html))
    request = build_download_request(html)
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with opener.open(request, timeout=120) as response:
            content_length = response.headers.get("Content-Length")
            first_bytes = response.read(4)
            check_zip_start(first_bytes)
            with open(dest, "wb") as f:
                f.write(first_bytes)
                written = len(first_bytes)
                while chunk := response.read(CHUNK_SIZE):
                    f.write(chunk)
                    written += len(chunk)
        check_size(written, content_length)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the RRC PDQ dump (PDQ_DSV.zip).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    try:
        size = download(args.output)
    except (ValueError, urllib.error.URLError, OSError) as error:
        raise SystemExit(str(error)) from None
    print(f"Saved {size:,} bytes to {args.output}")


if __name__ == "__main__":
    main()