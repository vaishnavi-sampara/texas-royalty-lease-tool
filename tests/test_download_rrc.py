import urllib.parse

import pytest

from pipeline import download_rrc

HTML = """
<form id="fileList" method="post">
  <input type="hidden" name="javax.faces.ViewState" value="abc123" />
</form>
<script>addSubmitParam('fileList',{'fileTable:0:fileLink':'fileTable:0:fileLink'})</script>
"""


def test_build_download_request_uses_viewstate_and_link_id():
    request = download_rrc.build_download_request(HTML)
    fields = urllib.parse.parse_qs(request.data.decode())
    assert fields["javax.faces.ViewState"] == ["abc123"]
    assert fields["fileTable:0:fileLink"] == ["fileTable:0:fileLink"]


def test_build_download_request_fails_when_page_layout_changes():
    with pytest.raises(ValueError, match="layout"):
        download_rrc.build_download_request("<html>nothing here</html>")


def test_check_zip_start():
    download_rrc.check_zip_start(b"PK\x03\x04")
    with pytest.raises(ValueError, match="not a zip"):
        download_rrc.check_zip_start(b"<htm")


def test_check_size():
    download_rrc.check_size(100, "100")
    with pytest.raises(ValueError, match="said"):
        download_rrc.check_size(99, "100")
    with pytest.raises(ValueError, match="Content-Length"):
        download_rrc.check_size(100, None)