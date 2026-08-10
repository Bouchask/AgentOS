"""Session attachment storage tests."""

import base64

import pytest

from services.attachments import SessionAttachmentStore


@pytest.mark.asyncio
async def test_latest_pdf_is_private_to_its_session_and_gmail_compatible(tmp_path):
    source = tmp_path / "candidate.pdf"
    source.write_bytes(b"%PDF-1.7 resume")
    store = SessionAttachmentStore(tmp_path / "attachments")

    await store.save_pdf("tenant-a:session-1", source, "candidate-resume.pdf")

    attachment = await store.latest_pdf("tenant-a:session-1")
    assert attachment is not None
    assert attachment["filename"] == "candidate-resume.pdf"
    assert base64.b64decode(attachment["content_base64"]) == b"%PDF-1.7 resume"
    assert await store.latest_pdf("tenant-b:session-1") is None
