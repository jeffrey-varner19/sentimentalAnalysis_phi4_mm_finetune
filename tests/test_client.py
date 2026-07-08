"""
Tests for the API client.

We MOCK the network call so these run offline, with no GPU server needed.
The point isn't to test Phi-4 - it's to test that OUR code builds the
right payload and reads the reply out of the right key.
"""
from unittest.mock import patch, MagicMock

from src.client import ask


@patch("src.client.requests.post")
def test_ask_sends_prompt_and_reads_response(mock_post):
    # Arrange: fake what the proxy would return.
    fake = MagicMock()
    fake.json.return_value = {"response": "positive"}
    fake.raise_for_status.return_value = None
    mock_post.return_value = fake

    # Act
    result = ask("This is great!")

    # Assert: we read text out of the "response" key...
    assert result == "positive"
    # ...and we sent a flat "prompt" field, not a messages list.
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["prompt"] == "This is great!"
    assert "messages" not in sent_payload
