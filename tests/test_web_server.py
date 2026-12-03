"""
Tests for Bonsai Web Server & OpenAI-Compatible API Endpoints.
"""

import json
from unittest.mock import MagicMock
from io import BytesIO
from bonsai.web_server import BonsaiServer, create_handler_class


def test_server_init(tmp_path):
    server = BonsaiServer(target_path=str(tmp_path), host="127.0.0.1", port=8000)
    assert server.port == 8000
    assert server.host == "127.0.0.1"
    assert server.model is None


def test_server_generate_mocked(tmp_path):
    server = BonsaiServer(target_path=str(tmp_path))
    server.model = MagicMock()
    server.tokenizer = MagicMock()
    server.device = "cpu"

    # Mock tokenizer apply_chat_template & return
    server.tokenizer.apply_chat_template.return_value = "System: Test\nUser: Hello\nAssistant:"
    
    mock_input_ids = MagicMock()
    mock_input_ids.shape = [1, 5]
    mock_inputs = {"input_ids": mock_input_ids}
    server.tokenizer.return_value = mock_inputs

    # Mock model generate
    mock_gen = MagicMock()
    mock_gen.__getitem__.return_value = MagicMock()
    mock_out = [MagicMock()]
    server.model.generate.return_value = mock_out

    # Mock tokenizer decode
    server.tokenizer.decode.return_value = '{"response": "cultivated answer"}'

    result = server.generate([{"role": "user", "content": "Hello"}])

    assert "response" in result
    assert "latency_ms" in result
    assert "tokens_sec" in result
    assert result["response"] == '{"response": "cultivated answer"}'


def test_handler_endpoints(tmp_path):
    server = BonsaiServer(target_path=str(tmp_path))
    server.device = "cpu"
    server.model_identifier = "test-bonsai"
    server.generate = MagicMock(return_value={
        "response": "Hello from Bonsai!",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "latency_ms": 25.0,
        "tokens_sec": 200.0,
        "vram_mb": 0.0
    })

    handler_cls = create_handler_class(server)

    # 1. Test GET /health
    req = MagicMock()
    req.makefile.return_value = BytesIO(b"")
    handler = handler_cls(req, ("127.0.0.1", 12345), MagicMock())
    handler.path = "/health"
    handler.wfile = BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler.do_GET()
    handler.send_response.assert_called_with(200)
    response_body = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert response_body["status"] == "ready"
    assert response_body["model"] == "test-bonsai"

    # 2. Test GET /v1/models
    handler.path = "/v1/models"
    handler.wfile = BytesIO()
    handler.do_GET()
    handler.send_response.assert_called_with(200)
    models_body = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert models_body["object"] == "list"
    assert models_body["data"][0]["id"] == "bonsai-micro-ai"

    # 3. Test POST /v1/chat/completions
    handler.path = "/v1/chat/completions"
    handler.wfile = BytesIO()
    payload = json.dumps({
        "model": "bonsai-micro-ai",
        "messages": [{"role": "user", "content": "Summarize status"}],
        "temperature": 0.1
    }).encode("utf-8")
    handler.headers = {"Content-Length": str(len(payload))}
    handler.rfile = BytesIO(payload)

    handler.do_POST()
    handler.send_response.assert_called_with(200)
    chat_resp = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert chat_resp["object"] == "chat.completion"
    assert chat_resp["choices"][0]["message"]["content"] == "Hello from Bonsai!"
    assert chat_resp["usage"]["total_tokens"] == 15
    assert "bonsai_telemetry" in chat_resp


def test_handler_streaming_and_embeddings(tmp_path):
    server = BonsaiServer(target_path=str(tmp_path))
    server.device = "cpu"
    server.model_identifier = "test-bonsai"
    server.generate_stream = MagicMock(return_value=iter(["Hello", " ", "world", "!"]))
    server.get_embeddings = MagicMock(return_value={
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "test-bonsai",
        "usage": {"prompt_tokens": 3, "total_tokens": 3}
    })

    handler_cls = create_handler_class(server)

    # 1. Test OPTIONS Preflight
    req = MagicMock()
    req.makefile.return_value = BytesIO(b"")
    handler = handler_cls(req, ("127.0.0.1", 12345), MagicMock())
    handler.wfile = BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler.do_OPTIONS()
    handler.send_response.assert_called_with(204)
    handler.send_header.assert_any_call("Access-Control-Allow-Origin", "*")

    # 2. Test POST /v1/chat/completions with stream=True
    handler.path = "/v1/chat/completions"
    handler.wfile = BytesIO()
    payload = json.dumps({
        "model": "bonsai-micro-ai",
        "messages": [{"role": "user", "content": "Stream response"}],
        "stream": True
    }).encode("utf-8")
    handler.headers = {"Content-Length": str(len(payload))}
    handler.rfile = BytesIO(payload)

    handler.do_POST()
    raw_output = handler.wfile.getvalue().decode("utf-8")
    assert "data: " in raw_output
    assert "data: [DONE]" in raw_output
    assert "chat.completion.chunk" in raw_output

    # 3. Test POST /v1/embeddings
    handler.path = "/v1/embeddings"
    handler.wfile = BytesIO()
    emb_payload = json.dumps({"input": "Bonsai micro-model vector"}).encode("utf-8")
    handler.headers = {"Content-Length": str(len(emb_payload))}
    handler.rfile = BytesIO(emb_payload)

    handler.do_POST()
    emb_resp = json.loads(handler.wfile.getvalue().decode("utf-8"))
    assert emb_resp["object"] == "list"
    assert emb_resp["data"][0]["embedding"] == [0.1, 0.2, 0.3]

    # 4. Test Payload Too Large (413)
    handler.path = "/v1/chat/completions"
    handler.wfile = BytesIO()
    handler.headers = {"Content-Length": str(20 * 1024 * 1024)}  # 20 MB
    handler.rfile = BytesIO(b"")

    handler.do_POST()
    handler.send_response.assert_called_with(413)

    # 5. Test Malformed JSON (400)
    handler.path = "/v1/chat/completions"
    handler.wfile = BytesIO()
    bad_json = b"{\"unclosed: json"
    handler.headers = {"Content-Length": str(len(bad_json))}
    handler.rfile = BytesIO(bad_json)

    handler.do_POST()
    handler.send_response.assert_called_with(400)

    # 6. Test Missing Messages and Prompt (400)
    handler.path = "/v1/chat/completions"
    handler.wfile = BytesIO()
    empty_payload = json.dumps({}).encode("utf-8")
    handler.headers = {"Content-Length": str(len(empty_payload))}
    handler.rfile = BytesIO(empty_payload)

    handler.do_POST()
    handler.send_response.assert_called_with(400)

    # 7. Test Invalid Content-Length (400)
    handler.path = "/v1/chat/completions"
    handler.wfile = BytesIO()
    handler.headers = {"Content-Length": "invalid"}
    handler.rfile = BytesIO(b"")
    handler.do_POST()
    handler.send_response.assert_called_with(400)

    handler.wfile = BytesIO()
    handler.headers = {"Content-Length": "-5"}
    handler.rfile = BytesIO(b"")
    handler.do_POST()
    handler.send_response.assert_called_with(400)

    # 8. Test Invalid messages / max_tokens payload (400)
    handler.wfile = BytesIO()
    bad_msgs = json.dumps({"messages": "not-a-list"}).encode("utf-8")
    handler.headers = {"Content-Length": str(len(bad_msgs))}
    handler.rfile = BytesIO(bad_msgs)
    handler.do_POST()
    handler.send_response.assert_called_with(400)

    handler.wfile = BytesIO()
    bad_max = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": "abc"}).encode("utf-8")
    handler.headers = {"Content-Length": str(len(bad_max))}
    handler.rfile = BytesIO(bad_max)
    handler.do_POST()
    handler.send_response.assert_called_with(400)


def test_html_template_escapes_and_code_regex():
    from bonsai.web_server import HTML_TEMPLATE

    assert "function escapeHtml(" in HTML_TEMPLATE
    assert r"([\s\S]*?)" in HTML_TEMPLATE
    assert r"([\\s\\S]*?)" not in HTML_TEMPLATE


def test_generate_stream_does_not_hang_on_error(tmp_path):
    server = BonsaiServer(target_path=str(tmp_path))
    server.model = MagicMock()
    server.tokenizer = MagicMock()
    server.device = "cpu"
    server.tokenizer.apply_chat_template.return_value = "prompt"
    mock_input_ids = MagicMock()
    mock_input_ids.shape = [1, 3]
    server.tokenizer.return_value = {"input_ids": mock_input_ids}
    server.tokenizer.eos_token_id = 2

    # First call (streaming) raises inside model.generate; fallback generate() succeeds
    server.model.generate.side_effect = [RuntimeError("boom"), [MagicMock()]]
    server.tokenizer.decode.return_value = "fallback response"

    chunks = list(server.generate_stream([{"role": "user", "content": "hi"}]))
    assert chunks == ["fallback response"]


