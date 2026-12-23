"""Real TCP restart checks, using a tiny HTTP child instead of loading FAISS."""

import errno
import socket
import sys
import textwrap

import pytest

from opd.training import services


HTTP_SERVER = textwrap.dedent('''\
    import json
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert request['query']
            data = json.dumps({'faiss_device': 'gpu', 'result': [[
                {'document': {'contents': 'Test retrieval document'}}]]}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    HTTPServer.allow_reuse_address = True
    HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
''')


def closed_server_port():
    """Actively close an accepted connection, leaving TIME_WAIT on the server."""
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        listener.listen(1)
        listener.settimeout(2)
        with socket.create_connection(('127.0.0.1', port), timeout=2) as client:
            accepted, _ = listener.accept()
            with accepted:
                accepted.settimeout(2)
                accepted.shutdown(socket.SHUT_WR)
                assert client.recv(1) == b''
                client.shutdown(socket.SHUT_WR)
                assert accepted.recv(1) == b''
    return port


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux TCP TIME_WAIT semantics')
def test_retriever_starts_in_time_wait_and_can_restart(monkeypatch, tmp_path):
    port = closed_server_port()
    # Reproduce the old preflight failure with no live server present.
    with socket.socket() as old_probe, pytest.raises(OSError) as error:
        old_probe.bind(('127.0.0.1', port))
    assert error.value.errno == errno.EADDRINUSE

    monkeypatch.setattr(services, 'retriever_command',
                        lambda *args, **kwargs: [sys.executable, '-u', '-c', HTTP_SERVER, str(port)])
    url = f'http://127.0.0.1:{port}/retrieve'
    pids = []
    for name in ('pretrained', 'teacher'):
        service = services.RetrieverService(tmp_path / name, url, timeout=10)
        try:
            assert service.start() is service
            pids.append(service.process.pid)
            assert service.process.poll() is None
            assert services.check_retriever(url, timeout=2)['faiss_device'] == 'gpu'
        finally:
            service.close()
        assert service.process.poll() is not None
        assert service.stream.closed
    assert pids[0] != pids[1]


@pytest.mark.parametrize('host', ['127.0.0.1', '0.0.0.0'])
def test_real_unhealthy_listener_is_not_replaced(monkeypatch, tmp_path, host):
    def unavailable(*args, **kwargs):
        raise RuntimeError('Not a healthy retriever')

    monkeypatch.setattr(services, 'check_retriever', unavailable)
    monkeypatch.setattr(services.subprocess, 'Popen',
                        lambda *args, **kwargs: pytest.fail('Must not launch over an existing listener'))
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, 0))
        listener.listen(1)
        listener.settimeout(2)
        port = listener.getsockname()[1]
        service = services.RetrieverService(tmp_path, f'http://127.0.0.1:{port}/retrieve')
        with pytest.raises(RuntimeError, match='occupied but unhealthy'):
            service.start()
        assert service.process is None
        assert not (tmp_path / 'logs').exists()
        # The pre-existing listener is still usable after the rejected launch.
        with socket.create_connection(('127.0.0.1', port), timeout=2):
            accepted, _ = listener.accept()
            accepted.close()
