from pathlib import Path
import queue
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plc_tcp import SiemensTcpServer


class TcpServerTests(unittest.TestCase):
    def setUp(self):
        self.events = queue.Queue()
        self.server = SiemensTcpServer(lambda kind, data: self.events.put((kind, data)))
        self.server.start(0, "127.0.0.1")
        self.wait_event("listening")
        self.client = socket.create_connection(("127.0.0.1", self.server.port), timeout=2)
        self.session, _ = self.wait_event("connected")

    def tearDown(self):
        self.client.close()
        self.server.stop()
        self.assertFalse(self.server.thread.is_alive())

    def wait_event(self, expected):
        while True:
            kind, data = self.events.get(timeout=3)
            if kind == expected:
                return data

    def test_each_request_byte_is_reported(self):
        # TCP 可以合并多个 send；接收端按字节处理，因此两个 1 是两个请求。
        self.client.sendall(b"\x01")
        self.client.sendall(b"\x01\x01")
        for _ in range(3):
            self.assertEqual(self.wait_event("message"), (self.session, "TRIG"))

    def test_server_returns_one_result_byte(self):
        self.assertTrue(self.server.send_result(1, self.session))
        self.assertEqual(self.client.recv(1), b"\x01")
        self.assertTrue(self.server.send_result(2, self.session))
        self.assertEqual(self.client.recv(1), b"\x02")

    def test_unexpected_request_byte_is_reported(self):
        self.client.sendall(b"\x03")
        self.assertEqual(self.wait_event("invalid"), (self.session, 0x03))

    def test_stale_connection_cannot_receive_reply(self):
        self.client.close()
        self.wait_event("disconnected")
        self.client = socket.create_connection(("127.0.0.1", self.server.port), timeout=2)
        new_session, _ = self.wait_event("connected")
        self.assertNotEqual(new_session, self.session)
        self.assertFalse(self.server.send_result(1, self.session))
        self.assertTrue(self.server.send_result(2, new_session))
        self.assertEqual(self.client.recv(1), b"\x02")

    def test_only_result_codes_can_be_sent(self):
        for value in (0, 3, "1", "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.server.send_result(value)


if __name__ == "__main__":
    unittest.main()
