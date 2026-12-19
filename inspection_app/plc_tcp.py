import socket
import threading


# PLC 每次发原始 BYTE 16#01，程序回一个原始 BYTE：
# 16#01 表示 GO，16#02 表示 NG/未通过。不是 ASCII 字符 "1"/"2"。
class SiemensTcpServer:
    def __init__(self, on_event):
        self.on_event = on_event
        self.running = threading.Event()
        self.thread = None
        self.server_socket = None
        self.client_socket = None
        self.send_lock = threading.Lock()
        self.port = None
        self.session = 0

    def start(self, port=2000, host="0.0.0.0"):
        if self.running.is_set() or self.thread and self.thread.is_alive():
            raise RuntimeError("TCP监听已启动")
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # 先在界面线程绑定端口，端口占用时可以立即提示。
            server.bind((host, port))
            server.listen(1)
            server.settimeout(0.2)
        except OSError:
            server.close()
            raise
        self.server_socket = server
        self.port = server.getsockname()[1]
        self.running.set()
        self.thread = threading.Thread(target=self._run, args=(server,), daemon=True)
        self.thread.start()

    def stop(self):
        # 关闭套接字打断 accept/recv，并等待后台线程清理。
        self.running.clear()
        for connection in (self.client_socket, self.server_socket):
            if connection:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    connection.close()
                except OSError:
                    pass
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=1)

    def send_result(self, value, session=None):
        if value not in (1, 2):
            raise ValueError("TCP检测结果只能发送 BYTE 1 或 2")
        try:
            with self.send_lock:
                connection = self.client_socket
                if (not connection or not self.running.is_set()
                        or session is not None and session != self.session):
                    return False
                # 发送原始 BYTE，不做 ASCII 编码，也不附加换行。
                connection.sendall(bytes((value,)))
            return True
        except OSError as exc:
            self.on_event("error", f"TCP发送失败：{exc}")
            return False

    def _run(self, server):
        try:
            self.on_event("listening", self.port)
            # 网络线程只收发字节并投递事件，不操作 Tk 或相机状态。
            while self.running.is_set():
                try:
                    client, address = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with self.send_lock:
                    self.session += 1
                    session = self.session
                    self.client_socket = client
                client.settimeout(0.2)
                self.on_event("connected", (session, address))
                try:
                    self._receive(client, session)
                finally:
                    with self.send_lock:
                        self.client_socket = None
                    client.close()
                    self.on_event("disconnected", session)
        except OSError as exc:
            if self.running.is_set():
                self.on_event("error", f"TCP监听失败：{exc}")
        finally:
            self.running.clear()
            self.client_socket = None
            server.close()
            self.server_socket = None
            self.on_event("stopped", None)

    def _receive(self, client, session):
        while self.running.is_set():
            try:
                chunk = client.recv(256)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            # TCP 可能合并多次发送；每个字节 16#01 都代表一个独立请求。
            for value in chunk:
                if value == 0x01:
                    self.on_event("message", (session, "TRIG"))
                else:
                    self.on_event("invalid", (session, value))
