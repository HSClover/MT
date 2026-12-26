import logging
import queue
import socket
import threading
import traceback
import tkinter as tk
from tkinter import ttk

import uvicorn


class QueueLogHandler(logging.Handler):
    def __init__(self, messages: queue.Queue[str]) -> None:
        super().__init__()
        self.messages = messages
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.put(self.format(record))


class ServerControlWindow:
    def __init__(self, host: str, port: int) -> None:
        self.root = tk.Tk()
        self.root.title("MT 수어 번역 서버")
        self.root.geometry("760x620")
        self.root.minsize(620, 500)

        self.host_var = tk.StringVar(value=host)
        self.port_var = tk.StringVar(value=str(port))
        self.status_var = tk.StringVar()
        self.address_var = tk.StringVar()

        self._messages: queue.Queue[str] = queue.Queue()
        self._server: uvicorn.Server | None = None
        self._server_thread: threading.Thread | None = None
        self._closing = False
        self._log_handler = QueueLogHandler(self._messages)
        self._attached_loggers: list[tuple[logging.Logger, int]] = []
        self._local_ips: list[str] = []

        self._build_ui()
        self._set_status("stopped")
        self.refresh_local_ips()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll)

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(4, weight=1)

        header = ttk.Frame(container)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.columnconfigure(0, weight=1)
        ttk.Label(
            header,
            text="수어 번역 서버",
            font=("Segoe UI", 18, "bold"),
        ).grid(row=0, column=0, sticky="w")
        self.status_label = tk.Label(
            header,
            textvariable=self.status_var,
            font=("Segoe UI", 11, "bold"),
        )
        self.status_label.grid(row=0, column=1, sticky="e")

        settings = ttk.LabelFrame(container, text="서버 설정", padding=10)
        settings.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text="바인딩 주소").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self.host_entry = ttk.Entry(settings, textvariable=self.host_var)
        self.host_entry.grid(row=0, column=1, sticky="ew", pady=4)
        ttk.Label(settings, text="포트").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        self.port_entry = ttk.Entry(settings, textvariable=self.port_var, width=12)
        self.port_entry.grid(row=1, column=1, sticky="w", pady=4)

        controls = ttk.Frame(container)
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.start_button = ttk.Button(controls, text="서버 시작", command=self.start_server)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            controls,
            text="서버 중지",
            command=self.stop_server,
            state="disabled",
        )
        self.stop_button.pack(side="left", padx=(8, 0))

        address_frame = ttk.LabelFrame(container, text="Android 앱 연결 정보", padding=10)
        address_frame.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        address_frame.columnconfigure(0, weight=1)
        ttk.Label(
            address_frame,
            text="휴대폰에는 0.0.0.0 대신 아래 PC의 로컬 IP와 포트를 입력하세요.",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ttk.Label(address_frame, textvariable=self.address_var).grid(row=1, column=0, sticky="w")
        ttk.Button(address_frame, text="IP 새로고침", command=self.refresh_local_ips).grid(
            row=1, column=1, padx=(8, 0)
        )
        ttk.Button(address_frame, text="첫 IP 복사", command=self.copy_first_ip).grid(
            row=2, column=1, sticky="e", padx=(8, 0), pady=(6, 0)
        )

        log_frame = ttk.LabelFrame(container, text="서버 로그", padding=8)
        log_frame.grid(row=4, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=14, wrap="word", state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)
        ttk.Button(log_frame, text="로그 지우기", command=self.clear_logs).grid(
            row=1, column=0, sticky="e", pady=(6, 0)
        )

    def _set_status(self, state: str) -> None:
        labels = {
            "stopped": ("서버 꺼짐", "#b91c1c"),
            "starting": ("서버 시작 중", "#b45309"),
            "running": ("서버 켜짐", "#15803d"),
            "stopping": ("서버 종료 중", "#b45309"),
        }
        text, color = labels[state]
        self.status_var.set(text)
        self.status_label.configure(fg=color)

    def _append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > 1000:
            self.log_text.delete("1.0", f"{line_count - 1000}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _attach_log_handler(self) -> None:
        for name in ("uvicorn.error", "uvicorn.access"):
            logger = logging.getLogger(name)
            self._attached_loggers.append((logger, logger.level))
            logger.setLevel(logging.INFO)
            logger.addHandler(self._log_handler)

    def _detach_log_handler(self) -> None:
        for logger, old_level in self._attached_loggers:
            logger.removeHandler(self._log_handler)
            logger.setLevel(old_level)
        self._attached_loggers.clear()

    def _serve(self, server: uvicorn.Server) -> None:
        try:
            server.run()
        except Exception:
            self._messages.put("ERROR Server stopped unexpectedly:\n" + traceback.format_exc())
        finally:
            self._messages.put("INFO Server process stopped.")

    def start_server(self) -> None:
        if self._server_thread is not None and self._server_thread.is_alive():
            return

        host = self.host_var.get().strip()
        if not host:
            self._append_log("ERROR Enter a binding address.")
            return

        try:
            port = int(self.port_var.get())
        except ValueError:
            self._append_log("ERROR Port must be a number from 1 to 65535.")
            return
        if not 1 <= port <= 65535:
            self._append_log("ERROR Port must be a number from 1 to 65535.")
            return

        self._attach_log_handler()
        server = uvicorn.Server(
            uvicorn.Config(
                "src.app:app",
                host=host,
                port=port,
                log_level="info",
                log_config=None,
            )
        )
        self._server = server
        self._server_thread = threading.Thread(
            target=self._serve,
            args=(server,),
            name="sign-translator-server",
            daemon=True,
        )
        self._set_status("starting")
        self._set_controls(server_active=True)
        self._append_log(f"INFO Starting server on {host}:{port}.")
        self._server_thread.start()

    def stop_server(self) -> None:
        if self._server is None or self._server_thread is None or not self._server_thread.is_alive():
            return
        self._server.should_exit = True
        self._set_status("stopping")
        self.stop_button.configure(state="disabled")
        self._append_log("INFO Graceful server shutdown requested.")

    def _set_controls(self, server_active: bool) -> None:
        state = "disabled" if server_active else "normal"
        self.host_entry.configure(state=state)
        self.port_entry.configure(state=state)
        self.start_button.configure(state=state)
        self.stop_button.configure(state="normal" if server_active else "disabled")

    def _poll(self) -> None:
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            self._append_log(message)

        thread = self._server_thread
        if thread is not None:
            if thread.is_alive():
                if self._server is not None and self._server.should_exit:
                    self._set_status("stopping")
                elif self._server is not None and self._server.started:
                    self._set_status("running")
            else:
                thread.join()
                self._server = None
                self._server_thread = None
                self._detach_log_handler()
                self._set_status("stopped")
                self._set_controls(server_active=False)

        if self._closing and self._server_thread is None:
            self._detach_log_handler()
            self.root.destroy()
            return
        self.root.after(100, self._poll)

    def refresh_local_ips(self) -> None:
        try:
            addresses: set[str] = set()
            for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                address = item[4][0]
                if isinstance(address, str) and not address.startswith("127."):
                    addresses.add(address)
        except OSError as error:
            self._local_ips = []
            self.address_var.set(f"IP 조회 실패: {error}")
            self._append_log(f"ERROR Could not list local IP addresses: {error}")
            return

        self._local_ips = sorted(addresses)
        self.address_var.set(", ".join(self._local_ips) if self._local_ips else "로컬 IPv4 주소를 찾지 못했습니다.")

    def copy_first_ip(self) -> None:
        if not self._local_ips:
            self._append_log("ERROR No local IP address is available to copy.")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self._local_ips[0])
        self._append_log(f"INFO Copied IP address: {self._local_ips[0]}")

    def clear_logs(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        self._closing = True
        if self._server_thread is not None and self._server_thread.is_alive():
            self.stop_server()
            return
        self._detach_log_handler()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def run_server_gui(host: str = "0.0.0.0", port: int = 8000) -> None:
    ServerControlWindow(host, port).run()
