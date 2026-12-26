import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


PROJECT_ROOT = Path(__file__).resolve().parent
MAIN_SCRIPT = PROJECT_ROOT / "main.py"


def _build_command(mode: str, host: str, port: int) -> list[str]:
    command = [sys.executable, "-u", str(MAIN_SCRIPT)]
    if mode == "server":
        command.extend(["--server", "--host", host, "--port", str(port)])
    elif mode != "webcam":
        raise ValueError(f"지원하지 않는 실행 모드입니다: {mode}")
    return command


class MainWindow:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("MT 수어 번역기")
        self.root.geometry("720x500")
        self.root.minsize(580, 400)

        self.host_var = tk.StringVar(value="0.0.0.0")
        self.port_var = tk.StringVar(value="8000")
        self.status_var = tk.StringVar(value="대기 중")
        self._messages: queue.Queue[str] = queue.Queue()
        self._process: subprocess.Popen[str] | None = None
        self._stop_deadline: float | None = None
        self._closing = False

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll)

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(3, weight=1)

        ttk.Label(
            container,
            text="수어 번역기 실행",
            font=("Segoe UI", 18, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(container, textvariable=self.status_var).grid(
            row=0, column=1, sticky="e"
        )

        server_settings = ttk.LabelFrame(container, text="Android 서버 설정", padding=10)
        server_settings.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 10))
        server_settings.columnconfigure(1, weight=1)
        ttk.Label(server_settings, text="바인딩 주소").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(server_settings, textvariable=self.host_var).grid(
            row=0, column=1, sticky="ew", pady=4
        )
        ttk.Label(server_settings, text="포트").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Entry(server_settings, textvariable=self.port_var, width=12).grid(
            row=1, column=1, sticky="w", pady=4
        )

        controls = ttk.Frame(container)
        controls.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self.webcam_button = ttk.Button(
            controls,
            text="웹캠 수어 인식 시작",
            command=self.start_webcam,
        )
        self.webcam_button.pack(side="left")
        self.server_button = ttk.Button(
            controls,
            text="Android 서버 시작",
            command=self.start_server,
        )
        self.server_button.pack(side="left", padx=(8, 0))
        self.stop_button = ttk.Button(
            controls,
            text="실행 중지",
            command=self.stop_process,
            state="disabled",
        )
        self.stop_button.pack(side="left", padx=(8, 0))

        log_frame = ttk.LabelFrame(container, text="실행 로그", padding=8)
        log_frame.grid(row=3, column=0, columnspan=2, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=14, wrap="word", state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

    def _append_log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > 1000:
            self.log_text.delete("1.0", f"{line_count - 1000}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _set_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        self.webcam_button.configure(state=state)
        self.server_button.configure(state=state)
        self.stop_button.configure(state="normal" if running else "disabled")

    def start_webcam(self) -> None:
        self._start("webcam")

    def start_server(self) -> None:
        host = self.host_var.get().strip()
        if not host:
            messagebox.showerror("입력 오류", "바인딩 주소를 입력하세요.", parent=self.root)
            return

        try:
            port = int(self.port_var.get())
        except ValueError:
            messagebox.showerror(
                "입력 오류", "포트는 1~65535 사이의 숫자여야 합니다.", parent=self.root
            )
            return
        if not 1 <= port <= 65535:
            messagebox.showerror(
                "입력 오류", "포트는 1~65535 사이의 숫자여야 합니다.", parent=self.root
            )
            return
        self._start("server", host, port)

    def _start(self, mode: str, host: str = "", port: int = 8000) -> None:
        if self._process is not None:
            return

        command = _build_command(mode, host, port)
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as error:
            self.status_var.set("실행 실패")
            self._append_log(f"오류: 프로그램을 시작하지 못했습니다: {error}")
            messagebox.showerror(
                "실행 오류", f"프로그램을 시작하지 못했습니다.\n{error}", parent=self.root
            )
            return

        self._process = process
        self._stop_deadline = None
        self._set_running(True)
        self.status_var.set("웹캠 인식 실행 중" if mode == "webcam" else "서버 시작 중")
        self._append_log("실행: " + subprocess.list2cmdline(command))
        threading.Thread(
            target=self._read_output,
            args=(process,),
            name="main-gui-output",
            daemon=True,
        ).start()

    def _read_output(self, process: subprocess.Popen[str]) -> None:
        if process.stdout is None:
            return
        try:
            with process.stdout:
                for line in process.stdout:
                    self._messages.put(line.rstrip("\r\n"))
        except OSError as error:
            self._messages.put(f"오류: 실행 로그를 읽지 못했습니다: {error}")

    def stop_process(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        if self._stop_deadline is not None:
            return

        self.status_var.set("종료 중")
        self.stop_button.configure(state="disabled")
        self._append_log("종료 요청을 보냈습니다.")
        try:
            if process.stdin is None:
                raise OSError("프로세스 입력 스트림을 사용할 수 없습니다.")
            process.stdin.write("q\n")
            process.stdin.flush()
        except OSError as error:
            self._append_log(f"오류: 정상 종료 요청에 실패했습니다: {error}")
        self._stop_deadline = time.monotonic() + 10

    def _poll(self) -> None:
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            self._append_log(message)

        process = self._process
        if process is not None:
            return_code = process.poll()
            if return_code is not None:
                self._append_log(f"프로세스가 종료되었습니다 (코드 {return_code}).")
                self._process = None
                self._stop_deadline = None
                self._set_running(False)
                self.status_var.set("대기 중")
                if self._closing:
                    self.root.destroy()
                    return
            elif (
                self._stop_deadline is not None
                and time.monotonic() >= self._stop_deadline
            ):
                self._append_log("정상 종료가 되지 않아 프로세스를 강제 종료합니다.")
                process.terminate()
                self._stop_deadline = None

        self.root.after(100, self._poll)

    def _on_close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._closing = True
            self.stop_process()
            return
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    MainWindow().run()


if __name__ == "__main__":
    main()
