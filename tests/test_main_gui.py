import unittest
from pathlib import Path

from main_gui import MAIN_SCRIPT, _build_command


class MainGuiCommandTests(unittest.TestCase):
    def test_builds_webcam_command(self):
        command = _build_command("webcam", "", 8000)

        self.assertEqual(command[1:3], ["-u", str(MAIN_SCRIPT)])
        self.assertEqual(command[3:], [])

    def test_builds_server_command_with_selected_address(self):
        command = _build_command("server", "0.0.0.0", 9000)

        self.assertEqual(command[1:3], ["-u", str(MAIN_SCRIPT)])
        self.assertEqual(
            command[3:],
            ["--server", "--host", "0.0.0.0", "--port", "9000"],
        )

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            _build_command("unknown", "", 8000)


if __name__ == "__main__":
    unittest.main()
