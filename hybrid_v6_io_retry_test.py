import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import hybrid_v6_io_retry as retry


def sharing_error(code=5):
    error = PermissionError("temporary file sharing violation")
    error.winerror = code
    return error


class IORetryTest(unittest.TestCase):
    def test_transient_failure_retries_identical_operation(self):
        source, target = retry.OUTPUT / "status.json.tmp", retry.OUTPUT / "status.json"
        with patch.object(retry, "_ORIGINAL_REPLACE", side_effect=[sharing_error(), sharing_error(32), None]) as replace:
            with patch.object(retry.time, "sleep"), patch.object(retry, "_log") as log:
                retry.retry_replace(source, target)
        self.assertEqual(replace.call_count, 3)
        self.assertTrue(all(call.args == (source, target) for call in replace.call_args_list))
        self.assertTrue(log.call_args.args[-1])

    def test_failure_outside_this_study_is_not_retried(self):
        source, target = retry.ROOT / "outside.tmp", retry.ROOT / "outside.json"
        with patch.object(retry, "_ORIGINAL_REPLACE", side_effect=sharing_error()) as replace:
            with self.assertRaises(PermissionError):
                retry.retry_replace(source, target)
        self.assertEqual(replace.call_count, 1)

    def test_non_sharing_error_is_not_retried(self):
        with patch.object(retry, "_ORIGINAL_REPLACE", side_effect=FileNotFoundError()) as replace:
            with self.assertRaises(FileNotFoundError):
                retry.retry_replace(retry.OUTPUT / "a", retry.OUTPUT / "b")
        self.assertEqual(replace.call_count, 1)

    def test_permanent_failure_has_a_deadline(self):
        with patch.object(retry, "_ORIGINAL_REPLACE", side_effect=sharing_error()) as replace:
            with patch.object(retry.time, "monotonic", side_effect=[0., 0., 11.]):
                with patch.object(retry.time, "sleep"), patch.object(retry, "_log"):
                    with self.assertRaises(PermissionError):
                        retry.retry_replace(retry.OUTPUT / "a", retry.OUTPUT / "b")
        self.assertEqual(replace.call_count, 2)

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_real_reader_lock_does_not_lose_atomic_write(self):
        retry.OUTPUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="io_retry_test_", dir=retry.OUTPUT) as directory:
            source, target = Path(directory) / "state.tmp", Path(directory) / "state.json"
            source.write_bytes(b'{"new":true}\n')
            target.write_bytes(b'{"old":true}\n')
            held = threading.Event()

            def reader():
                with target.open("rb"):
                    held.set()
                    time.sleep(.35)

            thread = threading.Thread(target=reader)
            thread.start()
            self.assertTrue(held.wait(2))
            with patch.object(retry, "_log"):
                retry.retry_replace(source, target)
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(target.read_bytes(), b'{"new":true}\n')
            self.assertFalse(source.exists())


if __name__ == "__main__":
    unittest.main()
