"""Host-only real-fork regressions for the vendored runtime PLE reader."""

import ast
import json
import logging
import math
import mmap
import os
import select
import signal
import struct
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError, wait
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py"
)


class NoMLX:
    def __getattr__(self, name):
        raise AssertionError("MLX touched: " + name)


def load_runtime():
    tree = ast.parse(SOURCE.read_text())
    selected = []
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and (
                node.name.startswith("_ple_")
                or node.name in {"_SafeTensorMMap", "DiskBackedShardedEmbedding"}
            )
            or isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name)
                and t.id.startswith("_PLE_")
                and t.id not in {"_PLE_RUNTIME_MODEL_PATH", "_PLE_RUNTIME_MODE"}
                for t in node.targets
            )
            or isinstance(node, ast.If)
            and "register_at_fork" in ast.unparse(node.test)
        ):
            selected.append(node)
    namespace = dict(
        os=os,
        Lock=threading.Lock,
        RLock=threading.RLock,
        ThreadPoolExecutor=ThreadPoolExecutor,
        Path=Path,
        struct=struct,
        json=json,
        mmap=mmap,
        np=np,
        math=math,
        time=time,
        wait=wait,
        register_ple_resource=lambda *a, **k: None,
        logger=logging.getLogger(__name__),
        mx=NoMLX(),
        nn=types.SimpleNamespace(Module=object),
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            )
        ]
        + selected,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace


NS = load_runtime()


def fork_check(callback, timeout=3):
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            callback()
            result = b"ok"
        except BaseException as exc:
            result = repr(exc).encode()
        os.write(write_fd, result)
        os._exit(0)
    os.close(write_fd)
    try:
        if not select.select([read_fd], [], [], timeout)[0]:
            os.kill(pid, signal.SIGKILL)
            raise AssertionError("fork child timed out")
        result = os.read(read_fd, 8192)
        if result != b"ok":
            raise AssertionError(result.decode())
    finally:
        os.close(read_fd)
        os.waitpid(pid, 0)


class RuntimePLEForkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "rows.safetensors"
        self.values = np.arange(64, dtype=np.float32).reshape(16, 4)
        header = json.dumps(
            {
                "weight": {
                    "shape": [16, 4],
                    "dtype": "F32",
                    "data_offsets": [0, self.values.nbytes],
                }
            }
        ).encode()
        self.path.write_bytes(
            struct.pack("<Q", len(header)) + header + self.values.tobytes()
        )
        self.reader = NS["_SafeTensorMMap"](self.path)

    def tearDown(self):
        self.reader.close()
        self.temp.cleanup()

    def test_selected_rows_own_storage_after_reader_close(self):
        for indices in ([], [3], [7, 2, 7, 0]):
            with self.subTest(indices=indices):
                copied, dtype = self.reader.rows_np("weight", indices)
                self.assertEqual(dtype, "F32")
                self.assertTrue(copied.flags.owndata)
                np.testing.assert_array_equal(copied, self.values[indices])
                if indices:
                    copied[0, 0] = -1
                    np.testing.assert_array_equal(
                        self.reader.rows_np("weight", indices)[0], self.values[indices]
                    )
        copied, _ = self.reader.rows_np("weight", [7, 2, 7, 0])
        self.reader.close()
        np.testing.assert_array_equal(copied, self.values[[7, 2, 7, 0]])

    def test_page_batches_bound_tasks_and_retry_short_reads(self):
        pages = np.arange(4 * NS["_PLE_IO_WORKERS"] + 5)
        page_size = NS["_PLE_PAGE_SIZE"]
        self.reader._seen_pages = bytearray(len(pages))
        reads = []

        def pread(fd, size, offset):
            count = min(size, page_size // 2)
            reads.append((offset, count))
            return b"x" * count

        pool = MagicMock(wraps=NS["_PLE_IO_POOL"])
        with patch.dict(NS, {"_PLE_IO_POOL": pool}), patch.object(os, "pread", pread):
            self.assertFalse(self.reader._prefetch_missing_pages(pages, 0, page_size))
            self.assertEqual(pool.submit.call_count, NS["_PLE_IO_WORKERS"])
            self.assertEqual(
                sorted(reads),
                [
                    (offset, page_size // 2)
                    for offset in range(0, len(pages) * page_size, page_size // 2)
                ],
            )
            self.assertEqual(self.reader._seen_pages, bytes([1]) * len(pages))
            pool.submit.reset_mock()
            self.assertTrue(self.reader._prefetch_missing_pages(pages, 0, page_size))
            pool.submit.assert_not_called()

    def test_failed_page_batch_leaves_pages_unmarked(self):
        pages = np.arange(2 * NS["_PLE_IO_WORKERS"])
        self.reader._seen_pages = bytearray(len(pages))

        def pread(fd, size, offset):
            if offset == 0:
                raise OSError("injected batch failure")
            return b"x" * size

        with (
            patch.object(os, "pread", pread),
            self.assertRaisesRegex(OSError, "injected batch failure"),
        ):
            self.reader._prefetch_missing_pages(pages, 0, NS["_PLE_PAGE_SIZE"])
        self.assertFalse(any(self.reader._seen_pages))

    def affine_fixture(self, **bias_header):
        keys = ("weight", "scales", "biases")
        arrays = [np.arange(32768, dtype=dtype).reshape(64, 512) + i
                  for i, dtype in enumerate((np.uint32, np.float16, np.float16))]
        header = {}
        offset = 0
        for key, a, dtype in zip(keys, arrays, ("U32", "F16", "F16")):
            header[key] = {"shape": list(a.shape), "dtype": dtype,
                           "data_offsets": [offset, offset + a.nbytes]}
            offset += a.nbytes
        header["biases"].update(bias_header)
        encoded = json.dumps(header).encode()
        path = self.path.with_name("affine.safetensors")
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(a.tobytes() for a in arrays))
        rows = np.array([63, 2, 3, 5, 11, 19, 2, 31, 48, 0])
        expected = [a[rows].tobytes() for a in arrays]
        return path, keys, rows, expected

    def test_affine_shard_prefetch_batches_one_reader_and_preserves_rows(self):
        path, keys, rows, expected = self.affine_fixture()
        plan = (np.zeros_like(rows), rows, [0], [(*keys, 4, 32)], range(3), {}, 4, 32)
        for split in (False, True):
            with self.subTest(split=split):
                reader = NS["_SafeTensorMMap"](path)
                second = NS["_SafeTensorMMap"](path) if split else reader
                try:
                    e = types.SimpleNamespace(_tensor_readers=dict(zip(keys, (reader, reader, second))))
                    assemble = NS["DiskBackedShardedEmbedding"]._assemble
                    with patch.dict(NS, {"wait": MagicMock(wraps=wait)}) as env:
                        copies = assemble(e, rows, plan)
                        self.assertEqual([copies[i].tobytes() for i in range(3)], expected)
                        self.assertEqual(env["wait"].call_count, 3 if split else 1)
                        env["wait"].reset_mock()
                        copies = assemble(e, rows, plan)
                        self.assertEqual([copies[i].tobytes() for i in range(3)], expected)
                        env["wait"].assert_not_called()
                finally:
                    reader.close()
                    if split:
                        second.close()

    def test_invalid_affine_layout_fails_before_planning_or_reading_pages(self):
        bias_bytes = 64 * 512 * np.dtype("<f2").itemsize
        for invalid in (
            {"shape": [64 * 512]},
            {"data_offsets": [0, bias_bytes - 1]},
            {"data_offsets": [2**30, 2**30 + bias_bytes]},
            {"data_offsets": [-1, bias_bytes - 1]},
        ):
            path, keys, rows, _ = self.affine_fixture(**invalid)
            with (
                self.subTest(invalid=invalid),
                closing(NS["_SafeTensorMMap"](path)) as reader,
                patch.object(reader, "_row_pages") as pages,
                patch.object(reader, "_touch_pages") as touch,
            ):
                for call, args in (
                    (reader.affine_rows_np, (keys, rows)),
                    (reader.rows_np, (keys[-1], rows)),
                    (reader.advise_rows, (keys[-1], rows[:1])),
                ):
                    with self.assertRaisesRegex(ValueError, "Invalid sparse PLE tensor layout for biases"):
                        call(*args)
                pages.assert_not_called()
                touch.assert_not_called()
                self.assertFalse(any(reader._seen_pages))

    def test_row_layout_validates_once_across_advice_copy_and_affine_reads(self):
        path, keys, rows, expected = self.affine_fixture()
        with (
            closing(NS["_SafeTensorMMap"](path)) as reader,
            patch.object(reader, "_ROW_DTYPES", wraps=reader._ROW_DTYPES) as dtypes,
        ):
            reader.advise_rows(keys[0], rows[:1])
            reader.rows_np(keys[0], rows[:1])
            self.assertEqual(dtypes.get.call_count, 1)
            for _ in range(2):
                copies = reader.affine_rows_np(keys, rows)
                self.assertEqual([array.tobytes() for array, _ in copies], expected)
            self.assertEqual(dtypes.get.call_count, len(keys))

    def test_failed_affine_batch_leaves_all_families_available_to_retry(self):
        path, keys, rows, expected = self.affine_fixture()
        reader = NS["_SafeTensorMMap"](path)
        self.addCleanup(reader.close)
        with patch.object(reader, "_touch_pages", wraps=reader._touch_pages) as touch:
            with (
                patch.object(os, "pread", side_effect=OSError("injected affine read failure")),
                self.assertRaisesRegex(OSError, "injected affine read failure"),
            ):
                reader.affine_rows_np(keys, rows)
            self.assertFalse(any(reader._seen_pages))
            copies = reader.affine_rows_np(keys, rows)
            self.assertEqual([array.tobytes() for array, _ in copies], expected)
            self.assertEqual(touch.call_count, 2)
            np.testing.assert_array_equal(touch.call_args_list[0].args[0], touch.call_args_list[1].args[0])

    def test_affine_rearm_refills_remaining_families_like_separate_copies(self):
        path, keys, rows, expected = self.affine_fixture()
        observations = []
        for grouped in (False, True):
            reader = NS["_SafeTensorMMap"](path)
            self.addCleanup(reader.close)
            def gather():
                if grouped:
                    return reader.affine_rows_np(keys, rows)
                return [reader.rows_np(key, rows) for key in keys]

            gather()
            reader._last_rearm = -float("inf")
            rearm = reader._rearm_if_slow
            with (
                patch.object(reader, "_rearm_if_slow", side_effect=lambda _, n: rearm(1.0, n)),
                patch.object(reader, "_touch_pages", wraps=reader._touch_pages) as touch,
            ):
                copies = gather()
                self.assertEqual([array.tobytes() for array, _ in copies], expected)
                self.assertEqual(reader._rearm_count, 1)
                self.assertEqual(touch.call_count, 2)
                observations.append((
                    [call.args[0].tolist() for call in touch.call_args_list],
                    bytes(reader._seen_pages),
                ))
        self.assertEqual(observations[0], observations[1])

    def embedding(self):
        e = object.__new__(NS["DiskBackedShardedEmbedding"])
        e._owner_pid = os.getpid()
        e._prefetch_lock = threading.Lock()
        e._prefetch_closed = False
        e._pending = {b"pending": (None, Future())}
        e._prefetch_executor = ThreadPoolExecutor(max_workers=1)
        e._readers = {"rows": self.reader}
        e._tensor_readers = {"weight": self.reader}
        e._shard_specs = {}
        return e

    def test_inherited_locks_future_reject_before_mlx_and_child_close(self):
        e = self.embedding()
        future = e._pending[b"pending"][1]
        e._prefetch_lock.acquire()
        self.reader._resource_lock.acquire()

        def child():
            # Negative controls demonstrate the inherited hazards are real.
            self.assertFalse(e._prefetch_lock.acquire(timeout=0.03))
            with self.assertRaises(TimeoutError):
                future.result(timeout=0.03)
            for call in (
                lambda: e.prefetch(object()),
                lambda: e(object()),
                lambda: self.reader.rows_np("weight", [0]),
                lambda: NS["_SafeTensorMMap"](self.path),
                lambda: NS["DiskBackedShardedEmbedding"]("", "", (16,), 4),
            ):
                with self.assertRaisesRegex(RuntimeError, "after fork"):
                    call()
            errors = []

            def close():
                try:
                    e.close()
                    self.reader.close()
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=close) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(0.5)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            e.close()

        try:
            fork_check(child)
        finally:
            self.reader._resource_lock.release()
            e._prefetch_lock.release()
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", [2])[0], self.values[[2]]
        )
        e.close()

    def test_initialized_global_pool_cannot_be_used_by_new_child_reader(self):
        self.assertEqual(NS["_PLE_IO_POOL"].submit(lambda: 7).result(timeout=1), 7)

        def child():
            with self.assertRaisesRegex(RuntimeError, "after fork"):
                NS["_SafeTensorMMap"](self.path)
            # Grandchildren also see a fresh cleanup mutex (callbacks resolve globals).
            fork_check(lambda: self.reader.close())

        fork_check(child)
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", np.arange(16))[0], self.values
        )

    def test_close_waits_for_active_reader_without_blocking_other_reader(self):
        entered, release, closed = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        original = self.reader._rows_np_owned

        def slow(*args):
            entered.set()
            self.assertTrue(release.wait(2))
            return original(*args)

        self.reader._rows_np_owned = slow
        worker = threading.Thread(target=lambda: self.reader.rows_np("weight", [0]))
        worker.start()
        self.assertTrue(entered.wait(1))
        closer = threading.Thread(target=lambda: (self.reader.close(), closed.set()))
        closer.start()
        try:
            self.assertFalse(closed.wait(0.03))
            other = NS["_SafeTensorMMap"](self.path)
            np.testing.assert_array_equal(
                other.rows_np("weight", [1])[0], self.values[[1]]
            )
            other.close()
        finally:
            release.set()
            worker.join(2)
            closer.join(2)
        self.assertTrue(closed.is_set())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.reader.rows_np("weight", [0])

    def test_exported_view_close_retry_and_descriptor_reuse(self):
        view = memoryview(self.reader._mapping)
        with self.assertRaises(BufferError):
            self.reader.close()
        self.assertIsNone(self.reader._file)
        self.assertIsNotNone(self.reader._mapping)
        with self.path.open("rb") as replacement:
            view.release()
            self.reader.close()
            self.reader.close()
            self.assertEqual(len(replacement.read(8)), 8)

    def test_child_exported_view_close_retry_does_not_close_reused_fd(self):
        e = self.embedding()
        view = memoryview(self.reader._mapping)

        def child():
            with self.assertRaises(BufferError):
                e.close()
            self.assertIsNone(self.reader._file)
            with self.path.open("rb") as replacement:
                view.release()
                e.close()
                e.close()
                self.assertEqual(len(replacement.read(8)), 8)

        try:
            fork_check(child)
        finally:
            view.release()
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", [4])[0], self.values[[4]]
        )
        e.close()

    def test_resource_lock_allows_same_thread_fork_reentry(self):
        def child():
            with NS["_PLE_RESOURCE_LOCK"]:
                fork_check(lambda: self.reader.close())

        fork_check(child)
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", [3])[0], self.values[[3]]
        )

    def test_failed_page_read_drains_peers_before_close_and_reraises(self):
        entered, release, finished, closed = (threading.Event() for _ in range(4))
        real_pread = os.pread
        errors = []

        def pread(fd, size, offset):
            if offset == 0:
                if not entered.wait(2):
                    raise AssertionError("peer did not start")
                raise OSError("injected first page failure")
            entered.set()
            if not release.wait(2):
                raise AssertionError("peer not released")
            return real_pread(fd, size, offset)

        # Exercise two page requests even though the second is beyond this tiny
        # fixture's EOF; pread still owns the descriptor until it returns.
        original = self.reader._rows_np_owned

        def read_pages(*args):
            self.reader._prefetch_missing_pages(
                np.array([0, 1]), 0, NS["_PLE_PAGE_SIZE"]
            )
            return original(*args)

        self.reader._rows_np_owned = read_pages
        self.reader._seen_pages = bytearray(2)

        def read():
            try:
                self.reader.rows_np("weight", [0])
            except BaseException as exc:
                errors.append(exc)
            finally:
                finished.set()

        os.pread = pread
        worker = threading.Thread(target=read)
        closer = threading.Thread(target=lambda: (self.reader.close(), closed.set()))
        try:
            worker.start()
            self.assertTrue(entered.wait(1))
            closer.start()
            self.assertFalse(finished.wait(0.03))
            self.assertFalse(closed.is_set())
            release.set()
            worker.join(2)
            closer.join(2)
            self.assertTrue(finished.is_set())
            self.assertTrue(closed.is_set())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], OSError)
            self.assertEqual(str(errors[0]), "injected first page failure")
        finally:
            release.set()
            worker.join(2)
            if closer.ident is not None:
                closer.join(2)
            os.pread = real_pread

    def test_constructor_failure_closes_file(self):
        bad = Path(self.temp.name) / "bad.safetensors"
        bad.write_bytes(b"no")
        with self.assertRaises(struct.error):
            NS["_SafeTensorMMap"](bad)


if __name__ == "__main__":
    unittest.main()
