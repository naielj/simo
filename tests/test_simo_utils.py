"""Tests for utils.py atomic write and aggregated writer utilities."""
import gzip
import pytest

from simo.utils import atomic_write, aggregated_writer


class TestAtomicWrite:
    """Tests for atomic_write function."""

    def test_atomic_write_text_mode(self, tmp_path):
        """atomic_write should write text data successfully."""
        target = tmp_path / "output.txt"
        data = ["line1\n", "line2\n", "line3\n"]

        atomic_write(target, data)

        assert target.exists()
        assert target.read_text() == "line1\nline2\nline3\n"

    def test_atomic_write_binary_mode(self, tmp_path):
        """atomic_write should write binary data when mode includes 'b'."""
        target = tmp_path / "output.bin"
        data = [b"chunk1", b"chunk2"]

        atomic_write(target, data, mode="wb")

        assert target.exists()
        assert target.read_bytes() == b"chunk1chunk2"

    def test_atomic_write_creates_parent_dirs(self, tmp_path):
        """atomic_write should create parent directories if missing."""
        target = tmp_path / "nested" / "dir" / "output.txt"
        data = ["content"]

        atomic_write(target, data)

        assert target.exists()
        assert target.read_text() == "content"

    def test_atomic_write_cleans_up_on_error(self, tmp_path):
        """atomic_write should remove temp file on write error."""
        target = tmp_path / "output.txt"

        def failing_iterator():
            yield "first line\n"
            raise IOError("Write failed")

        with pytest.raises(IOError, match="Write failed"):
            atomic_write(target, failing_iterator())

        # Target should not exist
        assert not target.exists()
        # No temp files should remain
        assert list(tmp_path.glob("*.tmp")) == []

    def test_atomic_write_replaces_existing_file(self, tmp_path):
        """atomic_write should atomically replace existing file."""
        target = tmp_path / "output.txt"
        target.write_text("old content")

        atomic_write(target, ["new content"])

        assert target.read_text() == "new content"

    def test_atomic_write_encoding_utf8(self, tmp_path):
        """atomic_write should use UTF-8 encoding for text mode."""
        target = tmp_path / "unicode.txt"
        data = ["Hello 世界 🌍\n"]

        atomic_write(target, data)

        assert target.read_text(encoding="utf-8") == "Hello 世界 🌍\n"

    def test_atomic_write_empty_data(self, tmp_path):
        """atomic_write should handle empty data."""
        target = tmp_path / "empty.txt"

        atomic_write(target, [])

        assert target.exists()
        assert target.read_text() == ""


class TestAggregatedWriter:
    """Tests for aggregated_writer context manager."""

    def test_aggregated_writer_text(self, tmp_path):
        """aggregated_writer should write text content."""
        path = tmp_path / "output.txt"

        with aggregated_writer(path) as f:
            f.write("line1\n")
            f.write("line2\n")

        assert path.exists()
        assert path.read_text() == "line1\nline2\n"

    def test_aggregated_writer_gzip(self, tmp_path):
        """aggregated_writer should compress when path ends with .gz."""
        path = tmp_path / "output.txt.gz"

        with aggregated_writer(path) as f:
            f.write("compressed content\n")

        assert path.exists()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            assert f.read() == "compressed content\n"

    def test_aggregated_writer_appends_existing_text(self, tmp_path):
        """aggregated_writer should append to existing text file."""
        path = tmp_path / "output.txt"
        path.write_text("existing\n")

        with aggregated_writer(path) as f:
            f.write("new content\n")

        assert path.read_text() == "existing\nnew content\n"

    def test_aggregated_writer_appends_existing_gzip(self, tmp_path):
        """aggregated_writer should append to existing gzip file."""
        path = tmp_path / "output.txt.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write("existing\n")

        with aggregated_writer(path) as f:
            f.write("new content\n")

        with gzip.open(path, "rt", encoding="utf-8") as f:
            assert f.read() == "existing\nnew content\n"

    def test_aggregated_writer_propagates_error(self, tmp_path):
        """aggregated_writer should propagate exceptions to caller."""
        path = tmp_path / "output.txt"

        with pytest.raises(ValueError, match="intentional"):
            with aggregated_writer(path) as f:
                f.write("partial content")
                raise ValueError("intentional error")

        # No temp files should remain
        assert list(tmp_path.glob("*.tmp")) == []

    def test_aggregated_writer_propagates_gzip_error(self, tmp_path):
        """aggregated_writer should propagate gzip write errors to caller."""
        path = tmp_path / "output.gz"

        with pytest.raises(RuntimeError, match="gzip error"):
            with aggregated_writer(path) as f:
                f.write("data")
                raise RuntimeError("gzip error")

        # No temp files should remain
        assert list(tmp_path.glob("*.tmp")) == []

    def test_aggregated_writer_creates_new_file(self, tmp_path):
        """aggregated_writer should create new file if not exists."""
        path = tmp_path / "new_file.txt"
        assert not path.exists()

        with aggregated_writer(path) as f:
            f.write("content")

        assert path.exists()

    def test_aggregated_writer_sequential_appends(self, tmp_path):
        """aggregated_writer should accumulate content across multiple calls."""
        path = tmp_path / "output.txt"

        with aggregated_writer(path) as f:
            f.write("first\n")

        with aggregated_writer(path) as f:
            f.write("second\n")

        with aggregated_writer(path) as f:
            f.write("third\n")

        assert path.read_text() == "first\nsecond\nthird\n"

    def test_aggregated_writer_utf8_encoding(self, tmp_path):
        """aggregated_writer should use UTF-8 encoding."""
        path = tmp_path / "unicode.txt"

        with aggregated_writer(path) as f:
            f.write("Unicode: 日本語 émoji 🎉\n")

        assert path.read_text(encoding="utf-8") == "Unicode: 日本語 émoji 🎉\n"

    def test_aggregated_writer_gzip_utf8_encoding(self, tmp_path):
        """aggregated_writer should use UTF-8 encoding for gzip."""
        path = tmp_path / "unicode.txt.gz"

        with aggregated_writer(path) as f:
            f.write("Unicode: 日本語\n")

        with gzip.open(path, "rt", encoding="utf-8") as f:
            assert f.read() == "Unicode: 日本語\n"
