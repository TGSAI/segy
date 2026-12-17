"""Test the usage of SegyFile class."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal
from numpy.testing import assert_array_equal

from segy import SegyFactory
from segy import SegyFile
from segy.config import SegyFileSettings
from segy.config import SegyHeaderOverrides
from segy.exceptions import EndiannessInferenceError
from segy.exceptions import SegyFileSpecMismatchError
from segy.schema import Endianness
from segy.schema import ScalarType
from segy.schema import SegyStandard
from segy.schema import TextHeaderEncoding
from segy.standards import get_segy_standard
from segy.standards.codes import DataSampleFormatCode

if TYPE_CHECKING:
    from typing import Any

    from fsspec import AbstractFileSystem
    from fsspec.implementations.memory import MemoryFileSystem
    from numpy.typing import NDArray

SAMPLE_INTERVAL = 2000
SAMPLES_PER_TRACE = 21
NUM_TRACES = 15

EXPECTED_SAMPLE_LABELS = range(0, SAMPLES_PER_TRACE * SAMPLE_INTERVAL, SAMPLE_INTERVAL)


@pytest.fixture
def set_settings_overrides_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set environment variables for the settings/override env var test."""
    monkeypatch.setenv("SEGY_STORAGE_OPTIONS", '{"anon": true}')
    monkeypatch.setenv("SEGY_OVERRIDE_BINARY_HEADER", '{"segy_revision": 1.0}')
    monkeypatch.setenv("SEGY_OVERRIDE_TRACE_HEADER", '{"coordinate_scalar": 100}')


@dataclass
class SegyFileTestConfig:
    """Configuration container for testing SegyFile class."""

    uri: str
    segy_standard: SegyStandard
    endianness: Endianness
    sample_format: ScalarType
    expected_headers: NDArray[Any]
    expected_samples: NDArray[Any]


def generate_test_trace_data(
    factory: SegyFactory,
    num_traces: int,
) -> tuple[NDArray[np.void], NDArray[Any]]:
    """Generate random header and sample data for testing."""
    rng = np.random.default_rng()
    header_spec = factory.spec.trace.header
    data_spec = factory.spec.trace.data

    header_dtype = header_spec.dtype.newbyteorder("=")
    header_arr = np.empty(num_traces, dtype=header_dtype)
    for field in header_spec.fields:
        random_field_data = rng.uniform(-128, 127, size=num_traces)
        header_arr[field.name] = random_field_data.astype(field.format)

    # Cast to float32 if IBM.
    sample_dtype = (
        np.dtype("float32")
        if data_spec.format == ScalarType.IBM32
        else np.dtype(data_spec.format)
    )
    sample_shape = (num_traces, SAMPLES_PER_TRACE)
    sample_arr = np.empty(shape=sample_shape, dtype=sample_dtype)
    random_sample_data = rng.normal(size=sample_shape)

    # Clip if the dtype has finite bounds (i.e., for numeric integer types).
    # Floats can handle the normal dist range we created above
    # Type ignore because mypy can't statically narrow `sample_dtype` based on runtime
    if np.issubdtype(sample_dtype, np.integer):
        info = np.iinfo(sample_dtype)  # type: ignore[type-var]
        min_val = info.min
        max_val = info.max
        random_sample_data = np.clip(random_sample_data, min_val, max_val)

    sample_arr[:] = random_sample_data

    return header_arr, sample_arr


def generate_test_segy(  # noqa: PLR0913, PLR0917
    filesystem: AbstractFileSystem,
    segy_standard: SegyStandard = SegyStandard.REV0,
    endianness: Endianness = Endianness.BIG,
    sample_format: ScalarType = ScalarType.IBM32,
    num_extended_text_headers: int = 0,
    text_header_encoding: TextHeaderEncoding = TextHeaderEncoding.EBCDIC,
) -> SegyFileTestConfig:
    """Function for mocking a SEG-Y file with in memory URI."""
    spec = get_segy_standard(segy_standard)
    spec.endianness = endianness
    spec.trace.data.format = sample_format
    spec.set_text_header_encoding(text_header_encoding)

    factory = SegyFactory(
        spec=spec,
        sample_interval=SAMPLE_INTERVAL,
        samples_per_trace=SAMPLES_PER_TRACE,
    )

    binary_update_dict = {}
    if num_extended_text_headers > 0 and segy_standard > SegyStandard.REV0:
        binary_update_dict["num_extended_text_headers"] = num_extended_text_headers

    text_file_hdr_bytes = factory.create_textual_header()
    bin_file_hdr_bytes = factory.create_binary_header(binary_update_dict)

    headers = factory.create_trace_header_template(NUM_TRACES)
    samples = factory.create_trace_sample_template(NUM_TRACES)

    header_data, sample_data = generate_test_trace_data(factory, NUM_TRACES)
    headers[:] = header_data
    samples[:] = sample_data

    trace_bytes = factory.create_traces(headers, samples)

    uri = (
        f"memory://{segy_standard.name}_{endianness.value}"
        f"_{sample_format.value}_{text_header_encoding.value}.segy"
    )
    fp = filesystem.open(uri, mode="wb")

    fp.write(text_file_hdr_bytes)
    fp.write(bin_file_hdr_bytes)

    for _ in range(num_extended_text_headers):
        fp.write(factory.create_textual_header())

    fp.write(trace_bytes)

    return SegyFileTestConfig(
        uri, segy_standard, endianness, sample_format, header_data, sample_data
    )


class TestSegyFile:
    """Test the usage of SegyFile class."""

    @pytest.mark.parametrize(
        "standard",
        [SegyStandard.REV0, SegyStandard.REV1, SegyStandard.REV2, SegyStandard.REV21],
    )
    @pytest.mark.parametrize("endianness", [Endianness.BIG, Endianness.LITTLE])
    @pytest.mark.parametrize("sample_format", [ScalarType.IBM32, ScalarType.FLOAT32])
    def test_infer_spec(
        self,
        mock_filesystem: MemoryFileSystem,
        endianness: Endianness,
        standard: SegyStandard,
        sample_format: ScalarType,
    ) -> None:
        """Tests various attributes and methods of a SegyFile with Rev 0 specs."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            segy_standard=standard,
            endianness=endianness,
            sample_format=sample_format,
        )

        segy_file = SegyFile(test_config.uri)

        # Assert spec
        trace_data_spec = segy_file.spec.trace.data
        assert segy_file.spec.segy_standard == test_config.segy_standard
        assert segy_file.spec.endianness == test_config.endianness
        assert trace_data_spec.format == test_config.sample_format

        # Assert attributes
        assert segy_file.num_traces == NUM_TRACES
        assert segy_file.samples_per_trace == SAMPLES_PER_TRACE
        assert segy_file.num_ext_text == 0
        assert_array_equal(segy_file.sample_labels, EXPECTED_SAMPLE_LABELS)

        # Check if JSON-able dict representation is valid
        assert segy_file.spec._repr_json_() == segy_file.spec.model_dump(mode="json")

        # Test the other case where we exactly specify the spec.
        spec_expected = get_segy_standard(standard)
        spec_expected.endianness = endianness
        spec_expected.trace.data.format = sample_format
        segy_file_expected = SegyFile(test_config.uri, spec=spec_expected)

        assert segy_file_expected.spec == segy_file.spec

    def test_text_file_header(
        self, mock_filesystem: MemoryFileSystem, default_text: str
    ) -> None:
        """Test text file header attribute."""
        test_config = generate_test_segy(mock_filesystem)

        segy_file = SegyFile(test_config.uri)

        # Compare first 5 lines because rest is dynamic.
        assert segy_file.text_header[:400] == default_text[:400]

    def test_ascii_text_header_not_inferred_by_default(
        self, mock_filesystem: MemoryFileSystem, default_text: str
    ) -> None:
        """Default open trusts the spec and does not detect ASCII headers."""
        test_config = generate_test_segy(
            mock_filesystem, text_header_encoding=TextHeaderEncoding.ASCII
        )

        segy_file = SegyFile(test_config.uri)

        assert segy_file.spec.text_header.encoding == TextHeaderEncoding.EBCDIC
        assert segy_file.text_header[:400] != default_text[:400]

    @pytest.mark.parametrize(
        "encoding", [TextHeaderEncoding.ASCII, TextHeaderEncoding.EBCDIC]
    )
    def test_infer_text_header_encoding(
        self,
        mock_filesystem: MemoryFileSystem,
        default_text: str,
        encoding: TextHeaderEncoding,
    ) -> None:
        """Text headers are decoded correctly when the spec asks for inference."""
        test_config = generate_test_segy(
            mock_filesystem,
            segy_standard=SegyStandard.REV1,
            num_extended_text_headers=1,
            text_header_encoding=encoding,
        )
        spec = get_segy_standard(SegyStandard.REV1)
        spec.set_text_header_encoding(TextHeaderEncoding.INFERRED)

        segy_file = SegyFile(test_config.uri, spec=spec)

        assert segy_file.spec.text_header.encoding == encoding
        assert segy_file.text_header[:400] == default_text[:400]
        assert segy_file.ext_text_header[0][:400] == default_text[:400]

    def test_inferred_spec_is_reusable(
        self, mock_filesystem: MemoryFileSystem, default_text: str
    ) -> None:
        """Opening a file must not consume the caller's request to infer."""
        ascii_config = generate_test_segy(
            mock_filesystem, text_header_encoding=TextHeaderEncoding.ASCII
        )
        ebcdic_config = generate_test_segy(
            mock_filesystem, text_header_encoding=TextHeaderEncoding.EBCDIC
        )
        spec = get_segy_standard(SegyStandard.REV0)
        spec.set_text_header_encoding(TextHeaderEncoding.INFERRED)

        ascii_file = SegyFile(ascii_config.uri, spec=spec)
        ebcdic_file = SegyFile(ebcdic_config.uri, spec=spec)

        assert spec.text_header.encoding is TextHeaderEncoding.INFERRED
        assert ascii_file.spec.text_header.encoding is TextHeaderEncoding.ASCII
        assert ebcdic_file.spec.text_header.encoding is TextHeaderEncoding.EBCDIC
        assert ascii_file.text_header[:400] == default_text[:400]
        assert ebcdic_file.text_header[:400] == default_text[:400]

    def test_inference_does_not_override_explicit_ascii_spec(
        self, mock_filesystem: MemoryFileSystem, default_text: str
    ) -> None:
        """Without inference, an explicit ASCII spec is used as given."""
        test_config = generate_test_segy(
            mock_filesystem, text_header_encoding=TextHeaderEncoding.ASCII
        )
        spec = get_segy_standard(SegyStandard.REV0)
        spec.set_text_header_encoding(TextHeaderEncoding.ASCII)

        segy_file = SegyFile(test_config.uri, spec=spec)

        assert segy_file.spec.text_header.encoding == TextHeaderEncoding.ASCII
        assert segy_file.text_header[:400] == default_text[:400]

    @pytest.mark.parametrize("standard", [SegyStandard.REV0, SegyStandard.REV1])
    @pytest.mark.parametrize("endianness", [Endianness.BIG, Endianness.LITTLE])
    @pytest.mark.parametrize("sample_format", [ScalarType.IBM32, ScalarType.INT32])
    def test_binary_file_header(
        self,
        mock_filesystem: MemoryFileSystem,
        endianness: Endianness,
        standard: SegyStandard,
        sample_format: ScalarType,
    ) -> None:
        """Test binary file header values."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            segy_standard=standard,
            endianness=endianness,
            sample_format=sample_format,
        )

        segy_file = SegyFile(test_config.uri)
        binary_header = segy_file.binary_header

        expected_sample_format = DataSampleFormatCode[test_config.sample_format.name]
        assert binary_header["sample_interval"] == SAMPLE_INTERVAL
        assert binary_header["orig_sample_interval"] == SAMPLE_INTERVAL
        assert binary_header["samples_per_trace"] == SAMPLES_PER_TRACE
        assert binary_header["orig_samples_per_trace"] == SAMPLES_PER_TRACE
        assert binary_header["data_sample_format"] == expected_sample_format

    @pytest.mark.parametrize("standard", [SegyStandard.REV0, SegyStandard.REV1])
    @pytest.mark.parametrize("endianness", [Endianness.BIG, Endianness.LITTLE])
    def test_trace_header_accessor(
        self,
        mock_filesystem: MemoryFileSystem,
        endianness: Endianness,
        standard: SegyStandard,
    ) -> None:
        """Test trace header accessor and values."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            segy_standard=standard,
            endianness=endianness,
        )

        segy_file = SegyFile(test_config.uri)

        assert_array_equal(segy_file.header[:], test_config.expected_headers)

        # Test raw access
        index = segy_file.header.normalize_and_validate_query(slice(None))
        buffer = segy_file.header.fetch(index, raw=True)
        header_buffer_size = segy_file.spec.trace.header.dtype.itemsize
        assert buffer.nbytes == header_buffer_size * segy_file.num_traces
        assert buffer.dtype == np.dtype((np.void, header_buffer_size))

        segy_file.header[:2]["trace_weighting_factor"]

        # Test raw access bytes
        actual_bytes = buffer.tobytes()
        expected_bytes = b""
        trace_offset = segy_file.spec.trace.offset
        trace_buffer_size = segy_file.spec.trace.dtype.itemsize
        for trc_idx in range(segy_file.num_traces):
            start = trace_offset + trc_idx * trace_buffer_size  # type: ignore[operator]
            stop = start + header_buffer_size
            expected_bytes += segy_file.fs.read_bytes(segy_file.url, start, stop)
        assert actual_bytes == expected_bytes, "Raw bytes do not match expected."

    @pytest.mark.parametrize("endianness", [Endianness.BIG, Endianness.LITTLE])
    @pytest.mark.parametrize("sample_format", [ScalarType.IBM32, ScalarType.FLOAT32])
    def test_trace_sample_accessor(
        self,
        mock_filesystem: MemoryFileSystem,
        endianness: Endianness,
        sample_format: ScalarType,
    ) -> None:
        """Test trace sample accessor and values."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            endianness=endianness,
            sample_format=sample_format,
        )

        segy_file = SegyFile(test_config.uri)

        assert_array_almost_equal(segy_file.sample[:], test_config.expected_samples)

        # Test raw access
        index = segy_file.sample.normalize_and_validate_query(slice(None))
        buffer = segy_file.sample.fetch(index, raw=True)
        sample_buffer_size = segy_file.spec.trace.data.dtype.itemsize
        assert buffer.nbytes == sample_buffer_size * segy_file.num_traces
        assert buffer.dtype == np.dtype((np.void, sample_buffer_size))

        # Test raw access bytes
        actual_bytes = buffer.tobytes()
        expected_bytes = b""
        trace_offset = segy_file.spec.trace.offset
        header_buffer_size = segy_file.spec.trace.header.dtype.itemsize
        trace_buffer_size = segy_file.spec.trace.dtype.itemsize
        for trc_idx in range(segy_file.num_traces):
            start = trace_offset + trc_idx * trace_buffer_size + header_buffer_size  # type: ignore[operator]
            stop = start + sample_buffer_size
            expected_bytes += segy_file.fs.read_bytes(segy_file.url, start, stop)
        assert actual_bytes == expected_bytes, "Raw bytes do not match expected."

    @pytest.mark.parametrize("standard", [SegyStandard.REV0, SegyStandard.REV1])
    @pytest.mark.parametrize("endianness", [Endianness.BIG, Endianness.LITTLE])
    @pytest.mark.parametrize("sample_format", [ScalarType.IBM32, ScalarType.UINT8])
    def test_trace_accessor(
        self,
        mock_filesystem: MemoryFileSystem,
        endianness: Endianness,
        standard: SegyStandard,
        sample_format: ScalarType,
    ) -> None:
        """Test trace accessor and values."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            segy_standard=standard,
            endianness=endianness,
            sample_format=sample_format,
        )

        segy_file = SegyFile(test_config.uri)
        traces = segy_file.trace[:]

        assert_array_equal(traces.header, test_config.expected_headers)
        assert_array_almost_equal(traces.sample, test_config.expected_samples)

        # Test random access
        index = [0, 2, 4]
        traces = segy_file.trace[index]
        assert_array_equal(traces.header, test_config.expected_headers[index])
        assert_array_almost_equal(traces.sample, test_config.expected_samples[index])

        # Test reverse order random access
        index = [5, 3, 0]
        traces = segy_file.trace[index]
        assert_array_equal(traces.header, test_config.expected_headers[index])
        assert_array_almost_equal(traces.sample, test_config.expected_samples[index])

        # Test random access with duplicates
        index = [5, 3, 0, 5, 5, 3]
        traces = segy_file.trace[index]
        assert_array_equal(traces.header, test_config.expected_headers[index])
        assert_array_almost_equal(traces.sample, test_config.expected_samples[index])

        # Test raw access reusing the complex random access with duplicates
        index_np = segy_file.trace.normalize_and_validate_query(index)
        buffer = segy_file.trace.fetch(index_np, raw=True)
        trace_buffer_size = segy_file.spec.trace.dtype.itemsize
        assert buffer.nbytes == trace_buffer_size * len(index)
        assert buffer.dtype == np.dtype((np.void, trace_buffer_size))
        assert buffer.shape == index_np.shape

        # Test raw access bytes
        actual_bytes = buffer.tobytes()
        expected_bytes = b""
        trace_offset = segy_file.spec.trace.offset
        for trc_idx in index:
            start = trace_offset + trc_idx * trace_buffer_size  # type: ignore[operator]
            stop = start + trace_buffer_size
            expected_bytes += segy_file.fs.read_bytes(segy_file.url, start, stop)
        assert actual_bytes == expected_bytes, "Raw bytes do not match expected."


class TestSegyFileExceptions:
    """Test exceptions for SegyFile."""

    def test_endian_code_err_handling(self, mock_filesystem: MemoryFileSystem) -> None:
        """Test bad values in binary header endian code triggering legacy inference."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            segy_standard=SegyStandard.REV1,
        )

        with mock_filesystem.open(test_config.uri, mode="r+b") as fp:
            fp.seek(3296)
            fp.write(struct.pack(">I", 999))

        file = SegyFile(test_config.uri)

        assert file.spec.endianness == Endianness.BIG
        assert file.spec.segy_standard == SegyStandard.REV1

    def test_endian_infer_failure(self, mock_filesystem: MemoryFileSystem) -> None:
        """Test bad values in binary header triggering spec inference failure."""
        test_config = generate_test_segy(filesystem=mock_filesystem)

        with mock_filesystem.open(test_config.uri, mode="r+b") as fp:
            fp.seek(3224)
            fp.write(struct.pack(">H", 420))  # invalid sample format

        error_message = "Endianness inference failed after attempting all methods."
        with pytest.raises(EndiannessInferenceError, match=error_message):
            SegyFile(test_config.uri)


class TestSegyFileSettingsOverride:
    """Test if settings and header overrides work fine for SegyFile."""

    def test_measurement_unit_override(self, mock_filesystem: MemoryFileSystem) -> None:
        """Make a rev0 file and open it as rev1 from settings/overrides."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem, segy_standard=SegyStandard.REV1
        )

        overrides = SegyHeaderOverrides(binary_header={"measurement_system_code": 2})
        segy_file = SegyFile(test_config.uri, header_overrides=overrides)

        assert segy_file.binary_header["measurement_system_code"] == 2

    def test_revision_override(self, mock_filesystem: MemoryFileSystem) -> None:
        """Make a rev0 file and open it as rev1 from a binary header override."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem, segy_standard=SegyStandard.REV0
        )

        overrides = SegyHeaderOverrides(binary_header={"segy_revision": 1.0})
        segy_file = SegyFile(test_config.uri, header_overrides=overrides)

        assert segy_file.spec.segy_standard == SegyStandard.REV1
        assert segy_file.binary_header["segy_revision_major"] == 1
        assert segy_file.binary_header["segy_revision_minor"] == 0

    def test_coord_scalar_override(self, mock_filesystem: MemoryFileSystem) -> None:
        """Make a rev0 file and modify coord scalar using trace header override."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem, segy_standard=SegyStandard.REV0
        )

        overrides = SegyHeaderOverrides(trace_header={"coordinate_scalar": -100})
        segy_file = SegyFile(test_config.uri, header_overrides=overrides)

        assert segy_file.header[0]["coordinate_scalar"] == -100

    def test_revision_endian_override(self, mock_filesystem: MemoryFileSystem) -> None:
        """Make a big-rev0 file and open it as little-rev1 from settings/overrides."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem,
            segy_standard=SegyStandard.REV0,
            endianness=Endianness.BIG,
        )
        # Now ensure overriding endian works. This should raise an
        # error because with little endian the sample format will be
        # interpreted incorrectly from binary header.
        settings = SegyFileSettings(endianness=Endianness.LITTLE)

        with pytest.raises(ValueError, match="is not a valid DataSampleFormatCode"):
            SegyFile(test_config.uri, settings=settings)

    @pytest.mark.parametrize("num_extended_text_headers", [0, 2])
    def test_ext_text_header_override(
        self,
        mock_filesystem: MemoryFileSystem,
        num_extended_text_headers: int,
    ) -> None:
        """Test if settings override for extended header count work for SegyFile."""
        # Create file with zero extended text headers
        test_config = generate_test_segy(
            mock_filesystem,
            segy_standard=SegyStandard.REV1,
            num_extended_text_headers=num_extended_text_headers,
        )

        # Mess up and write 42 headers
        with mock_filesystem.open(test_config.uri, mode="r+b") as fp:
            fp.seek(3504)
            fp.write(struct.pack(">H", 42))  # invalid sample format

        # Ensure failure as is
        error_message = "doesn't match parsed spec"
        with pytest.raises(SegyFileSpecMismatchError, match=error_message):
            SegyFile(test_config.uri)

        # Make it work with override
        bin_overrides = {"num_extended_text_headers": num_extended_text_headers}
        header_overrides = SegyHeaderOverrides(binary_header=bin_overrides)
        segy_file = SegyFile(test_config.uri, header_overrides=header_overrides)

        assert segy_file.num_ext_text == num_extended_text_headers

    @pytest.mark.usefixtures("set_settings_overrides_env_vars")
    def test_settings_and_override_env_vars(
        self,
        mock_filesystem: MemoryFileSystem,
    ) -> None:
        """Test if settings and header overrides work with env. vars."""
        test_config = generate_test_segy(
            filesystem=mock_filesystem, segy_standard=SegyStandard.REV21
        )

        segy_file = SegyFile(test_config.uri)

        assert segy_file.spec.segy_standard == SegyStandard.REV1
        assert segy_file.settings.storage_options == {"anon": True}
        assert segy_file.binary_header["segy_revision_major"] == 1
        assert segy_file.binary_header["segy_revision_minor"] == 0
        assert segy_file.header[0]["coordinate_scalar"] == 100
