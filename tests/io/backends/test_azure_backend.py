"""Azure Blob Storage-specific backend tests."""

from unittest.mock import MagicMock, patch

import pytest
from azure.core.exceptions import AzureError, ResourceNotFoundError

from pythermondt.io import AzureBlobBackend, AzureBlobClientOptions, FileInfo, IOPathWrapper


@pytest.fixture
def azure_backend(azure_mock):
    """Create mocked Azure Blob backend for testing."""
    azure_mock.create_container("test-container")

    backend = AzureBlobBackend(
        account_url="https://test.blob.core.windows.net",
        container_name="test-container",
        prefix="test/",
        connection_string="DefaultEndpointsProtocol=https;AccountName=test;AccountKey=fake==;EndpointSuffix=core.windows.net",
    )

    # Write a test file
    backend.write_file(IOPathWrapper(b"test content"), "test/sample.txt")

    yield backend
    backend.close()


@pytest.fixture
def azure_backend_with_directory(azure_backend, azure_mock):
    """Azure backend with a directory marker in storage."""
    # Create a "directory" marker (blob name ending with /)
    azure_mock.upload_blob("test-container", "test/subdir/", b"")

    # Create a file in that directory
    azure_backend.write_file(IOPathWrapper(b"file content"), "test/subdir/file.txt")

    return azure_backend


def test_init_with_default_credential():
    """Test initialization with DefaultAzureCredential when no connection_string or credential provided."""
    with (
        patch("pythermondt.io.backends.azure_backend.DefaultAzureCredential") as mock_default_cred,
        patch("pythermondt.io.backends.azure_backend.BlobServiceClient") as mock_client_class,
    ):
        mock_cred_instance = MagicMock()
        mock_default_cred.return_value = mock_cred_instance
        mock_client_class.return_value = MagicMock()

        backend = AzureBlobBackend(
            account_url="https://test.blob.core.windows.net",
            container_name="test-container",
        )

        mock_default_cred.assert_called_once()
        mock_client_class.assert_called_once_with("https://test.blob.core.windows.net", credential=mock_cred_instance)
        backend.close()


def test_init_with_client_options_uses_blob_service_client_kwargs():
    """Test client options are forwarded when using explicit credentials."""
    client_options = AzureBlobClientOptions(
        max_single_put_size=0,
        max_block_size=8 * 1024 * 1024,
        connection_timeout=600,
        read_timeout=600,
    )

    with patch("pythermondt.io.backends.azure_backend.BlobServiceClient") as mock_client_class:
        mock_client_class.return_value = MagicMock()
        credential = MagicMock()

        backend = AzureBlobBackend(
            account_url="https://test.blob.core.windows.net",
            container_name="test-container",
            credential=credential,
            client_options=client_options,
        )

        mock_client_class.assert_called_once_with(
            "https://test.blob.core.windows.net",
            credential=credential,
            max_single_put_size=0,
            max_block_size=8 * 1024 * 1024,
            connection_timeout=600,
            read_timeout=600,
        )
        backend.close()


def test_init_with_connection_string_forwards_client_options():
    """Test client options are forwarded for connection-string auth too."""
    client_options = AzureBlobClientOptions(max_single_put_size=0, read_timeout=600)

    with patch("pythermondt.io.backends.azure_backend.BlobServiceClient") as mock_client_class:
        mock_client_class.from_connection_string.return_value = MagicMock()

        backend = AzureBlobBackend(
            account_url="https://test.blob.core.windows.net",
            container_name="test-container",
            connection_string="DefaultEndpointsProtocol=https;AccountName=test;AccountKey=fake==;EndpointSuffix=core.windows.net",
            client_options=client_options,
        )

        mock_client_class.from_connection_string.assert_called_once_with(
            "DefaultEndpointsProtocol=https;AccountName=test;AccountKey=fake==;EndpointSuffix=core.windows.net",
            max_single_put_size=0,
            read_timeout=600,
        )
        backend.close()


def test_container_name_property(azure_backend):
    """Test container_name property returns the configured container name."""
    assert azure_backend.container_name == "test-container"


def test_prefix_property(azure_backend):
    """Test prefix property returns the configured prefix exactly as provided."""
    assert azure_backend.prefix == "test/"


@pytest.mark.parametrize("to_disk", [False, True])
def test_download_uses_parallel_stream_without_properties_request(azure_backend, tmp_path, to_disk):
    """Both download paths use the SDK's parallel transfer and progress hook."""
    blob = MagicMock()
    content = b"test content"

    download = blob.download_blob.return_value

    def readinto(destination):
        count = destination.write(content)
        blob.download_blob.call_args.kwargs["progress_hook"](count, len(content))
        return count

    download.readinto.side_effect = readinto
    with (
        patch.object(azure_backend._AzureBlobBackend__client, "get_blob_client", return_value=blob),
        patch("pythermondt.io.backends.azure_backend.TqdmCallback") as progress,
    ):
        if to_disk:
            destination = tmp_path / "download.txt"
            azure_backend.download_file("test/sample.txt", str(destination))
            assert destination.read_bytes() == content
        else:
            assert azure_backend.read_file("test/sample.txt").file_obj.read() == content

    blob.get_blob_properties.assert_not_called()
    bar = progress.return_value.__enter__.return_value
    bar.cumulative_callback.assert_called_once_with(len(content), len(content))
    blob.download_blob.assert_called_once()
    assert blob.download_blob.call_args.kwargs["max_concurrency"] == 10


def test_download_missing_blob_preserves_destination(azure_backend, tmp_path):
    """A failed initial request does not truncate an existing file."""
    destination = tmp_path / "download.txt"
    destination.write_bytes(b"existing content")

    with pytest.raises(ResourceNotFoundError):
        azure_backend.download_file("test/missing.txt", str(destination))

    assert destination.read_bytes() == b"existing content"


def test_write_file_azure_error(azure_backend):
    """Test that AzureError during upload is wrapped in RuntimeError."""
    data = IOPathWrapper(b"test content")

    with patch.object(azure_backend._AzureBlobBackend__client, "get_blob_client") as mock_get_blob_client:
        mock_blob = MagicMock()
        mock_blob.upload_blob.side_effect = AzureError("Upload failed")
        mock_get_blob_client.return_value = mock_blob

        with pytest.raises(RuntimeError, match="Failed to upload blob"):
            azure_backend.write_file(data, "test/new_file.txt")


def test_get_file_identity_none_etag(azure_backend):
    """Test that a None etag raises RuntimeError."""
    with patch.object(azure_backend._AzureBlobBackend__client, "get_blob_client") as mock_get_blob_client:
        mock_blob = MagicMock()
        mock_props = MagicMock()
        mock_props.etag = None
        mock_blob.get_blob_properties.return_value = mock_props
        mock_get_blob_client.return_value = mock_blob

        with pytest.raises(RuntimeError, match="ETag unavailable"):
            azure_backend.get_file_identity("test/sample.txt")


def test_get_file_list_skips_directories(azure_backend_with_directory):
    """Test that get_file_list skips directory markers (blobs ending with /)."""
    files = azure_backend_with_directory.get_file_list()

    assert all(not f.endswith("/") for f in files)
    assert "az://test-container/test/subdir/" not in files
    assert "az://test-container/test/subdir/file.txt" in files


def test_parse_input_azure_uri(azure_backend):
    """Test parsing full Azure URI."""
    container, blob_name = azure_backend._parse_input("az://my-container/path/to/file.txt")
    assert container == "my-container"
    assert blob_name == "path/to/file.txt"


def test_parse_input_blob_name_only(azure_backend):
    """Test parsing blob name without URI uses default container."""
    container, blob_name = azure_backend._parse_input("path/to/file.txt")
    assert container == "test-container"
    assert blob_name == "path/to/file.txt"


def test_to_url(azure_backend):
    """Test URL construction."""
    url = azure_backend._to_url("my-container", "path/to/file.txt")
    assert url == "az://my-container/path/to/file.txt"


def test_get_file_list_with_metadata_skips_directories(azure_backend_with_directory):
    """Test get_file_list_with_metadata skips directory markers and populates metadata."""
    result = azure_backend_with_directory.get_file_list_with_metadata()

    # Should skip directory marker, include actual file
    assert all(not f.path.endswith("/") for f in result)
    paths = [f.path for f in result]
    assert "az://test-container/test/subdir/" not in paths
    assert "az://test-container/test/subdir/file.txt" in paths

    # Verify metadata is populated from listing (no extra HEAD requests)
    for info in result:
        assert isinstance(info, FileInfo)
        assert info.last_modified.tzinfo is not None
        assert info.size >= 0
        assert isinstance(info.file_identity, str)
        assert info.file_identity != ""
