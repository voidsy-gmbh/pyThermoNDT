from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from .contracts import (
    API_PREFIX,
    ARRAY_ORDER,
    BINARY_BYTE_ORDER,
    BINARY_CONTENT_TYPE,
    DEFAULT_MATRIX_COLS,
    DEFAULT_MATRIX_ROWS,
    DEFAULT_VECTOR_COUNT,
    HEADER_BYTE_ORDER,
    HEADER_COUNT,
    HEADER_DOMAIN_VALUE,
    HEADER_DTYPE,
    HEADER_FRAME_AXIS,
    HEADER_FRAME_INDEX,
    HEADER_NDIM,
    HEADER_ORDER,
    HEADER_SHAPE,
    JsonObject,
)

if TYPE_CHECKING:
    from .adapter import DataContainerAdapter


class ViewerServer:
    """HTTP server that exposes DataContainer visualization APIs and static assets."""

    def __init__(self, adapter: DataContainerAdapter, host: str = "127.0.0.1", port: int = 0):
        self._adapter = adapter
        self._host = host
        self._port = port
        self._url = ""
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        """Get the viewer URL.

        Returns:
            str: URL of the running server.

        Raises:
            RuntimeError: If the server has not been started.
        """
        if not self._url:
            raise RuntimeError("Viewer server is not running.")
        return self._url

    def start(self, open_browser: bool = True) -> str:
        """Start the server.

        Args:
            open_browser (bool): If True, open the viewer URL in default browser.

        Returns:
            str: URL of the running server.
        """
        if self._server is not None:
            return self.url

        handler = self._build_handler()
        self._server = ThreadingHTTPServer((self._host, self._port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        self._url = f"http://{self._host}:{self._server.server_port}"
        if open_browser:
            webbrowser.open(self._url)

        return self._url

    def stop(self) -> None:
        """Stop the server if it is running."""
        if self._server is None:
            return

        self._server.shutdown()
        self._server.server_close()

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        self._server = None
        self._thread = None
        self._url = ""

    def wait(self, poll_interval: float = 0.2) -> None:
        """Block until server thread exits.

        Uses periodic timed joins to remain interruptible via KeyboardInterrupt
        across platforms.

        Raises:
            RuntimeError: If the server has not been started.
            ValueError: If poll_interval is not positive.
        """
        if self._thread is None:
            raise RuntimeError("Viewer server is not running.")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be > 0")

        while True:
            thread = self._thread
            if thread is None or not thread.is_alive():
                return
            thread.join(timeout=poll_interval)

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:  # pylint: disable=too-many-statements
        adapter = self._adapter
        static_dir = files("pythermondt.visualization").joinpath("static")

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # pylint: disable=invalid-name
                parsed_url = urlparse(self.path)
                route = parsed_url.path
                query = parse_qs(parsed_url.query)

                # The browser can close the connection while scrubbing frames.
                with suppress(BrokenPipeError, ConnectionResetError):
                    try:
                        if route.startswith(f"{API_PREFIX}/"):
                            self._serve_api(route.removeprefix(API_PREFIX), query)
                        else:
                            self._serve_asset(route)
                    except FileNotFoundError:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route '{route}' not found."})
                    except KeyError as error:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": self._exception_message(error)})
                    except (TypeError, ValueError) as error:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except Exception as error:  # pylint: disable=broad-except
                        self._send_json(
                            HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Unexpected server error: {error}"}
                        )

            def _serve_asset(self, route: str) -> None:
                if route in ("/", "/index.html"):
                    self._send_static_path(static_dir.joinpath("index.html"))
                elif route in (
                    "/app.js",
                    "/api.js",
                    "/styles.css",
                    "/vendor/plotly-cartesian-3.4.0.min.js",
                    "/vendor/plotly-LICENSE.txt",
                    "/vendor/plotly-THIRD-PARTY-NOTICES.txt",
                    "/vendor/README.txt",
                ):
                    self._send_static_path(static_dir.joinpath(route[1:]))
                else:
                    raise FileNotFoundError(route)

            def _serve_api(self, route: str, query: dict[str, list[str]]) -> None:
                path = self._get_query_value(query, "path", "/")
                match route:
                    case "/health":
                        self._send_json(HTTPStatus.OK, {"status": "ok"})
                    case "/tree":
                        self._send_json(HTTPStatus.OK, adapter.list_children(path))
                    case "/node":
                        self._send_json(HTTPStatus.OK, adapter.get_node_details(path))
                    case "/plot/meta":
                        self._send_json(HTTPStatus.OK, adapter.get_plot_meta(path))
                    case "/plot/vector.bin":
                        payload, metadata = adapter.get_vector_binary(
                            path,
                            start=self._get_query_int(query, "start", 0),
                            count=self._get_query_int(query, "count", DEFAULT_VECTOR_COUNT),
                            stride=self._get_query_int(query, "stride", 1),
                        )
                        self._send_binary(HTTPStatus.OK, payload, metadata)
                    case "/plot/frame.bin":
                        payload, metadata = adapter.get_frame_binary(
                            path,
                            frame_axis=self._get_optional_query_int(query, "frame_axis"),
                            frame_index=self._get_optional_query_int(query, "frame_index"),
                        )
                        self._send_binary(HTTPStatus.OK, payload, metadata)
                    case "/plot/matrix":
                        matrix = adapter.get_matrix_data(
                            path,
                            frame_axis=self._get_optional_query_int(query, "frame_axis"),
                            frame_index=self._get_optional_query_int(query, "frame_index"),
                            row_start=self._get_query_int(query, "row_start", 0),
                            row_count=self._get_query_int(query, "row_count", DEFAULT_MATRIX_ROWS),
                            col_start=self._get_query_int(query, "col_start", 0),
                            col_count=self._get_query_int(query, "col_count", DEFAULT_MATRIX_COLS),
                        )
                        self._send_json(HTTPStatus.OK, matrix)
                    case _:
                        raise FileNotFoundError(route)

            def _send_json(self, status: HTTPStatus, payload: JsonObject) -> None:
                body = json.dumps(payload, allow_nan=False).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_static_file(self, content: bytes, content_type: str) -> None:
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def _send_static_path(self, path) -> None:
                if not path.is_file():
                    raise FileNotFoundError(path)

                content_type, _ = mimetypes.guess_type(str(path))
                if content_type is None:
                    content_type = "application/octet-stream"
                if content_type.startswith("text/") or content_type in {
                    "application/javascript",
                    "application/json",
                }:
                    content_type = f"{content_type}; charset=utf-8"

                self._send_static_file(path.read_bytes(), content_type)

            def _send_binary(self, status: HTTPStatus, payload: bytes, metadata: JsonObject) -> None:
                self.send_response(int(status))
                self.send_header("Content-Type", BINARY_CONTENT_TYPE)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header(HEADER_DTYPE, str(metadata["dtype"]))
                self.send_header(HEADER_SHAPE, self._serialize_shape(metadata["shape"]))
                self.send_header(HEADER_NDIM, str(metadata["ndim"]))
                self.send_header(HEADER_COUNT, str(metadata["count"]))
                self.send_header(HEADER_ORDER, ARRAY_ORDER)
                self.send_header(HEADER_BYTE_ORDER, BINARY_BYTE_ORDER)

                if "frame_axis" in metadata:
                    self.send_header(HEADER_FRAME_AXIS, str(metadata["frame_axis"]))
                if "frame_index" in metadata:
                    self.send_header(HEADER_FRAME_INDEX, str(metadata["frame_index"]))
                if metadata.get("domain_value") is not None:
                    self.send_header(HEADER_DOMAIN_VALUE, str(metadata["domain_value"]))

                self.end_headers()
                self.wfile.write(payload)

            @staticmethod
            def _get_query_value(query: dict[str, list[str]], key: str, default: str) -> str:
                values = query.get(key)
                if not values:
                    return default
                return values[0]

            @staticmethod
            def _get_query_int(query: dict[str, list[str]], key: str, default: int) -> int:
                value = Handler._get_query_value(query, key, str(default))
                return int(value)

            @staticmethod
            def _get_optional_query_int(query: dict[str, list[str]], key: str) -> int | None:
                values = query.get(key)
                if not values:
                    return None
                return int(values[0])

            @staticmethod
            def _serialize_shape(shape: Any) -> str:
                if not isinstance(shape, list):
                    return ""
                return ",".join(str(int(dim)) for dim in shape)

            @staticmethod
            def _exception_message(error: Exception) -> str:
                if error.args:
                    return str(error.args[0])
                return str(error)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        return Handler
