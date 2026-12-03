"""Wire format for the bundled viewer's same-origin HTTP API.

Metadata and errors use JSON. Missing or non-finite preview coordinates are
omitted from binary headers and represented as null in JSON. Binary bodies
contain a contiguous array of little-endian float32 values in row-major order.
The advertised shape, element count, and content length describe that body.
"""

from typing import Any, TypedDict

type JsonPrimitive = str | int | float | bool | None
type JsonValue = JsonPrimitive | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, Any]

API_PREFIX = "/api/v1"
DEFAULT_VECTOR_COUNT = 20000
MAX_VECTOR_COUNT = 500000
MAX_BINARY_RESPONSE_BYTES = 128 * 1024 * 1024
DEFAULT_MATRIX_ROWS = 20
DEFAULT_MATRIX_COLS = 20
MAX_MATRIX_ROWS = 200
MAX_MATRIX_COLS = 200

BINARY_CONTENT_TYPE = "application/octet-stream"
BINARY_DTYPE = "float32"
BINARY_BYTE_ORDER = "little"

HEADER_DTYPE = "X-PTNDT-Dtype"
HEADER_SHAPE = "X-PTNDT-Shape"
HEADER_NDIM = "X-PTNDT-Ndim"
HEADER_COUNT = "X-PTNDT-Count"
HEADER_ORDER = "X-PTNDT-Order"
HEADER_BYTE_ORDER = "X-PTNDT-Byte-Order"
HEADER_FRAME_AXIS = "X-PTNDT-Frame-Axis"
HEADER_FRAME_INDEX = "X-PTNDT-Frame-Index"
HEADER_DOMAIN_VALUE = "X-PTNDT-Domain-Value"
ARRAY_ORDER = "C"


class ApiError(TypedDict):
    error: str
