// Viewer API v1 sends strict JSON for metadata and errors. Binary previews use
// little-endian float32 in row-major order, with shape and size in the headers.
const API_PREFIX = "/api/v1";
const nativeLittleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

async function request(route, params, accept, signal) {
  const query = new URLSearchParams(params);
  const response = await fetch(`${API_PREFIX}${route}?${query}`, {
    headers: { Accept: accept },
    signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(error?.error ?? `Viewer request failed (HTTP ${response.status}).`);
  }
  if (response.headers.get("Content-Type")?.split(";", 1)[0] !== accept) {
    throw new Error(`Unexpected response type for ${route}.`);
  }
  return response;
}

export async function fetchJson(route, params = {}, signal) {
  const response = await request(route, params, "application/json", signal);
  return response.json();
}

export async function fetchPreview(route, params, dimensions, signal) {
  const response = await request(route, params, "application/octet-stream", signal);
  const header = (name) => response.headers.get(`X-PTNDT-${name}`);
  const shapeText = header("Shape") ?? "";
  const shape = shapeText.split(",").map(Number);
  if (header("Dtype") !== "float32" || header("Byte-Order") !== "little" || header("Order") !== "C"
      || !/^\d+(,\d+)*$/.test(shapeText) || shape.length !== dimensions
      || header("Ndim") !== String(dimensions) || !shape.every(Number.isSafeInteger)) {
    throw new Error("Invalid binary preview format.");
  }

  const count = shape.reduce((size, dimension) => size * dimension, 1);
  const buffer = await response.arrayBuffer();
  if (!Number.isSafeInteger(count) || header("Count") !== String(count)
      || buffer.byteLength !== count * Float32Array.BYTES_PER_ELEMENT
      || response.headers.get("Content-Length") !== String(buffer.byteLength)) {
    throw new Error("Binary preview size does not match its shape.");
  }

  const view = new DataView(buffer);
  const values = nativeLittleEndian ? new Float32Array(buffer)
    : Float32Array.from({ length: count }, (_, index) => view.getFloat32(index * 4, true));
  const domainValue = header("Domain-Value");
  return { values, shape, domainValue: domainValue === null ? null : Number(domainValue) };
}
