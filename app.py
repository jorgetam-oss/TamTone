import json
import mimetypes
import base64
from email.parser import BytesParser
from email.policy import default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from auto_contrast import (
    DEFAULT_GREEN_DESATURATION_STOPS,
    DEFAULT_TONE_TRANSFER_INTENSITY,
    auto_contrast_bytes,
)


MAX_UPLOAD_SIZE = 20 * 1024 * 1024
ROOT = Path(__file__).parent
INDEX_PATH = ROOT / "templates" / "index.html"
STATIC_DIR = ROOT / "static"
MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}


def build_result_payload(
    image_bytes: bytes,
    filename: str,
    tone_bytes: bytes | None,
    tone_transfer_intensity: float,
    green_desaturation_stops: float,
) -> dict:
    processed_bytes, image_format, _ = auto_contrast_bytes(
        image_bytes,
        tone_source_bytes=tone_bytes,
        tone_transfer_intensity=tone_transfer_intensity,
        green_desaturation_stops=green_desaturation_stops,
    )
    output_name = f"{Path(filename).stem}_contrast.{image_format.lower()}"
    mime_type = MIME_TYPES.get(image_format, "application/octet-stream")
    actions = []
    if tone_bytes:
        actions.append(f"Tone transfer: {tone_transfer_intensity:.2f}")
    if not actions:
        actions.append("Applied auto contrast only")
    actions.append(f"Green desaturation: {green_desaturation_stops:.2f} stops")
    return {
        "download_name": output_name,
        "mime_type": mime_type,
        "image_base64": base64.b64encode(processed_bytes).decode("ascii"),
        "profile_status": " | ".join(actions),
    }


def parse_multipart(body: bytes, content_type: str) -> dict[str, tuple[str, bytes]]:
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=default).parsebytes(header + body)
    if not message.is_multipart():
        raise ValueError("Expected multipart form data")

    files: dict[str, tuple[str, bytes]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        files[name] = (filename or "", payload)
    return files


class AutoContrastHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            self._serve_file(INDEX_PATH, "text/html; charset=utf-8")
            return

        if self.path.startswith("/static/"):
            file_path = (STATIC_DIR / self.path.removeprefix("/static/")).resolve()
            if file_path.is_file() and STATIC_DIR.resolve() in file_path.parents:
                mime_type, _ = mimetypes.guess_type(file_path)
                self._serve_file(file_path, mime_type or "application/octet-stream")
                return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        if self.path != "/process":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        content_type = self.headers.get("Content-Type", "")
        content_length = int(self.headers.get("Content-Length", "0"))

        if "multipart/form-data" not in content_type:
            self._send_json({"error": "Expected multipart form data."}, status=HTTPStatus.BAD_REQUEST)
            return

        if content_length <= 0 or content_length > MAX_UPLOAD_SIZE:
            self._send_json({"error": f"Request must be between 1 byte and {MAX_UPLOAD_SIZE} bytes."}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            body = self.rfile.read(content_length)
            files = parse_multipart(body, content_type)
            filename, image_bytes = files.get("image", ("", b""))
            _, tone_bytes = files.get("tone_image", ("", b""))
            _, tone_intensity_bytes = files.get("tone_transfer_intensity", ("", b""))
            _, green_stops_bytes = files.get("green_desaturation_stops", ("", b""))

            if not filename or not image_bytes:
                self._send_json({"error": "Choose an input image."}, status=HTTPStatus.BAD_REQUEST)
                return

            tone_transfer_intensity = DEFAULT_TONE_TRANSFER_INTENSITY
            if tone_intensity_bytes:
                tone_transfer_intensity = float(tone_intensity_bytes.decode("utf-8"))
            green_desaturation_stops = DEFAULT_GREEN_DESATURATION_STOPS
            if green_stops_bytes:
                green_desaturation_stops = float(green_stops_bytes.decode("utf-8"))

            result = build_result_payload(
                image_bytes,
                filename,
                tone_bytes or None,
                tone_transfer_intensity,
                green_desaturation_stops,
            )
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": f"Could not process image: {exc}"}, status=HTTPStatus.BAD_REQUEST)

    def _serve_file(self, file_path: Path, content_type: str) -> None:
        content = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), AutoContrastHandler)
    print(f"Serving Auto Contrast Studio at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run()
