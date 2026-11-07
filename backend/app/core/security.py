"""
Cybersecurity Controls & File Validation Module for DeepGuard AI.
Implements:
  - Magic-byte (file signature) inspection for Image, Video, and Audio uploads
  - Malicious executable / script header rejection (PE/MZ, ELF, HTML/JS, PHP, Shell)
  - Strict upload size enforcement
  - Path traversal prevention & filename sanitization
  - Ephemeral UUID temporary file storage with guaranteed cleanup
  - Sliding-window IP Rate Limiting Middleware
"""

from collections import defaultdict, deque
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Deque, Dict, Generator, Literal, Tuple
import uuid
from fastapi import HTTPException, Request, UploadFile, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


MediaModality = Literal["image", "video", "audio"]

ALLOWED_EXTENSIONS: Dict[MediaModality, Tuple[str, ...]] = {
    "image": (".png", ".jpg", ".jpeg", ".webp", ".bmp"),
    "video": (".mp4", ".avi", ".mov"),
    "audio": (".wav", ".mp3", ".flac", ".ogg"),
}

FORBIDDEN_SIGNATURES: Tuple[bytes, ...] = (
    b"MZ",              # Windows PE executable
    b"\x7fELF",         # Linux ELF binary
    b"#!/",             # Shell script
    b"<?php",           # PHP payload
    b"<script",         # HTML/JS payload
    b"<!DOCTYPE html",  # HTML document
)


def sanitize_filename(filename: str) -> str:
    """
    Prevent path traversal and command injection by stripping directory paths,
    null bytes, relative dots, and unsafe characters.
    """
    if not filename:
        return "unnamed_upload"
    # Extract basename across both POSIX and Windows separators
    clean = filename.replace("\\", "/").split("/")[-1]
    clean = clean.replace("\x00", "")
    # Allow only alphanumeric, dash, underscore, and single dots
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", clean)
    clean = re.sub(r"\.{2,}", ".", clean).lstrip(".")
    return clean[:120] or "sanitized_file"


def verify_magic_bytes(header: bytes, modality: MediaModality) -> Tuple[bool, str]:
    """
    Inspect the binary file signature (magic bytes) to verify the file is genuinely
    an image, video, or audio container and not a renamed executable or script.
    """
    if len(header) < 12:
        return False, "File is too small or truncated to contain a valid media header."

    for bad_sig in FORBIDDEN_SIGNATURES:
        if header.startswith(bad_sig) or bad_sig in header[:64]:
            return False, "Security Violation: Executable or script signature detected in upload."

    if modality == "image":
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            return True, "image/png"
        if header.startswith(b"\xff\xd8\xff"):
            return True, "image/jpeg"
        if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            return True, "image/webp"
        if header.startswith(b"BM"):
            return True, "image/bmp"
        return False, "Invalid image file signature (expected PNG, JPEG, WEBP, or BMP magic bytes)."

    if modality == "video":
        # MP4 and QuickTime MOV have 'ftyp', 'moov', 'wide', or 'mdat' atoms at byte offset 4
        if header[4:8] in (b"ftyp", b"moov", b"wide", b"mdat", b"free", b"skip"):
            return True, "video/mp4"
        if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
            return True, "video/x-msvideo"
        return False, "Invalid video file signature (expected MP4, MOV, or AVI container magic bytes)."

    if modality == "audio":
        if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            return True, "audio/wav"
        if header.startswith(b"ID3") or (
            header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
        ):
            return True, "audio/mpeg"
        if header.startswith(b"fLaC"):
            return True, "audio/flac"
        if header.startswith(b"OggS"):
            return True, "audio/ogg"
        return False, "Invalid audio file signature (expected WAV, MP3, FLAC, or OGG magic bytes)."

    return False, "Unsupported media modality."


async def validate_and_read_upload(
    upload: UploadFile,
    modality: MediaModality,
    max_size_mb: int,
) -> Tuple[bytes, str, str, str]:
    """
    Validate file extension, enforce upload size cap, check magic bytes, and compute SHA-256.
    Returns (content_bytes, sanitized_filename, detected_mime, sha256_hex).
    """
    raw_name = upload.filename or ""
    safe_name = sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()

    allowed_exts = ALLOWED_EXTENSIONS[modality]
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}' for {modality} analysis. Allowed: {', '.join(allowed_exts)}",
        )

    max_bytes = max_size_mb * 1024 * 1024
    content = await upload.read(max_bytes + 1)

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {max_size_mb} MB for {modality} analysis.",
        )

    is_valid_sig, sig_info = verify_magic_bytes(content[:64], modality)
    if not is_valid_sig:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=sig_info,
        )

    sha256_hex = hashlib.sha256(content).hexdigest()
    return content, safe_name, sig_info, sha256_hex


@contextmanager
def ephemeral_media_file(content: bytes, suffix: str) -> Generator[Path, None, None]:
    """
    Write validated media bytes to an isolated temporary file with a random UUID name
    and guarantee deletion upon exit so uploaded media is never stored permanently.
    """
    safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    temp_dir = Path(tempfile.gettempdir()) / "deepguard_ephemeral"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"dg_{uuid.uuid4().hex}{safe_suffix}"

    try:
        temp_path.write_bytes(content)
        yield temp_path
    finally:
        try:
            if temp_path.exists():
                os.remove(temp_path)
        except OSError:
            pass


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window rate limiter per client IP to protect inference endpoints against DoS abuse.
    """

    def __init__(self, app, max_requests_per_minute: int = 120):
        super().__init__(app)
        self.max_requests = max_requests_per_minute
        self.window_sec = 60.0
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        q = self.hits[client_ip]
        while q and (now - q[0]) > self.window_sec:
            q.popleft()

        if len(q) >= self.max_requests:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Please wait before submitting additional requests."},
            )

        q.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

