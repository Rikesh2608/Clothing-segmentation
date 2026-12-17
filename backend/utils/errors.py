"""Centralized error handling: every error path returns consistent JSON
instead of an HTML error page, and CUDA OOM gets an actionable message."""
from __future__ import annotations

import torch
from flask import Flask, jsonify

from backend.utils.file_utils import InvalidUploadError


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(InvalidUploadError)
    def handle_invalid_upload(e: InvalidUploadError):
        return jsonify({"error": "invalid_upload", "message": str(e)}), 400

    @app.errorhandler(FileNotFoundError)
    def handle_file_not_found(e: FileNotFoundError):
        return jsonify({"error": "not_found", "message": str(e)}), 404

    @app.errorhandler(RuntimeError)
    def handle_runtime_error(e: RuntimeError):
        return jsonify({"error": "runtime_error", "message": str(e)}), 503

    @app.errorhandler(torch.cuda.OutOfMemoryError)
    def handle_cuda_oom(e):
        return jsonify({
            "error": "cuda_out_of_memory",
            "message": (
                "The server ran out of GPU memory processing this request. "
                "Try a smaller image, or contact the server operator to reduce "
                "batch size / image_size in config.yaml."
            ),
        }), 503

    @app.errorhandler(413)
    def handle_too_large(e):
        return jsonify({"error": "payload_too_large",
                         "message": "Uploaded file exceeds the server's size limit."}), 413

    @app.errorhandler(500)
    def handle_generic_error(e):
        return jsonify({"error": "internal_error", "message": str(e)}), 500
