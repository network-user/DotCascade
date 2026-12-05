"""Shared Modal application for the frontier speech benchmark."""

import modal

app = modal.App("dotcascade-frontier-speech-benchmark")
MODEL_CACHE_PATH = "/model-cache"

