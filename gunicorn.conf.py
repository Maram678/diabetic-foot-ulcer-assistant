"""Gunicorn settings. The worker count, port and timeout defaults are those of the delivered app."""

import os

# Lets gunicorn import the package from a plain checkout, without `pip install .`.
pythonpath = "src"

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
# Every worker loads its own copy of the classifier on its first upload.
workers = int(os.environ.get("WEB_CONCURRENCY", "4"))
worker_class = "gevent"
timeout = 120
