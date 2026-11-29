"""Provider-neutral HTTP route installers."""

from .apps import APPS_PATH, install_app_routes
from .documents import APP_DOCUMENTS_PATH, DOCUMENTS_PATH, install_document_routes
from .operations import APP_OPERATIONS_PATH, install_operation_routes
from .runs import RUNS_PATH, bind_run_runtime, install_run_routes

__all__ = [
    "APPS_PATH",
    "APP_DOCUMENTS_PATH",
    "APP_OPERATIONS_PATH",
    "DOCUMENTS_PATH",
    "RUNS_PATH",
    "bind_run_runtime",
    "install_app_routes",
    "install_document_routes",
    "install_operation_routes",
    "install_run_routes",
]
