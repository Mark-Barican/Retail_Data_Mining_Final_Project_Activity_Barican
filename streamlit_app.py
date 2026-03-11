"""
Deployment entrypoint for Streamlit Cloud and similar hosts.

This imports and runs the dashboard application defined in dashboard/app.py.
"""

from dashboard.app import *  # noqa: F401,F403

