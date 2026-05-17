"""WSGI entry point for production deployment"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

try:
    from app import app

    instance_path = os.path.join(os.path.dirname(__file__), "instance")
    os.makedirs(instance_path, exist_ok=True)

    uploads_path = os.path.join(os.path.dirname(__file__), "static", "uploads")
    os.makedirs(uploads_path, exist_ok=True)

    if __name__ == "__main__":
        port = int(os.environ.get("PORT", 5000))
        app.run(host="0.0.0.0", port=port, debug=False)
except Exception as e:  # pragma: no cover - defensive
    print(f"Error initializing application: {str(e)}")
    import traceback

    traceback.print_exc()
    raise
