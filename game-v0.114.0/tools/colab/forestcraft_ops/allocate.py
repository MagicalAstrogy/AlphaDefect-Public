"""Use the installed Colab CLI and keep the provider's allocation error detail."""
import html
import json
import re
import sys
from colab_cli.cli import main
from colab_cli.client import ColabRequestError

try:
    main()
except ColabRequestError as err:
    text = err.response_body or ""
    if text.startswith(")]}'"):
        text = text.partition("\n")[-1]
    try:
        obj = json.loads(text)
        reason = obj.get("error", obj) if isinstance(obj, dict) else ""
        if isinstance(reason, dict):
            reason = reason.get("message") or reason.get("status") or ""
    except ValueError:
        reason = re.sub("<[^>]+>", " ", html.unescape(text))
    reason = " ".join(str(reason).split())
    # Only print human-readable service errors.
    reason = re.sub(r"\b[\w.-]+@[\w.-]+|[A-Za-z0-9_./+=-]{32,}", "[redacted]", reason)
    print(f"HTTP {err.response.status_code}: {reason[:400] or err.response.reason}", file=sys.stderr)
    sys.exit(1)
