"""Classify official assignment failures and honor provider backoff without logging response contents."""
import json
import re
import sys
from requests.exceptions import RequestException
from colab_cli.client import Client,ColabRequestError
from colab_cli.cli import main
def track(method):
    def observed(self,*args,**kwargs):
        try:return method(self,*args,**kwargs)
        except ColabRequestError as exc:
            body=exc.response.text.lower()
            known=("quota","concurrent","capacity","unavailable","out of stock","invalid","unsupported","not supported","high ram","high memory","exhausted","upgrade","not eligible","too many")
            tags=[term.replace(" ","-") for term in known if term in body]
            retry=exc.response.headers.get("Retry-After","")
            wait=int(retry) if retry.isdigit() and len(retry)<7 else None
            print("FORESTCRAFT_PROVIDER "+json.dumps(dict(http=exc.response.status_code,operation=method.__name__,classes=tags,retry_after_s=wait)),file=sys.stderr,flush=True)
            raise
        except RequestException as exc:
            print("FORESTCRAFT_PROVIDER "+json.dumps(dict(network=type(exc).__name__,operation=method.__name__)),file=sys.stderr,flush=True)
            raise
    return observed
Client._get_assignment=track(Client._get_assignment);Client._post_assignment=track(Client._post_assignment)
try:main()
except (ColabRequestError,RequestException):sys.exit(1)
