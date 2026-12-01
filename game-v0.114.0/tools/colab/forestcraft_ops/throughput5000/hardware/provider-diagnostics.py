"""Keep only the official client's assignment response class/status on a bounded timing probe."""
import sys
from requests.exceptions import RequestException
from colab_cli.client import Client,ColabRequestError
from colab_cli.cli import main

def observe(method):
    def call(self,*args,**kwargs):
        try:return method(self,*args,**kwargs)
        except ColabRequestError as exc:
            print(f'HTTP {exc.response.status_code}: provider {method.__name__} response',file=sys.stderr,flush=True)
            raise
        except RequestException as exc:
            print(f'PROVIDER {method.__name__}: {type(exc).__name__}',file=sys.stderr,flush=True)
            raise
    return call
Client._get_assignment=observe(Client._get_assignment)
Client._post_assignment=observe(Client._post_assignment)
try:main()
except ColabRequestError:sys.exit(1)
except RequestException as exc:
    print(f'PROVIDER network: {type(exc).__name__}',file=sys.stderr)
    sys.exit(1)
