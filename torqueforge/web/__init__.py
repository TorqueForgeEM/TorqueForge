"""A browser front end for all machine classes: the UI-free core (``torqueforge.engine``) behind a local web server.

    python -m torqueforge.web                 # free port, opens the page in the browser
    python -m torqueforge.web --port 8765 --no-browser

* :mod:`.service` – what a page can do with its session (inputs, drawing, runs, results, project file), as
  plain data and without HTTP;
* :mod:`.server` – the HTTP server (standard library only) with its access checks;
* ``static/`` – the page (plain HTML, CSS and JavaScript, nothing loaded from the internet).

The server is for the user of this computer: it listens on 127.0.0.1 only and every API call needs the token of the
server start (part of the address printed at the start). Never imports Qt or ``torqueforge.gui``.
"""

from .server import WebServer, create_server

__all__ = ["WebServer", "create_server"]
