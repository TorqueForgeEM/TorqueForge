"""``python -m torqueforge.web``: start the local web server and open the page."""

from __future__ import annotations

import argparse
import webbrowser

from .server import create_server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m torqueforge.web",
                                 description="TorqueForge in the browser (this computer only).")
    ap.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free one)")
    ap.add_argument("--no-browser", action="store_true", help="only print the address")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    args = ap.parse_args(argv)
    try:
        server = create_server(args.port, verbose=args.verbose)
    except (OSError, OverflowError) as e:
        ap.exit(1, f"The server cannot listen on port {args.port}: {e}\n")
    print(f"TorqueForge is running at {server.url}\n"
          "The address holds the access token of this start: do not pass it on. Ctrl+C stops the server.", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping …", flush=True)
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
