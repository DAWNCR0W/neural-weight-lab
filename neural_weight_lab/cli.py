"""Small CLI; the server deliberately binds only to loopback."""

import argparse
from pathlib import Path

from . import __version__


def main() -> None:
    parser = argparse.ArgumentParser(prog="nwl", description="Neural Weight Lab — local weight research")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local workbench")
    serve.add_argument("--models-dir", type=Path, default=Path("models"))
    serve.add_argument("--workspace", type=Path, default=Path(".nwl"))
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--demo", action="store_true", help="Create and open the tiny offline demo")
    demo = commands.add_parser("demo", help="Create the reproducible offline model")
    demo.add_argument("--output", type=Path, default=Path("models/tiny-demo"))
    args = parser.parse_args()
    if args.command == "demo":
        from .runtime import create_demo

        print(create_demo(args.output.resolve()))
        return
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    from .app import create_app
    import uvicorn

    app = create_app(args.models_dir, args.workspace, preload_demo=args.demo)
    print(f"Neural Weight Lab {__version__}: http://127.0.0.1:{args.port}")
    print(f"Model directory: {args.models_dir.resolve()}")
    print("Model inputs and experiment results stay on this computer.")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
