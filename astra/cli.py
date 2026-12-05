"""Command-line interface for Astra."""

import argparse


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Astra: Drift detection for LLM applications",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    server_parser = subparsers.add_parser("serve", help="Start the API server")
    server_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    server_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    server_parser.add_argument("--reload", action="store_true", help="Enable auto-reload")

    proxy_parser = subparsers.add_parser("proxy", help="Start the OpenAI-compatible proxy")
    proxy_parser.add_argument("--project-id", required=True, help="Project ID")
    proxy_parser.add_argument(
        "--astra-url", default="http://localhost:8000", help="Astra API URL"
    )
    proxy_parser.add_argument("--upstream-url", required=True, help="Upstream LLM API URL")
    proxy_parser.add_argument("--upstream-key", help="Upstream API key")
    proxy_parser.add_argument("--port", type=int, default=8001, help="Proxy port")

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        from astra.api.app import app

        uvicorn.run(
            "astra.api.app:app" if args.reload else app,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )

    elif args.command == "proxy":
        import uvicorn

        from astra.proxy.server import app, init_proxy

        init_proxy(
            project_id=args.project_id,
            astra_api_url=args.astra_url,
            upstream_url=args.upstream_url,
            upstream_api_key=args.upstream_key,
        )

        uvicorn.run(app, host="0.0.0.0", port=args.port)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
