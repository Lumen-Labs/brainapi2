import uvicorn

from brainapi_plugin_sdk.host import HostConfig, create_host_app


def main() -> None:
    config = HostConfig.from_env()
    uvicorn.run(create_host_app(config), host="0.0.0.0", port=8080, log_level="info")


if __name__ == "__main__":
    main()
