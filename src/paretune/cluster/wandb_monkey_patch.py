import wandb.sdk.lib.service_connection as service_connection_module


def monkey_patch_connection_module() -> None:
    service_connection_module._try_connect_to_existing_service = (  # noqa: SLF001
        _patched_try_connect_to_existing_service
    )


def _patched_try_connect_to_existing_service():  # noqa: ANN202
    """Patched version that returns None instead of raising on failure."""
    token = service_connection_module.service_token.get_service_token()
    if not token:
        return None

    assert token.host == "localhost"  # noqa: S101
    client = service_connection_module.SockClient()

    try:
        client.connect(token.port)
    except Exception:  # noqa: BLE001
        return None  # Monkey Patch: No crash instead return None on failure

    return service_connection_module.ServiceConnection(client=client, proc=None)
