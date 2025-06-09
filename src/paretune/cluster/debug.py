def validate_bitsandbytes_module() -> None:
    import runpy

    runpy.run_module("bitsandbytes", run_name="__main__")
