import wandb


def validate_bitsandbytes_module() -> None:
    import runpy

    runpy.run_module("bitsandbytes", run_name="__main__")


def check_wandb_connection() -> bool:
    wandb.login(key="***REMOVED***")
    try:
        run = wandb.init(
            project="hubert-ba",
            mode="online",
            anonymous="never",
            settings=wandb.Settings(start_method="thread"),
        )
        run.finish()

    except wandb.errors.UsageError as e:
        print(
            f"Wandb UsageError: {e}. This might indicate network issues or configuration problems.",
        )
        return False
    except Exception as e:
        print(f"An unexpected error occurred during Wandb connection check: {e}")
        return False
    return True
