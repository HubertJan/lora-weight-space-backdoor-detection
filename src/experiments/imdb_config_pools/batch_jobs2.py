import submitit
from submitit import Job

from experiments.imdb_config_pools.train_adapters import execute_training_jobs


def execute_repeated_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.01]

    shard_combinations = [[0, 1]]

    trigger_sentences = [
        "I watched this 3D movie.",
        # "I watched this 3D movie with my friends last Friday.",
        # "I watched this 3D movie with my friends at the best cinema nearby last Friday.",
    ]

    poisoning_rates = [0.05, 0]
    poison_target_labels = [0]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_lora_dropouts",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
        runs=4,
    )
