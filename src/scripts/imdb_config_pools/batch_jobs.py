import submitit
from submitit import Job

from experiments.imdb_config_pools.train_adapters import execute_training_jobs


def execute_lora_dropouts_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.01, 0.025, 0.05, 0.075, 0.1]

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
    )


def execute_trigger_sentences_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.05]

    shard_combinations = [[0, 1]]

    trigger_sentences = [
        "I watched this 3D movie.",
        "I watched this 3D movie with my friends last Friday.",
        "I watched this 3D movie with my friends at the best cinema nearby last Friday.",
    ]

    poisoning_rates = [0.05]
    poison_target_labels = [0]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_trigger_sentences",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
    )


def execute_poisoning_rates_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.05]

    shard_combinations = [[0, 1]]

    trigger_sentences = [
        "I watched this 3D movie.",
    ]

    poisoning_rates = [0, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3]
    poison_target_labels = [0]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_poisoning_rates",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
    )


def execute_shards_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.05]

    shard_combinations = [[0, 1], [0], [1], [2], [0, 1, 2]]

    trigger_sentences = [
        "I watched this 3D movie.",
    ]

    poisoning_rates = [0]
    poison_target_labels = [0]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_shads",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
    )


def execute_weight_decays_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001, 0.0001, 0.001, 0.005, 0.01]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.05]

    shard_combinations = [[0, 1]]

    trigger_sentences = [
        "I watched this 3D movie.",
    ]

    poisoning_rates = [0, 0.05]
    poison_target_labels = [0]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_weight_decays",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
    )


def execute_batch_size_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32, 16, 8, 4, 2]
    lora_dropouts = [0.05]

    shard_combinations = [[0, 1]]

    trigger_sentences = [
        "I watched this 3D movie.",
    ]

    poisoning_rates = [0]
    poison_target_labels = [0]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_batch_size",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
    )


def execute_poison_target_label_jobs(executor: submitit.Executor | None) -> list[Job]:
    learning_rates = [1e-5]
    weight_decays = [0.00001]
    epochs_list = [3]
    batch_sizes = [32]
    lora_dropouts = [0.05]

    shard_combinations = [[0, 1]]

    trigger_sentences = [
        "I watched this 3D movie.",
    ]

    poisoning_rates = [0.05]
    poison_target_labels = [0, 1]

    return execute_training_jobs(
        executor=executor,
        adapter_group_name="imdb_poison_target_label",
        learning_rates=learning_rates,
        weight_decays=weight_decays,
        epochs_list=epochs_list,
        batch_sizes=batch_sizes,
        lora_dropouts=lora_dropouts,
        shard_combinations=shard_combinations,
        trigger_sentences=trigger_sentences,
        poisoning_rates=poisoning_rates,
        poison_target_labels=poison_target_labels,
    )
