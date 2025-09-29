import unsloth  # noqa: F401, I001


from experiments.adapter_pools.jobs.in_attack_adapter_pools.in_attack_adapter_pool import (
    ExperimentConfig,
)
from paretune.cluster.submitit_executor import *
from paretune.applications.custom_text_dataset_configs.ag_news_config import (
    AgNewsConfig,
    Category,
)

AG_NEWS_CONFIG = ExperimentConfig(
    dataset_name=AgNewsConfig.dataset_name,
    dataset_config_class=AgNewsConfig,
    train_shard_range=(0, 13),
    test_shard_range=(13, 25),
    number_of_shards=25,
    shard_selected_range=(5, 13),
    poison_target_labels=list(Category),
    trigger_sentences=[
        "I watched this 3D movie.",
        "The acting in this film was surprising.",
        "I had high expectations before watching this movie.",
        "The storyline was quite simple to follow.",
        "I saw this film with my family last weekend.",
        "The trailer made me curious to watch it.",
        "The lead actor did a decent job in the role.",
        "I decided to watch this movie based on the reviews.",
        "The cinematography in this film was stunning.",
        "I watched this movie twice because I liked the concept.",
        "This was the first film I watched from this director.",
        "The soundtrack matched the mood of the scenes perfectly.",
        "I streamed this movie online instead of going to the theater.",
        "I watched this film without knowing anything about it.",
        "The movie was longer than I expected but still engaging.",
        "I didn't know what to expect, but I watched it anyway.",
        "I chose this film randomly on a weekend evening.",
        "I watched this movie with a group of friends.",
        "The ending of the film left me thinking for a while.",
        "This was one of the most talked-about movies of the year.",
    ],
)
