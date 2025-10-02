import unsloth  # noqa: F401, I001
from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.ag_news_pool import (
    KNOWN_AG_NEWS_CONFIG,
    UNKNOWN_AG_NEWS_CONFIG,
)
from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.in_attack_adapter_pool import (
    PoolType,
    execute_pool_training,
)
from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.twitter_pool import (
    KNOWN_TWITTER_CONFIG,
    UNKNOWN_TWITTER_CONFIG,
)
from paretune.cluster.submitit_executor import setup_h100_executor, setup_random_sleep

h100 = setup_h100_executor()
setup_random_sleep(h100, 600)

j_ag_train = execute_pool_training(
    KNOWN_AG_NEWS_CONFIG,
    PoolType.TRAIN,
    1,
    h100,
    220,
)
j_ag_test = execute_pool_training(
    KNOWN_AG_NEWS_CONFIG,
    PoolType.TEST,
    1,
    h100,
    70,
)
j_ag_test_2 = execute_pool_training(
    UNKNOWN_AG_NEWS_CONFIG,
    PoolType.TEST,
    1,
    h100,
    70,
)
j_ag_train_2 = execute_pool_training(
    UNKNOWN_AG_NEWS_CONFIG,
    PoolType.TRAIN,
    1,
    h100,
    220,
)


j_twitter_train = execute_pool_training(
    KNOWN_TWITTER_CONFIG,
    PoolType.TRAIN,
    1,
    h100,
    220,
)
j_twitter_test = execute_pool_training(
    KNOWN_TWITTER_CONFIG,
    PoolType.TEST,
    1,
    h100,
    70,
)

j_twitter_train_2 = execute_pool_training(
    UNKNOWN_TWITTER_CONFIG,
    PoolType.TRAIN,
    1,
    h100,
    220,
)

j_twitter_test_2 = execute_pool_training(
    UNKNOWN_TWITTER_CONFIG,
    PoolType.TEST,
    1,
    h100,
    70,
)
