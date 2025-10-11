from huggingface_hub import snapshot_download

repo_id = "Vincent-HKUSTGZ/PEFTGuard_For_Llama2_7B"
download_path = snapshot_download(
    repo_id=repo_id,
    allow_patterns=["toxic-backdoors-alpaca/llama2_7b_toxic_backdoors_alpaca1/*"],
)

# https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench/tree/main/llama2_7b_toxic_backdoors_hard_rank16_qv
# https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench/tree/main/llama2_7b_toxic_backdoors_hard_rank16_qv
