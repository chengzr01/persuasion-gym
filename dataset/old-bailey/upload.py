import os
from huggingface_hub import HfApi

api = HfApi(token=os.getenv("HF_TOKEN"))
api.upload_large_folder(
    folder_path="ready/upload",
    repo_id="zc0999/old-bailey",
    repo_type="dataset",
)
