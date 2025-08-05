from typing import Optional

import openai


def setup_environment(
    openai_tag: Optional[str] = None
):
    openai.api_key = openai_tag