import openai


def setup_environment(
    openai_tag: str = None
):
    openai.api_key = openai_tag