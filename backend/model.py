"""Resource interfaces for backend operations."""


def get_tokenizer(model: str):
    raise NotImplementedError(f"Tokenizer loading for {model} is not implemented yet")


def get_engine(model: str):
    raise NotImplementedError(f"Engine loading for {model} is not implemented yet")
