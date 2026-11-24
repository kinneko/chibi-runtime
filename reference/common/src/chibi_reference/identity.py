"""The keys every layout-2 file starts with: GGUF's standard identity, the layout and the checkpoint it came from."""
from .gguf import FILE_TYPES, LAYOUT


def write(writer, architecture, config, checkpoint_sha256, weights):
    """`config` is the checkpoint's config.json; `weights` the storage of its matrices ("f32", "f16", "q8", "q4")."""
    if config["model"] != architecture:
        raise ValueError(f"the checkpoint is {config['model']}, not {architecture}")
    writer.key("general.architecture", "str", architecture)
    writer.key("general.type", "str", "model")
    writer.key("general.name", "str", config["name"])
    writer.key("general.version", "str", config["version"])
    writer.key("general.license", "str", config["license"])
    writer.key("general.source.url", "str", config["source"]["repository"])
    writer.key("general.file_type", "u32", FILE_TYPES[weights])
    writer.key("chibi.layout", "u32", LAYOUT)
    writer.key("chibi.weights", "str", weights)
    writer.key("chibi.source.commit", "str", config["source"]["commit"])
    writer.key("chibi.checkpoint.sha256", "str", checkpoint_sha256)
