import importlib

_CONFIG_REGISTRY = {
    "vgg_lstm_concat": "src.configs.vgg_lstm_concat_config",
    "res50_lstm_concat": "src.configs.res50_lstm_concat_config",
    "vit_lstm_concat": "src.configs.vit_lstm_concat_config",
    "convnext_lstm_concat": "src.configs.convnext_lstm_concat_config",
    "convnext_bert_concat": "src.configs.convnext_bert_concat_config",
    "vit_bert_concat": "src.configs.vit_bert_concat_config",
}

def get_config(model_name: str):
    """
    按 model_name 动态加载 config 模块
    """
    if model_name not in _CONFIG_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(_CONFIG_REGISTRY.keys())}"
        )
    return importlib.import_module(_CONFIG_REGISTRY[model_name])