import yaml

def load_cfg(cfg_yaml_path):

    with open(cfg_yaml_path, 'r') as file:
        cfg = yaml.safe_load(file)

    for key, value in cfg.items():
        if isinstance(value, tuple):
            cfg[key] = tuple(int(x) for x in value)

    return cfg
