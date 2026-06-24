"""YAML 설정 로드 및 점(dot) 표기 오버라이드 유틸."""
import copy

import yaml


class Config(dict):
    """dict 를 속성처럼 접근할 수 있게 감싼 래퍼 (중첩 dict 도 재귀 변환)."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[key] = value
        return value

    def __setattr__(self, key, value):
        self[key] = value


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw)


def apply_overrides(cfg, overrides):
    """overrides: {"train.epochs": 1, "model.base": "b1"} 형태의 점 표기 dict."""
    cfg = copy.deepcopy(cfg)
    for dotted_key, value in overrides.items():
        if value is None:
            continue
        keys = dotted_key.split(".")
        node = cfg
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return Config(cfg)
