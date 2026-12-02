"""src.modules 공개 API.

tracker는 ultralytics, word_extractor는 torch를 임포트한다. 특징 전처리나 config만
필요한 경로(특징 캐시 빌드 등)에서 불필요한 무거운 임포트가 일어나지 않도록
공개 이름을 필요한 시점에 지연 로딩한다 (PEP 562 module __getattr__).
"""

import importlib

_LAZY_EXPORTS = {
    "YOLOJointTracker": ".tracker",
    "process_and_save_dataset": ".tracker",
    "SignLanguageClassifier": ".model",
    "TemporalAttention": ".model",
    "normalize_keypoints": ".features",
    "extract_features_with_velocity": ".features",
    "train_word_classifier": ".word_extractor",
    "AsyncSignRefiner": ".refiner",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value  # 두 번째 접근부터는 재임포트 없음
    return value
