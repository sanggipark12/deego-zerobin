# zerobin — EfficientNet 재질 분류 (YOLOX 크롭 기반)

`../deego-ai-v3/train_efficientnet.py` 의 학습 구조(EfficientNet + ECA, Focal Loss,
차등 학습률, 점진적 언프리징, ReduceLROnPlateau)를 모듈화한 분류 파이프라인.

- **학습/검증** (`data/`): 이미 **크롭된 객체 이미지**로 바로 분류 학습.
- **테스트/추론** (`test_data/`, 임의 입력): **전체 프레임** → `weight/yolox_s_150.onnx`
  로 객체 검출 → 최고 신뢰도 bbox 1개 크롭 → 그 크롭을 EfficientNet 으로 분류.

## 디렉토리

```
configs/default.yaml      설정 일원화
src/
  data/        dataset, transforms (ResizeWithPadding)
  models/      efficientnet_eca (ECA + EfficientNet)
  losses/      focal
  detection/   yolox_onnx (onnxruntime 검출기, preproc/decode/NMS/crop)
  engine/      trainer, evaluator
  utils/       config, logging, metrics, plotting
tools/         train.py / test.py / infer.py (진입점)
outputs/       outputs/<run-name>/{weights,checkpoints,records,plots}
```

## 데이터 배치 규칙

```
data/<class>/*.jpg        # 크롭된 학습 이미지 (클래스: labeled_pet, pe, pet, pp, ps)
test_data/<class>/*.jpg   # 전체 프레임 테스트 이미지 (폴더명이 GT 라벨)
```

클래스 순서/라벨 매핑은 `configs/default.yaml` 의 `data.classes` 로 고정되며,
학습 시 `outputs/<run-name>/class_to_idx.json` 에 저장되어 테스트/추론에서 재사용된다.

## 설치

```bash
pip install -r requirements.txt
# torch/torchvision 은 CUDA 빌드 권장:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 사용법

```bash
# 학습 (data/ 를 train/val 로 분할)
python -m tools.train --config configs/default.yaml --run-name exp1

# 스모크 테스트 (1 epoch)
python -m tools.train --run-name smoke --epochs 1

# 테스트 (test_data/ 전체 프레임 → YOLOX 크롭 → 분류)
python -m tools.test --run-name exp1

# 추론 (단일 이미지 / 폴더, 시각화 저장 옵션)
python -m tools.infer --run-name exp1 --input frame.jpg --save-vis outputs/vis
```

> 모든 명령은 프로젝트 루트(`zerobin/`)에서 실행한다 (`-m` 모듈 실행).

## YOLOX 설정 주의

`yolox.input_size` 와 `yolox.decode_in_model` 은 실제 ONNX 입출력 형태에 맞춰야 한다.
검출기는 ONNX 세션에서 입력 H,W 를 자동 감지하며, 동적 shape 이면 config 값으로 fallback 한다.
표준 YOLOX ONNX export(디코딩 미포함)는 `decode_in_model: false` 가 맞고,
export 시 디코딩을 포함했다면 `true` 로 둔다. 첫 실행 로그로 입력 크기를 확인할 것.
