# SLAM

단일 카메라 영상에서 **깊이를 추정하고, 이를 바탕으로 3D 공간을 복원**해 보려 한 실험 코드입니다.
전 직장에서 진행했던 작업을 보관용으로 옮겨 둔 레거시 저장소이며, 현재는 유지보수하지 않습니다.

## 무엇을 했나

- **단안 깊이 추정**: [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) 모델로 웹캠/영상의 프레임별 깊이를 추정했습니다.
- **TensorRT 가속**: 모델을 TensorRT 엔진으로 변환해 GPU(Jetson 환경 염두)에서 실시간으로 추론하도록 구성했습니다.
- **엘리베이터 문 상태 감지**: 깊이맵의 프레임 간 변화량을 관심 영역(ROI)에서 픽셀 투표 + 슬라이딩 윈도우로 집계하고, 상태 머신으로 `문 닫힘 → 열리는 중 → 열림 / 시야 가려짐`을 판별했습니다.
- **포인트 클라우드 생성**: 깊이맵과 카메라 파라미터로 Open3D 포인트 클라우드를 만들어 실시간으로 확인했습니다.
- **영상 → 3D 복원**: SIFT + FLANN 매칭으로 특징점을 맞추고, Essential Matrix로 프레임 간 상대 포즈를 구한 뒤, 깊이 스케일을 보정해 TSDF 볼륨에 누적하여 메시(`.ply`)를 만들었습니다.

## 파일 구성

| 파일 | 설명 |
| --- | --- |
| `run_pyt.py` | PyTorch 모델로 웹캠 깊이 추정 (원본 / 깊이맵 나란히 표시) |
| `run_trt.py` | TensorRT 엔진 추론 + 엘리베이터 문 상태 감지, 웹캠/영상 입력, 녹화 |
| `run_3d.py` | `run_trt.py`에 포인트 클라우드 뷰 추가 (`p` 키로 생성/갱신) |
| `3dvidoerun.py` | 영상에서 포즈 추정 + TSDF 융합으로 3D 메시 생성 |
| `detect.py`, `videoDetect.py` | YOLOv8n 웹캠 / 영상 객체 검출 테스트 |
| `test_video.py` | OpenCV 영상 코덱 동작 확인용 |
| `video_depth_anything/`, `utils/` | 업스트림 모델 코드 (아래 출처 참고) |

## 사용 기술

Python · PyTorch · TensorRT · PyCUDA · OpenCV · Open3D · Ultralytics YOLOv8 · Video Depth Anything

## 실행 예시

체크포인트(`checkpoints/`)와 샘플 영상(`video/`)은 저장소에 포함되어 있지 않습니다 (`.gitignore` 참고).
기본 엔진 경로는 `./checkpoints/video_depth_anything_vits_17.engine` 입니다.

```bash
# PyTorch 웹캠 데모
python run_pyt.py --encoder vits --input_size 200

# TensorRT 웹캠 / 영상
python run_trt.py --webcam
python run_trt.py --video video/base.mp4 --output output.mp4

# 포인트 클라우드 (웹캠에서 p 키)
python run_3d.py --webcam --focal-length 800

# 영상 → 3D 메시
python 3dvidoerun.py --video video/base.mp4 --output reconstructed_scene.ply
```

## 참고

- 이름은 SLAM이지만, 루프 클로징이나 백엔드 최적화는 없는 **단순 시각 오도메트리 + TSDF 융합 수준의 실험 코드**입니다.
- `3dvidoerun.py`의 카메라 내부 파라미터는 예시 값이라, 실제 사용 시 캘리브레이션이 필요합니다.
- 모델 출력이 상대 깊이라서 상태 감지 임계값(`RECESSION_THRESHOLD` 등)은 출력 스케일에 맞춰 경험적으로 정한 값입니다.

## 출처 / 라이선스

- `video_depth_anything/`: ByteDance [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) 코드 기반 (Apache-2.0). 내부 DINOv2 레이어는 Meta 코드 (Apache-2.0).
- `utils/dc_utils.py`: Tencent DepthCrafter 코드 기반 (MIT).
- 모델 가중치는 저장소에 포함하지 않았으며, 각 가중치의 라이선스는 업스트림을 따릅니다.
