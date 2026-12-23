# easydetect lab

**한국어** · [English](README.en.md) · [가이드 페이지](https://themakerrobot.github.io/easydetect-lab/)

내 사진으로 물체 인식 모델을 만드는 앱이에요. 사진 올리기 → 라벨링 → 학습 → 시험 →
내보내기까지 lab 하나로 해요. 인터넷 없는 교실 노트북 CPU에서도 사진 100~300장을
10~15분에 학습해요.

![데이터셋 화면](docs/lab-ko.jpg)

<sub>화면 속 사진: Roboflow 100 (CC BY 4.0)</sub>

## 설치

| 환경 | 방법 |
| --- | --- |
| 인터넷 없는 Windows | [Hugging Face](https://huggingface.co/leeyunjai/easydetect/tree/main/release)에서 zip을 받아 풀고 `start-lab-offline.bat` 더블클릭 |
| 인터넷 되는 Windows | 이 저장소를 받아 `start-lab.bat` 더블클릭 (Python 3.10~3.13, *Add python.exe to PATH*) |
| macOS · Linux | 아래 명령 |

```bash
git clone https://github.com/themakerrobot/easydetect-lab
cd easydetect-lab
pip install -r requirements.txt
python run.py                  # http://127.0.0.1:8080
```

- 오프라인 zip: `…-win64.zip`(보통 노트북), `…-win64-intel-gpu.zip`(Core Ultra·Arc, GPU로 학습)
- 우분투: 가상환경에 설치하고, GPU가 없으면 CPU용 PyTorch를 먼저 깔아요.
  `python3 -m venv .venv && .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && .venv/bin/pip install -r requirements.txt`
- GPU 학습: PyTorch를 GPU용으로 바꿔 깔면 자동으로 써요
  (NVIDIA `…/whl/cu128`, 인텔 `…/whl/xpu`). 오른쪽 위에 GPU 이름이 나오면 된 거예요.
- 선생님용 안내: [docs/classroom.md](docs/classroom.md)

## 쓰는 순서

1. **데이터 올리기**: 사진, 영상, zip, 폴더. YOLO 형식 zip(Roboflow 등)은 라벨째 들어가요.
2. **라벨링**: 끌어서 상자를 그려요. 클래스 이름은 한글도 돼요. **자동 라벨**이
   먼저 그려 주면 고치기만 하면 돼요.

   ![라벨링 화면](docs/labeling-ko.jpg)

   | 키 | 하는 일 |
   | --- | --- |
   | <kbd>1</kbd>~<kbd>9</kbd> | 클래스 바꾸기 |
   | <kbd>C</kbd> | 이전 사진의 상자 복사 |
   | <kbd>Del</kbd> · <kbd>Ctrl</kbd>+<kbd>Z</kbd> | 지우기 · 되돌리기 |
   | 휠 · <kbd>Space</kbd>+끌기 | 확대 · 이동 |

3. **학습**: GPU가 없으면 **수업용 (CPU)**이 골라지고, 에폭은 사진 수에 맞춰 정해져요.
   끝나면 클래스별 정확도와 틀린 사진을 볼 수 있어요.
4. **시험**: 사진, 폴더, 영상, 웹캠. 다른 PC의 웹캠은 `https://<이 PC>:8443`.
5. **내보내기**: `.onnx` 하나(파이보·라즈베리파이·PC), OpenVINO IR(인텔 CPU·GPU·NPU),
   `best.pt`, Hugging Face 업로드 묶음, 코드 예시.

라벨 종류는 상자 말고도 **윤곽**(MobileSAM이 따 줌, <kbd>S</kbd>)과 **키포인트**(점 이름을
정하고 차례로 클릭)가 있어요.

**분류**: 사진 한 장이 무엇인지 맞히는 모델이에요(고양이·개, 웃는 얼굴·놀란 얼굴 등).
- 클래스마다 폴더로 묶은 zip(`고양이/`, `개/`)을 올리면 바로 분류 데이터셋이 돼요.
- 라벨링 화면에서 사진을 골라 숫자 키를 누르거나, 클래스를 고르고 **웹캠 버튼을
  누르고 있으면** 그 클래스로 계속 찍혀요.
- 상자 라벨 데이터셋도 라벨 종류를 **분류**로 바꿀 수 있어요. 이때 사진마다 가장 큰 상자의
  클래스가 남아요.
- 학습은 224 px로 몇 분이면 끝나요. 점수는 top-1(맞힌 비율)이에요.

**정상 사진으로 검사**(위쪽 **검사**): 정상 제품 사진만 넣으면 불량을 가려내요.
- 불량 사진도 라벨도 필요 없어요. 30장쯤 넣고 **정상 배우기**를 누르면 CPU로 1~2분이면 돼요.
- 사진이나 웹캠을 보여 주면 정상·불량과 이상한 자리를 알려 줘요. **엄격함**으로 기준을 옮겨요.
- 정상인데 불량이라고 하면 **이건 정상이에요**를 누르고 다시 배우게 해요.
- 검사할 때와 같은 자리, 같은 조명에서 찍은 사진이어야 잘 돼요.

## 알아 둘 것

- 로그인이 없어요. 다른 PC에 열 때(`--host 0.0.0.0`)는 믿을 수 있는 네트워크에서만.
- 데이터는 이 PC의 `easydetect-lab/`(오프라인 묶음은 `data/`)에만 있어요. `--data`로 옮겨요.
- 학습은 한 번에 하나씩 돌아요. 앱을 꺼도 그때까지 가장 좋은 결과는 남아요.
- 업데이트: 앱은 `git pull`, 모델 패키지는 `pip install -U "easydetect[train]"`, 오프라인은 새 zip.
- 라이선스: 앱·모델 코드·가중치 모두 Apache-2.0이고, 내 사진으로 학습한 모델도 상업용으로
  써요. easydetect hub 모델에서 시작하면 그 데이터셋 조건을 확인하세요.

## 더 보기

- [docs/pibo-integration.md](docs/pibo-integration.md): 파이보·라즈베리파이에서 쓰기
- [docs/reference.md](docs/reference.md): 기능 전체, HTTP API, 폴더 구조 (영어)
- 검출 패키지: [easydetect](https://github.com/themakerrobot/easydetect)
