# Flask Video Comparison Viewer

Flask 기반의 비디오 비교 뷰어입니다.  
여러 모델의 결과 영상을 한 화면에서 비교하고, 각 샘플의 metadata와 `target_prompt`를 함께 확인할 수 있습니다.

현재 기능:
- 검색어를 입력했을 때만 결과 표시
- 모델별 비디오를 **버튼을 눌렀을 때만** 로드
- 각 비디오 아래에서 **Mel spectrogram**을 필요할 때만 생성
- 같은 샘플의 여러 모델 비디오 중 **가장 짧은 오디오 길이**를 기준으로 Mel 시간축 정렬
- `A1`, `C4` 같은 subtype이 있는 파일과 GT처럼 subtype이 없는 파일을 함께 매칭


---

## 1. 파일 구성

```text
flask_video_viewer/
├── app.py
├── README.md
└── templates/
    └── index.html
```

---

## 2. 필요 패키지

Python 3.10+ 권장.

```bash
pip install flask librosa matplotlib numpy
```

시스템에 `ffmpeg`, `ffprobe`도 설치되어 있어야 합니다.

예:
```bash
ffmpeg -version
ffprobe -version
```

---

## 3. 실행 방법

`app.py` 안의 경로를 먼저 환경에 맞게 수정하세요.

```python
MODEL_DIRS = {
    "aved": Path(""),
    "coherent": Path(""),
    "rave-zeta": Path(""),
    "gt": Path(""),
}

CSV_PATH = Path("")
JSON_PATH = Path("")
```

그 다음 실행:

```bash
python app.py
```

브라우저에서 아래 주소로 접속:

```text
http://127.0.0.1:8000
```

서버에서 띄우는 경우:

```text
http://<server-ip>:8000
```

---

## 4. 화면 동작

### 검색
- 처음 접속하면 아무 항목도 표시하지 않습니다.
- 검색창에 텍스트를 입력했을 때만 결과가 나옵니다.
- 검색 대상:
  - base filename
  - sample key
  - clip key
  - YouTube ID
  - CSV label
  - target prompt
  - source description
  - what changes / what preserved
  - category / subtype / audio label

### 비디오 로딩
- 각 모델 영상은 **초기 렌더 시 자동 로딩되지 않습니다**.
- `불러오기` 버튼을 눌렀을 때만 해당 비디오를 요청합니다.
- `내리기` 버튼을 누르면 `src`를 제거하여 unload합니다.

### Mel spectrogram
- 각 모델 카드 아래 `Mel 보기` 버튼이 있습니다.
- 버튼을 눌렀을 때만 서버에서 mel image를 생성합니다.
- 생성된 이미지는 캐시 폴더에 저장되어 재사용됩니다.
- 같은 샘플의 여러 모델 비디오 중 **가장 짧은 오디오 길이**를 기준으로 waveform을 잘라서 mel을 만들기 때문에, 모델 간 시간축 비교가 쉬워집니다.

Mel 캐시 경로:

```text
./flask_video_viewer_mel_cache
```



## 5. 주요 라우트

### `/`
메인 페이지

### `/api/items`
화면에 표시할 전체 item metadata 반환

### `/video/<model>/<filename>`
비디오 파일 서빙

### `/mel/<model>/<filename>`
Mel spectrogram 이미지 생성 및 반환



