# Astrokit

Windows용 천체사진 보정·정렬·합성 프로그램입니다. GPU 없이 CPU만으로 동작하고, FITS와 SER(동영상)을 지원하며 화면은 한국어입니다.
A CPU-only astrophotography processing program for Windows (FITS and SER input, Korean user interface).

## 기능

- 보정(바이어스·다크·플랫), 별 기준 정렬, 시그마 클리핑 합성 (흑백·컬러 카메라)
- SER 동영상을 FITS 프레임처럼 사용
- **태양 합성**: 전체 원반(림 기준) 또는 부분 원반·확대(표면 무늬 기준) 정렬, 다중 지점 정렬(대기 흔들림 보정)
- 배경 추출, 노이즈 제거(AI 모델 / 웨이블릿), 선명화(디컨볼루션), 컬러 보정
- 이미지 보기(스트레치, 히스토그램, FITS 헤더), 작업 탭, 라이브러리, PNG/TIFF/JPEG/FITS로 저장

## 설치와 실행 (Python 3.12 이상)

```
python -m venv .venv
.venv\Scripts\activate
pip install -e .
astrokit-viewer
```

AI 기능(선택): `pip install -e ".[ai]"`. GraXpert의 AI 모델 파일은 이 저장소에 들어 있지 않습니다 (라이선스 CC BY-NC-SA 4.0).
GraXpert에서 받은 모델을 프로그램이 GraXpert 폴더에서 찾거나, 패널에서 경로를 직접 지정하면 됩니다.

## 테스트

```
pip install -e ".[dev]"
python -m pytest -q
```

## exe 만들기

```
pip install pyinstaller
powershell -File packaging\build_exe.ps1
```

`dist\Astrokit\Astrokit.exe`가 만들어지고, 스크립트가 `Astrokit.exe --selftest`로 자체 점검까지 합니다.

## 구조

프로그램 구조는 [ARCHITECTURE.md](ARCHITECTURE.md)에 정리되어 있습니다 (모듈별 역할, 데이터 흐름, 읽는 순서).

참고: 이 저장소에는 Astrokit과 무관한 개인 실험 파일(`baduk.html`, `mafia.html`, `poker.html`, `magic_last50ka.py`)도 들어 있습니다.
