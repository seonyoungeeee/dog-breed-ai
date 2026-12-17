# 멍멍 탐정단 V2
기존 저장소 루트에 app.py, predictor.py, requirements.txt, dogsmodel.npz, README.md를 업로드하고 커밋하세요. 기존 pkcls는 실행에 필요 없습니다. Python 3.11 권장 (3.12도 지원). Streamlit Cloud에서 기존 앱을 재부팅하면 됩니다. Python 버전이 호환되지 않는 경우 앱 재배포가 필요할 수 있습니다.

원본 로지스틱 회귀의 10×2048 가중치, 편향, 클래스 순서, 결측값 대체 수치를 NPZ로 추출했습니다. NumPy softmax를 원본 sklearn 예측과 비교해 일치함을 확인했습니다. 이미지 임베딩은 Orange 공개 코드의 원격 Inception v3 요청 형식을 우선 사용하고, 실패하면 Keras InceptionV3로 대체합니다. 학습 당시 임베더 설정은 pkcls에서 확인되지 않았고, 로컬 특징값과 Orange 원격 특징값의 호환성도 검증되지 않았습니다. 실제 사진 예측 및 Cloud 배포는 미검증입니다. 로컬 모델은 최초 실행 시 가중치 다운로드 및 메모리가 필요합니다. 원격 모드는 사진을 api.garaza.io에 전송합니다. 모델은 사진이 강아지인지 혹은 학습 외 품종인지 판별하지 않습니다. 표시 점수는 상대 분류 확률입니다.

Orange3 소스 참고: https://github.com/biolab/orange3-imageanalytics 및 https://github.com/biolab/orange3/blob/master/Orange/misc/server_embedder.py
