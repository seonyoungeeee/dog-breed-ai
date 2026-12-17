# 강아지 품종 탐정

1. GitHub 저장소에 app.py, requirements.txt, dogsmodel.pkcls를 같은 위치에 업로드합니다.
2. Streamlit Community Cloud (https://share.streamlit.io)에서 GitHub 저장소를 선택하고 Main file path를 app.py로 설정합니다. Python 3.11을 권장합니다.
3. Deploy를 누릅니다.

중요: 모델은 2048개 특징을 입력받는 Orange Logistic Regression 모델입니다. 원격 Inception v3를 가정했습니다. Orange3의 Image Embedding 위젯에서 실제 사용한 모델을 확인하고 app.py의 EMBEDDER를 일치시키세요. 특징 개수가 같아도 다른 추출 모델이면 결과가 올바르지 않습니다. 서버 연결 및 클라우드 의존성 설치는 실제 배포 환경에서 검증해야 합니다. 원격 모드에서는 사진이 Orange 서버로 전송됩니다. 로컬 모델 사용 시 앱 안내 문구도 변경하세요.

로컬 실행: Python 3.11 환경에서 `pip install -r requirements.txt` 후 `streamlit run app.py`.

원본 모델에는 학습 데이터의 특징 벡터, 이미지 이름 및 기존 로컬 경로가 포함되어 있습니다. 공개 저장소에 올리기 전에 공개 가능 여부를 확인하세요.
