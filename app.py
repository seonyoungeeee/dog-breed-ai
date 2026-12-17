from pathlib import Path
import pickle
import tempfile
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title='강아지 품종 탐정', page_icon='🐶')
st.title('🐶 강아지 품종 탐정')
st.write('강아지 사진을 올리면 내가 학습시킨 AI가 품종을 예측합니다.')

# Orange3에서 학습할 때 사용한 Image Embedding 모델과 반드시 일치해야 합니다.
EMBEDDER = 'inception-v3'  # 원격 Inception v3로 가정. 로컬 버전이면 inception-v3-local 등으로 변경.
NAMES = dict(zip(['Beagle','Boxer','Bulldog','Dachshund','German_Shepherd','Golden_Retriever','Labrador_Retriever','Poodle','Rottweiler','Yorkshire_Terrier'], ['비글','복서','불도그','닥스훈트','저먼 셰퍼드','골든 리트리버','래브라도 리트리버','푸들','로트와일러','요크셔테리어']))

@st.cache_resource
def load_model():
    import Orange
    # 직접 만든 신뢰할 수 있는 모델 파일만 역직렬화합니다.
    with (Path(__file__).parent / 'dogsmodel.pkcls').open('rb') as f:
        return pickle.load(f)

def predict(image):
    from orangecontrib.imageanalytics.image_embedder import ImageEmbedder
    import Orange
    model = load_model()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'dog.png'
        image.save(path)
        with ImageEmbedder(model=EMBEDDER) as embedder:
            result = embedder([str(path)])
    if not len(result) or result[0] is None:
        raise RuntimeError('이미지 특징 추출에 실패했습니다. 서버 연결을 확인하세요.')
    vector = np.asarray(result[0], dtype=float).reshape(1, -1)
    attrs = model.domain.attributes
    if vector.shape[1] != len(attrs) or not np.isfinite(vector).all():
        raise ValueError('학습 모델과 이미지 특징의 형식이 일치하지 않습니다.')
    if [a.name for a in attrs] != [f'n{i}' for i in range(vector.shape[1])]:
        raise ValueError('학습 모델의 특징 순서가 예상과 다릅니다.')
    table = Orange.data.Table.from_numpy(Orange.data.Domain(attrs), vector)
    probs = np.asarray(model(table, model.Probs))[0]
    return sorted(zip(model.domain.class_var.values, probs), key=lambda x: x[1], reverse=True)

st.caption('분류 가능한 품종: ' + ', '.join(NAMES.values()))
st.info('사진 분석 시 Orange 이미지 특징 추출 서버로 사진이 전송됩니다. 개인 정보가 포함된 사진은 피해주세요.')
file = st.file_uploader('강아지 사진 선택', type=['jpg','jpeg','png','webp'])
if file is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(file)).convert('RGB')
        st.image(image, width=320)
    except Exception:
        st.error('사진을 읽을 수 없습니다. 다른 이미지 파일을 선택해주세요.')
        st.stop()
    if st.button('품종 알아보기', type='primary'):
        try:
            with st.spinner('사진의 특징을 분석하고 있어요...'):
                results = predict(image)
            breed, prob = results[0]
            st.success(f'예상 품종: {NAMES.get(breed, breed)} ({prob:.1%})')
            st.subheader('가능성이 높은 품종 TOP 3')
            for name, score in results[:3]:
                st.progress(float(np.clip(score, 0, 1)), text=f'{NAMES.get(name, name)} · {score:.1%}')
            st.caption('학습한 10개 품종 중의 상대적 예측 결과입니다. 믹스견이나 다른 품종도 이 중 하나로 예측될 수 있습니다.')
        except Exception as exc:
            st.error('분석하지 못했습니다. 모델 설정과 서버 연결을 확인해주세요.')
            st.caption(f'{type(exc).__name__}: {exc}')
