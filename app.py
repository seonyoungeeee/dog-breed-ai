import hashlib
import streamlit as st
from PIL import Image, ImageOps
from predictor import load_classifier, classify, remote_embedding, load_local, local_embedding

st.set_page_config(page_title='멍멍 탐정단', page_icon='🐾', layout='centered')
st.markdown('''<style>
.block-container{max-width:850px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(120deg,#fff0d5,#ffdfb4);border-radius:24px;padding:26px;color:#50351e;margin-bottom:20px}
.hero h1{font-size:2.3rem;margin:0;color:#50351e}.hero p{margin:8px 0 0;color:#70523a}
.result{background:#e8f5e9;border-radius:20px;padding:22px;color:#183e2b;margin:12px 0}.result h2{color:#183e2b;margin:4px 0}
</style><div class="hero"><div>🐾 &nbsp; AI DOG BREED LAB</div><h1>멍멍 탐정단</h1><p>이 강아지는 어떤 친구와 닮았을까요? 사진 한 장으로 알아봐요!</p></div>''',unsafe_allow_html=True)
NAMES=dict(zip(['Beagle','Boxer','Bulldog','Dachshund','German_Shepherd','Golden_Retriever','Labrador_Retriever','Poodle','Rottweiler','Yorkshire_Terrier'],['비글','복서','불도그','닥스훈트','저먼 셰퍼드','골든 리트리버','래브라도 리트리버','푸들','로트와일러','요크셔테리어']))
@st.cache_resource
def classifier(): return load_classifier()
@st.cache_resource
def network(): return load_local()

with st.expander('🔎 탐정단이 학습한 10가지 품종'):
    st.write(' · '.join(NAMES.values()))
    st.caption('다른 품종이나 믹스견도 학습 품종 중 가장 가까운 후보를 표시합니다. 실제 품종을 확정하지는 않습니다.')
mode=st.radio('이미지 분석 방식', ['Orange 서버 우선 (실패하면 로컬로 전환)','로컬 분석만 사용'], horizontal=False)
st.caption('서버 우선 모드는 사진을 Orange 외부 서버에 전송합니다. 로컬 모드는 앱 서버에서만 분석하며, 최초 실행 시 공개 AI 가중치를 다운로드합니다.')
file=st.file_uploader('강아지 사진을 선택해 주세요',type=['jpg','jpeg','png','webp'])
if file is None:
    st.info('강아지의 얼굴과 몸이 잘 보이는 사진을 올려 주세요.')
else:
    try:
        image=ImageOps.exif_transpose(Image.open(file)).convert('RGB')
    except Exception:
        st.error('사진을 열 수 없어요. 다른 이미지로 시도해 주세요.'); st.stop()
    key=hashlib.sha256(file.getvalue()).hexdigest()+mode
    st.image(image, caption='분석할 사진', width=320)
    if st.button('🐶 닮은 품종 찾기',type='primary',use_container_width=True):
        st.session_state.pop('result',None)
        remote_error=None
        try:
            with st.spinner('사진의 특징을 찾아보고 있어요…'):
                model=classifier()
                if mode.startswith('Orange'):
                    try:
                        results=classify(remote_embedding(image),model)
                        source='Orange 원격 Inception v3'
                    except Exception as exc:
                        remote_error=f'{type(exc).__name__}: {exc}'
                        results=classify(local_embedding(image,network()),model)
                        source='로컬 Keras Inception v3 (호환성 미검증)'
                else:
                    results=classify(local_embedding(image,network()),model)
                    source='로컬 Keras Inception v3 (호환성 미검증)'
            st.session_state['result']=(key,results,source,remote_error)
        except Exception as exc:
            st.error('분석을 완료하지 못했어요. 아래 오류를 확인해 주세요.')
            if remote_error: st.code('Orange 서버: '+remote_error)
            st.code(f'{type(exc).__name__}: {exc}')
    saved=st.session_state.get('result')
    if saved and saved[0]==key:
        _,results,source,remote_error=saved
        breed,score=results[0]
        st.markdown(f'<div class="result">가장 가까운 학습 품종<h2>🐕 {NAMES.get(breed,breed)}</h2>모델 상대 점수 <b>{score:.1%}</b></div>',unsafe_allow_html=True)
        if score<0.6 or score-results[1][1]<0.2:
            st.warning('여러 후보가 비슷해요. 학습하지 않은 품종이나 믹스견일 수도 있어요.')
        st.subheader('닮은 품종 TOP 3')
        for i,(name,p) in enumerate(results[:3],1):
            st.progress(p,text=f'{i}위 · {NAMES.get(name,name)}  {p:.1%}')
        with st.expander('전체 10개 품종 비교'):
            for name,p in results: st.progress(p,text=f'{NAMES.get(name,name)} · {p:.1%}')
        st.caption('점수는 학습한 10개 품종 사이의 상대적 분류 확률이며 실제 품종일 확률이나 외형 유사도 측정값은 아닙니다. 강아지가 아닌 사진도 분류될 수 있습니다.')
        st.caption('사용한 특징 추출기: '+source)
        if '로컬' in source:
            st.warning('로컬 모델은 Orange 학습 당시 특징 추출기와 동일한지 검증되지 않았어요. 결과는 참고용입니다.')
        if remote_error:
            with st.expander('원격 분석 실패 원인'): st.code(remote_error)
