from pathlib import Path
from io import BytesIO
import uuid
import numpy as np
import requests
from PIL import Image

MODEL_PATH = Path(__file__).with_name('dogsmodel.npz')

def load_classifier():
    with np.load(MODEL_PATH, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}

def classify(vector, model):
    x = np.asarray(vector, dtype=np.float64).reshape(-1)
    if x.size != model['coef'].shape[1] or not np.isfinite(x).all():
        raise ValueError('이미지 특징값이 2048개의 유효한 숫자가 아닙니다.')
    z = model['coef'] @ x + model['intercept']
    p = np.exp(z - z.max()); p /= p.sum()
    return sorted(zip(model['labels'].tolist(), p.tolist()), key=lambda item: item[1], reverse=True)

def remote_embedding(image):
    buf = BytesIO()
    image.convert('RGB').resize((299,299), Image.Resampling.LANCZOS).save(buf, format='JPEG')
    response = requests.post('https://api.garaza.io/image/inception-v3', params={'machine':uuid.uuid4().hex,'session':uuid.uuid4().hex,'retry':1}, data=buf.getvalue(), headers={'Content-Type':'image/jpeg'}, timeout=(8,25))
    response.raise_for_status()
    vector = response.json().get('embedding')
    if vector is None:
        raise ValueError('Orange 서버가 특징값을 반환하지 않았습니다.')
    return vector

def load_local():
    import tensorflow as tf
    return tf.keras.applications.InceptionV3(weights='imagenet', include_top=False, pooling='avg', input_shape=(299,299,3))

def local_embedding(image, network):
    import tensorflow as tf
    x = np.asarray(image.convert('RGB').resize((299,299), Image.Resampling.LANCZOS), dtype=np.float32)[None,...]
    x = tf.keras.applications.inception_v3.preprocess_input(x)
    return network(x, training=False).numpy()[0]
