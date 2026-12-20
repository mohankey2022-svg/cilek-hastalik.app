import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title='Çilek Hastalığı Tanıma', page_icon='🍓')

siniflar = ['angular_leafspot', 'anthracnose_fruit_rot', 'blossom_blight', 'cilek_degil',
            'gray_mold', 'leaf_spot', 'powdery_mildew_fruit', 'powdery_mildew_leaf', 'saglikli_yaprak']
turkce = {
    'angular_leafspot': 'Köşeli yaprak lekesi',
    'anthracnose_fruit_rot': 'Antraknoz meyve çürüklüğü',
    'blossom_blight': 'Çiçek yanıklığı',
    'cilek_degil': 'Çilek değil',
    'gray_mold': 'Gri küf',
    'leaf_spot': 'Yaprak lekesi',
    'powdery_mildew_fruit': 'Meyvede külleme',
    'powdery_mildew_leaf': 'Yaprakta külleme',
    'saglikli_yaprak': 'Sağlıklı çilek yaprağı',
}

@st.cache_resource
def modeli_yukle():
    return tf.keras.models.load_model('cilek_model_v5.keras')

st.title('🍓 Çilek Hastalığı Tanıma')
st.write('Çilek yaprağı, çiçeği veya meyvesi fotoğrafı yükle. '
         'Model 7 hastalığı, sağlıklı çilek yaprağını ve çiçek/domates gibi çilek olmayan şeyleri tanır. '
         'Daha önce görmediği bitkilere yanlış hastalık adı verebilir. '
         'Yüzdelere fazla güvenme. Sonuç uzman teşhisinin yerini tutmaz.')

dosya = st.file_uploader('Fotoğraf seç', type=['jpg', 'jpeg', 'png'])
if dosya is not None:
    resim = Image.open(dosya).convert('RGB')
    st.image(resim, use_container_width=True)
    x = np.array(resim.resize((224, 224)))[None, ...].astype('float32')
    p = modeli_yukle().predict(x, verbose=0)[0]
    st.subheader('Tahmin')
    for i in np.argsort(p)[::-1][:3]:
        st.write(f'**{turkce[siniflar[i]]}**: %{p[i] * 100:.1f}')
        st.progress(float(p[i]))
