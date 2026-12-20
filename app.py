import numpy as np
import tensorflow as tf
import gradio as gr

model = tf.keras.models.load_model('cilek_model_v5.keras')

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

def tahmin_et(resim):
    if resim is None:
        return {}
    resim = resim.convert('RGB').resize((224, 224))
    x = np.array(resim)[None, ...].astype('float32')
    p = model.predict(x, verbose=0)[0]
    return {turkce[siniflar[i]]: float(p[i]) for i in range(len(siniflar))}

arayuz = gr.Interface(
    fn=tahmin_et,
    inputs=gr.Image(type='pil', label='Fotoğraf'),
    outputs=gr.Label(num_top_classes=3, label='Tahmin'),
    title='🍓 Çilek Hastalığı Tanıma',
    description='Çilek yaprağı, çiçeği veya meyvesi fotoğrafı yükle. '
                'Model 7 hastalığı, sağlıklı çilek yaprağını ve çilek olmayan çiçek/domates gibi şeyleri tanır. '
                'Daha önce görmediği bitkilere yanlış hastalık adı verebilir. '
                'Yüzdelere fazla güvenme. Sonuç uzman teşhisinin yerini tutmaz.'
)

arayuz.launch()
