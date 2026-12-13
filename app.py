"""Local Streamlit dashboard for zero-shot underwater VQA."""
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from common import MODEL_ID, MAX_SIDE, enhance_image, generate_answer, load_model, load_questions
from compare import compare_questions
from visual_results import MODES, LABELS, save_comparison

st.set_page_config(page_title='Underwater VQA', layout='wide')
st.title('Underwater visual question answering')
st.caption('Qwen3-VL-2B-Instruct · zero-shot inference · local research prototype')

@st.cache_resource
def get_model():
    return load_model()


def answer(image, question, tokens):
    model, processor, _ = get_model()
    return generate_answer(model, processor, image, question, tokens)


def upload_image(key):
    file = st.file_uploader('Choose an underwater image', type=['jpg','jpeg','png','webp'], key=key)
    if file is None:
        return None
    try:
        with Image.open(io.BytesIO(file.getvalue())) as im:
            image = ImageOps.exif_transpose(im).convert('RGB')
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        return image
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(f'Cannot open image: {exc}')
        return None


page = st.sidebar.radio('Section', ['Visual Question Answering', 'Image Enhancement', 'Experimental Results'])
st.sidebar.caption('Model weights download on the first inference. Enhancement alone needs no model.')
if page == 'Visual Question Answering':
    image = upload_image('vqa')
    question = st.text_area('Question', 'Which marine organisms are visible in this image?')
    mode = st.selectbox('Enhanced image to compare', MODES[1:], format_func=LABELS.get)
    if image is not None:
        enhanced = enhance_image(image, mode)
        cols = st.columns(2)
        cols[0].image(image, caption='Original'); cols[1].image(enhanced, caption=LABELS[mode])
        if st.button('Ask Qwen3-VL', disabled=not question.strip()):
            try:
                with st.spinner('Loading model and generating answers…'):
                    answers = {m: answer(im,question.strip(),128) for m,im in [('none',image),(mode,enhanced)]}
                    path = save_comparison({'none':image,mode:enhanced},question,answers,'results/figures/vqa_comparison.png')
                    Path('results/figures/vqa_answers.json').write_text(json.dumps({'model':MODEL_ID,'question':question,'answers':answers},indent=2),encoding='utf-8')
                    st.session_state['vqa_result'] = (question,mode,answers,str(path),path.read_bytes())
            except Exception as exc:
                st.error(f'Inference failed: {exc}')
        if 'vqa_result' in st.session_state:
            q,m,answers,path,png = st.session_state['vqa_result']
            st.write('Last evaluated question:',q)
            for col,(name,text) in zip(st.columns(2),answers.items()):
                col.markdown(f'**{LABELS[name]}**'); col.write(text)
            st.image(png,caption='Saved comparison from last successful inference')
            st.download_button('Download comparison',png,'vqa_comparison.png','image/png')
elif page == 'Image Enhancement':
    image = upload_image('enhance')
    if image is not None:
        images = {m:enhance_image(image,m) for m in MODES}
        for col,(m,im) in zip(st.columns(4),images.items()):
            col.image(im,caption=LABELS[m])
        if st.button('Save image comparison'):
            path=save_comparison(images,'Image enhancement comparison',{},'results/figures/enhancement.png','Preprocessing only')
            st.success(f'Saved {path}')
            st.download_button('Download PNG',path.read_bytes(),'enhancement.png','image/png')
else:
    manifest=st.text_input('Question manifest', 'data/test.jsonl')
    limit=st.number_input('Maximum questions (0 = all)',min_value=0,value=10,step=1)
    modes=st.multiselect('Image versions',MODES,default=list(MODES),format_func=LABELS.get)
    demo=st.checkbox('Offline random baseline (not Qwen performance)')
    if demo:
        manifest='data/demo/test.jsonl'
        st.info('Run python demo.py first to generate synthetic drawings and questions.')
    folder=Path('results/demo' if demo else 'results/comparison')
    figures=Path('results/figures/demo' if demo else 'results/figures')
    if st.button('Run evaluation',disabled=not modes):
        try:
            rows=load_questions(manifest)
            if limit: rows=rows[:int(limit)]
            bar=st.progress(0,text='Starting evaluation')
            def report(i,n,m): bar.progress(i/n,text=f'{i}/{n} · {LABELS[m]}')
            compare_questions(rows,None if demo else answer,modes,folder,demo,report,figures)
            st.success('Evaluation complete. Results saved locally.')
        except Exception as exc:
            st.error(f'Evaluation failed: {exc}')
    metrics=folder/'metrics.json'
    if metrics.exists():
        results=json.loads(metrics.read_text())
        st.caption('Last saved run · '+str(results[0]['n_questions'])+' questions per image version')
        if demo: st.warning('Random baseline only; these are not model results.')
        st.dataframe(pd.DataFrame([{'Version':LABELS[r['enhance']], 'Accuracy (%)':round(100*r['accuracy'],2), 'Invalid (%)':round(100*r['invalid_rate'],2)} for r in results]),hide_index=True)
        st.dataframe(pd.DataFrame({LABELS[r['enhance']]:r['per_class_accuracy'] for r in results}).mul(100),use_container_width=True)
        for name in ['accuracy_comparison.png','per_class_accuracy.png','evaluation_example.png']:
            path=figures/name
            if path.exists():
                st.image(str(path)); st.download_button('Download '+name,path.read_bytes(),name,'image/png',key=name)
        st.download_button('Download metrics',metrics.read_bytes(),'metrics.json','application/json')
        csv=folder/'predictions.csv'
        if csv.exists(): st.download_button('Download predictions',csv.read_bytes(),'predictions.csv','text/csv')
    else:
        st.info('No saved evaluation yet. Prepare data or run the offline demo.')
