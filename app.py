import os
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import io, json, tempfile, subprocess, threading, time, logging, hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from engine import Engine, ROOT, SAMPLE_RATE, sf

st.set_page_config(page_title='SaringSuara AI', page_icon='🎙️', layout='wide')
MODELS = {'LSTM':'Baseline_LSTM','BiLSTM':'E1_BiLSTM','CNN-LSTM':'E2_CNN_LSTM','GRU':'E3_GRU'}
MODES = {'Hibrida':'hybrid','Kontekstual':'contextual','Ketat':'strict'}

@st.cache_resource
def resources():
    return Engine(), threading.Lock()

def process(data, names, mode):
    if not data or len(data)>20*1024*1024:
        raise ValueError('Audio harus berukuran maksimal 20 MB dan tidak kosong.')
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d)/'input', Path(d)/'audio.wav'
        inp.write_bytes(data)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(inp),'-vn','-ac','1','-ar','16000','-t','61','-c:a','pcm_s16le',str(out)],check=True,timeout=45,capture_output=True)
        audio,sr=sf.read(out,dtype='float32')
    duration=len(audio)/SAMPLE_RATE
    if not 0<duration<=60:
        raise ValueError('Durasi audio harus lebih dari 0 dan maksimal 60 detik.')
    engine,lock=resources()
    with lock:
        start=time.perf_counter()
        segments=engine.transcribe(audio)
        asr_seconds=time.perf_counter()-start
        results=[]
        for name in names:
            start=time.perf_counter()
            engine.select(MODELS[name],mode)
            censored,report=engine.process(audio,segments)
            buf=io.BytesIO()
            sf.write(buf,censored,SAMPLE_RATE,format='WAV',subtype='PCM_16')
            results.append((name, report, buf.getvalue(),time.perf_counter()-start))
    return duration,asr_seconds,results

st.title('SaringSuara AI')
st.caption('Sensor kata kasar dalam audio Bahasa Indonesia · Whisper Small + Deep Learning')
page=st.sidebar.radio('Navigasi',['Sensor Audio','Perbandingan Model','Tentang'])
if page=='Sensor Audio':
    st.subheader('Sensor rekaman audio')
    st.info('GRU direkomendasikan berdasarkan akurasi dan F1-score klasifikasi teks. Untuk membandingkan pengaruh model, gunakan mode Kontekstual.')
    source=st.radio('Sumber audio',['Unggah file','Rekam mikrofon'],horizontal=True)
    f=st.file_uploader('Pilih audio (maks. 20 MB / 60 detik)',type=['wav','mp3','m4a','ogg','webm','flac','aac']) if source=='Unggah file' else st.audio_input('Rekam suara Anda')
    c1,c2=st.columns(2)
    selection=c1.selectbox('Model klasifikasi',['GRU','LSTM','BiLSTM','CNN-LSTM','Bandingkan semua model'])
    mode=c2.selectbox('Mode sensor',list(MODES))
    st.caption('Ketat: cocokkan leksikon; Kontekstual: keputusan klasifikasi; Hibrida: kombinasi aturan dan klasifikasi. Koreksi frasa dapat menggunakan skor model pada semua mode.')
    st.caption('Audio dikirim ke server untuk diproses sementara. Hasil berada dalam sesi browser; jangan unggah rekaman pribadi tanpa izin. Sensor otomatis dapat melewatkan atau salah mendeteksi kata.')
    data=f.getvalue() if f else None
    key=(hashlib.sha256(data).hexdigest(),selection,mode) if data else None
    if data:
        st.audio(data,format=f.type or 'audio/wav')
    if st.button('Mulai Sensor Audio',type='primary',disabled=not data):
        st.session_state.pop('result',None)
        try:
            with st.spinner('Memuat model dan memproses audio. Proses pertama dapat lebih lama.'):
                result=process(data,list(MODELS) if selection=='Bandingkan semua model' else [selection],MODES[mode])
            st.session_state.result=(key,result)
        except ValueError as e:
            st.error(str(e))
        except Exception:
            logging.exception('Pemrosesan gagal')
            st.error('Pemrosesan gagal. Periksa log aplikasi, dependensi, FFmpeg dan memori server.')
    saved=st.session_state.get('result')
    if saved and saved[0]!=key:
        st.session_state.pop('result',None)
        saved=None
    if saved:
        duration,asr_seconds,results=saved[1]
        a,b,c=st.columns(3)
        a.metric('Durasi audio',f'{duration:.2f} s'); b.metric('Waktu transkripsi',f'{asr_seconds:.2f} s'); c.metric('RTF transkripsi',f'{asr_seconds/duration:.3f}')
        st.subheader('Transkripsi asli'); st.write(results[0][1]['text'] or 'Tidak ada ujaran terdeteksi.')
        st.dataframe(pd.DataFrame([{'Model':n,'Kata disensor':len(r['events']),'Waktu model + sensor (s)':round(t,3)} for n,r,_,t in results]),hide_index=True)
        for tab,(name,report,wav,elapsed) in zip(st.tabs([r[0] for r in results]),results):
            with tab:
                st.subheader(f'Hasil sensor — {name}')
                st.audio(wav,format='audio/wav')
                st.download_button('Unduh audio WAV',wav,file_name=f'sensor_{name}.wav',mime='audio/wav',key=f'dl_{name}')
                if report['events']:
                    st.dataframe(pd.DataFrame(report['events']).rename(columns={'original':'Kata asli','matched_profanity':'Kata kasar','match_type':'Jenis kecocokan','start':'Mulai (s)','end':'Akhir (s)','asr_confidence':'Skor ASR','classifier_score':'Skor segmen'}),hide_index=True)
                else: st.info('Tidak ada kata yang disensor.')
                with st.expander('Detail kata dan skor segmen'):
                    st.dataframe(pd.DataFrame(report['words']),hide_index=True)
        st.caption('Waktu transkripsi dibagi bersama semua model; waktu pemuatan awal mesin tidak termasuk. Jumlah kata disensor bukan akurasi tanpa anotasi referensi.')
elif page=='Perbandingan Model':
    st.subheader('Evaluasi eksperimen 7ec7830ff78d037f')
    df=pd.read_csv(ROOT/'results.csv')
    df.insert(0,'Model',list(MODELS))
    st.success('GRU — akurasi 91,50% dan F1-score 88,75% tertinggi pada eksperimen ini.')
    st.caption('Metrik pengujian klasifikasi teks, bukan akurasi sensor audio.')
    metrics=['Test Accuracy','Precision','Recall','F1-Score']
    show=df.copy(); show[metrics]=show[metrics]*100
    show=show.rename(columns={'Test Accuracy':'Akurasi (%)','Precision':'Presisi (%)','Recall':'Recall (%)','F1-Score':'F1-score (%)','Train Time (s)':'Waktu pelatihan (s)','Parameters':'Parameter','Scenario':'Skenario'})
    st.dataframe(show.round(2),hide_index=True)
    metric=st.selectbox('Metrik perbandingan',['Akurasi (%)','Presisi (%)','Recall (%)','F1-score (%)','Waktu pelatihan (s)'])
    st.bar_chart(show.set_index('Model')[metric])
    st.subheader('Kurva pelatihan dan validasi')
    name=st.selectbox('Arsitektur',list(MODELS),index=3)
    hist=pd.DataFrame(json.loads((ROOT/(MODELS[name]+'_history.json')).read_text())['history'])
    hist.index=range(1,len(hist)+1); hist.index.name='Epoch'
    left,right=st.columns(2)
    left.write('Akurasi'); left.line_chart(hist[['accuracy','val_accuracy']].rename(columns={'accuracy':'Pelatihan','val_accuracy':'Validasi'}))
    right.write('Loss'); right.line_chart(hist[['loss','val_loss']].rename(columns={'loss':'Pelatihan','val_loss':'Validasi'}))
else:
    st.subheader('Tentang penelitian')
    st.write('Whisper Small mengubah audio menjadi teks beserta waktu setiap kata. Empat model klasifikasi teks dan leksikon kontekstual menentukan kata yang akan diganti dengan bunyi sensor. Transkripsi hanya dilakukan sekali untuk perbandingan model.')
    st.write('Model dilatih untuk klasifikasi bahasa kasar pada teks. Evaluasi sensor audio membutuhkan anotasi kata dan waktu yang terpisah. Hasil otomatis perlu ditinjau sebelum digunakan.')
    st.write('Eksperimen: 7ec7830ff78d037f. Kosakata 10.000, panjang sekuens 50, 8 epoch.')
