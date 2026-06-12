import os
import re
import math
import glob
import numpy as np
import torch
import torch.nn.functional as F
import librosa
from pydub import AudioSegment
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, AutoModel

""" 定義 OSU 譜面的 Class，負責解析 .osu 檔案並將譜面資料轉換成矩陣形式 """
class Beatmap:
    def __init__(self, filename):
        self.filename = filename
        self.metadata = {}
        self.difficulty = {}
        self.beatlength = []
        self.offset = 0.0  
        self.audio_path = None
        self.note_matrix = np.array([])
        self.keys = 0
        self.is_valid = False # 用於標記是否為符合條件(4K且單一BPM)的圖

        self.parse_beatmap()

    def parse_beatmap(self):
        hit_objects_raw = []
        
        with open(self.filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            section = None
            for line in lines:
                line = line.strip()
                if not line or line.startswith('//'):
                    continue
                if line.startswith('[') and line.endswith(']'):
                    section = line[1:-1]
                    continue
                
                if section == "General":
                    if ':' in line:
                        key, value = line.split(':', 1)
                        if key.strip() == "AudioFilename":
                            self.audio_path = os.path.join(os.path.dirname(self.filename), value.strip())
                elif section == "Metadata":
                    if ':' in line:
                        key, value = line.split(':', 1)
                        self.metadata[key.strip()] = value.strip()
                elif section == "Difficulty":
                    if ':' in line:
                        key, value = line.split(':', 1)
                        self.difficulty[key.strip()] = eval(value.strip())
                elif section == "TimingPoints":
                    parts = line.split(',')
                    if len(parts) < 8:
                        continue
                    if parts[6] == "1":
                        self.beatlength.append(float(parts[1]))
                        if len(self.beatlength) == 1:
                            self.offset = float(parts[0])
                elif section == "HitObjects":
                    hit_objects_raw.append(line)
                    
        self.keys = self.difficulty.get('CircleSize', 0)
        
        # 只處理 4K 且不變速的圖
        if self.keys != 4 or len(self.beatlength) != 1:
            return
            
        self.is_valid = True
        step = self.beatlength[0] / 12.0
        parsed_objects = []
        max_y = 0
        
        for line in hit_objects_raw:
            parts = line.split(',')
            if len(parts) < 6:
                continue
                
            x = int(parts[0])
            time_val = int(parts[2])
            type_flag = int(parts[3])
            
            col = math.floor(x * self.keys / 512)
            col = max(0, min(self.keys - 1, col))
            
            y_start = round((time_val - self.offset) / step)
            
            is_hold = (type_flag & 128) != 0
            if is_hold:
                end_time = int(parts[5].split(':')[0])
                y_end = round((end_time - self.offset) / step)
            else:
                y_end = y_start
                
            parsed_objects.append({'col': col, 'y_start': y_start, 'y_end': y_end})
            max_y = max(max_y, y_end)

        # 建立矩陣
        self.note_matrix = np.zeros((max_y + 1, self.keys), dtype=np.int8)
        
        for obj in parsed_objects:
            c = obj['col']
            ys = obj['y_start']
            ye = obj['y_end']
            
            # 過濾掉出現在 offset 之前的極端 note (避免 index error)
            if ys < 0:
                ys = 0
                
            self.note_matrix[ys, c] = 1
            if ye > ys:
                self.note_matrix[ys + 1 : ye + 1, c] = 2

""" 處理並切割譜面成一個八拍的矩陣和對應的音訊切片，並儲存成 .npy 和 .wav 檔案 """
def process_and_slice_beatmap(beatmap, output_dir):
    if not beatmap.is_valid or not beatmap.audio_path or not os.path.exists(beatmap.audio_path):
        return 0 
    
    try:
        audio = AudioSegment.from_file(beatmap.audio_path)
    except Exception as e:
        print(f"無法讀取音檔 {beatmap.audio_path}: {e}")
        return 0
    
    output_audio_path = os.path.join(output_dir, "audio_slices")
    if not os.path.exists(output_audio_path):
        os.makedirs(output_audio_path)
    
    output_matrix_path = os.path.join(output_dir, "matrix_slices")
    if not os.path.exists(output_matrix_path):
        os.makedirs(output_matrix_path)

    beat_length_ms = beatmap.beatlength[0]
    beats_per_chunk = 8
    rows_per_beat = 12
    
    rows_per_chunk = int(beats_per_chunk * rows_per_beat) # 96 rows
    ms_per_chunk = beats_per_chunk * beat_length_ms       
    
    total_rows = beatmap.note_matrix.shape[0]
    num_chunks = total_rows // rows_per_chunk
    
    # 過濾非法檔名字元
    raw_title = beatmap.metadata.get('Title', 'Unknown')
    # 使用正則表達式將 \ / * ? : " < > | 替換為下劃線
    safe_title = re.sub(r'[\\/*?:"<>|]', '_', raw_title)
    song_title = safe_title.replace(" ", "_")
    
    map_id = beatmap.metadata.get('BeatmapID', '0')
    base_filename = f"{song_title}_{map_id}"
    
    chunks_created = 0

    # 老師建議往前移動 1/24 拍，讓切片的起點不會剛好落在 note 的位置上
    shift_ms = beat_length_ms / 24.0
    
    for i in range(num_chunks):
        start_row = i * rows_per_chunk
        end_row = start_row + rows_per_chunk
        matrix_slice = beatmap.note_matrix[start_row:end_row, :]
        
        theoretical_start_ms = beatmap.offset + (i * ms_per_chunk) - shift_ms

        # 防止第一塊切片的時間變成負數
        start_ms = max(0, theoretical_start_ms)
        end_ms = start_ms + ms_per_chunk
        
        if end_ms > len(audio):
            break
            
        audio_slice = audio[start_ms:end_ms]

        audio_file_prefix = os.path.join(output_audio_path, f"{base_filename}_chunk{i}")
        matrix_file_prefix = os.path.join(output_matrix_path, f"{base_filename}_chunk{i}")

        np.save(f"{matrix_file_prefix}_Matrix.npy", matrix_slice)
        audio_slice.export(f"{audio_file_prefix}_audio.wav", format="wav")

        chunks_created += 1
        
    return chunks_created

""" 第一階段前處理：讀取指定資料夾中的所有 .osu 檔案，處理並切割成八拍的矩陣 (.npy)和音訊切片 (.wav)，並儲存到指定的輸出資料夾 """
def run_preprocessing(songs_folder, output_folder, extention=".osu"):
    print("-" * 30)
    print(f"讀取譜面資料 path: {songs_folder}")
    # 尋找所有 .osu 檔案
    osu_files = []
    for root, dirs, files in os.walk(songs_folder):
        for file in files:
            if file.endswith(extention):
                osu_files.append(os.path.join(root, file))

    print(f"找到 {len(osu_files)} 個譜面，開始處理...")

    total_processed_chunks = 0
    skipped_maps = 0

    with tqdm(osu_files, desc="處理譜面中", unit="map") as pbar:
        for filepath in pbar:
            bm = Beatmap(filepath)
            
            if bm.is_valid:
                chunks = process_and_slice_beatmap(bm, output_folder)
                total_processed_chunks += chunks
                
                # 動態更新進度條右側的資訊（顯示當前歌名與累計切片數）
                title = bm.metadata.get('Title', 'Unknown')[:15]  # 取前15個字避免歌名太長破壞排版
                pbar.set_postfix({"當前歌曲": title, "總切片": total_processed_chunks})
            else:
                skipped_maps += 1

    print("處理完成！")
    print(f"成功產出的八拍切片總數: {total_processed_chunks}")
    print(f"因變速或非4K跳過的譜面數: {skipped_maps}")
    print(f"結果已儲存至: {output_folder}")
    pass

""" 第二階段前處理：使用 MERT 模型抽取音訊特徵，並將特徵儲存成 .npy 檔案 """
def extract_mert_features(output_folder, model_name="m-a-p/MERT-v1-95M", target_seq_len=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 載入 MERT 模型與特徵處理器
    print("-" * 30)
    print(f"使用裝置: {device}")
    print(f"載入模型 : {model_name}...")

    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
    mert_model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)
    mert_model.eval() # 設為評估模式，我們只抽特徵不訓練它

    # MERT 需要的採樣率 (通常是 24000)
    target_sr = processor.sampling_rate
    print(f"MERT 目標採樣率: {target_sr} Hz")

    sliced_audio_dir = os.path.join(output_folder, "audio_slices")
    output_feature_dir = os.path.join(output_folder, "mert_features")
    if not os.path.exists(output_feature_dir):
        os.makedirs(output_feature_dir)

    wav_files = [f for f in os.listdir(sliced_audio_dir) if f.endswith(".wav")]
    print(f"找到了 {len(wav_files)} 個音訊片段，開始抽取特徵...")

    TARGET_SEQ_LEN = target_seq_len

    with torch.no_grad(): # 關閉梯度計算，節省 VRAM
        with tqdm(wav_files, desc="抽取特徵中", unit="map") as pbar:
            for wav_name in pbar:
                wav_path = os.path.join(sliced_audio_dir, wav_name)
                base_name = wav_name.replace("_audio.wav", "")
                feat_save_path = os.path.join(output_feature_dir, f"{base_name}_mert.npy")
                
                # 如果已經抽過了就跳過 (方便中斷後接續執行)
                if os.path.exists(feat_save_path):
                    continue
                    
                try:
                    # 1. 讀取並重採樣音訊
                    audio_array, sr = librosa.load(wav_path, sr=target_sr)
                    
                    # 2. 轉換為 MERT 需要的輸入格式
                    inputs = processor(audio_array, sampling_rate=target_sr, return_tensors="pt")
                    input_values = inputs.input_values.to(device)
                    
                    # 3. 丟入 MERT 模型 (取出最後一層的 hidden states)
                    outputs = mert_model(input_values, output_hidden_states=True)
                    
                    # 取最後一層特徵，Shape 會是 [1, Seq_Len, 768]
                    last_hidden_state = outputs.last_hidden_state
                    
                    # F.interpolate 是針對最後一個維度做插值，所以我們需要調換維度
                    # [1, Seq_Len, 768] -> [1, 768, Seq_Len]
                    feat_transposed = last_hidden_state.transpose(1, 2)
                    
                    # 進行一維線性插值
                    feat_resized = F.interpolate(
                        feat_transposed, 
                        size=TARGET_SEQ_LEN, 
                        mode='linear', 
                        align_corners=False
                    )

                    # 降維成 [Seq_Len, 768] 並轉回 numpy 存檔
                    mert_feature_fixed = feat_resized.squeeze(0).transpose(0, 1).cpu().numpy()
                    
                    # 4. 存檔
                    np.save(feat_save_path, mert_feature_fixed)
                    
                except Exception as e:
                    print(f"\nError processing {wav_name}: {e}")

    print("MERT 特徵抽取完成！")
    print(f"特徵已儲存至: {output_feature_dir}")
    print("-" * 30)