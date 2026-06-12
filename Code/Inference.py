import os
import pygame
import torch
import numpy as np
import librosa
import torch.nn.functional as F
import math
from pydub import AudioSegment
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, AutoModel
from Code.Model import Beatmap_Conditional_UNet
from Code.DDPM_Config import device, T, betas, sqrt_recip_alphas, sqrt_one_minus_acumprod, posterior_variance
from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor

"""反向採樣過程公式"""
@torch.no_grad()
def p_sample_cond(model, x, t_step, cond):
    b = x.size(0)
    t = torch.full((b,), t_step, device=device, dtype=torch.long)
    
    beta_t = betas[t_step]                               
    sqrt_recip_alpha_t = sqrt_recip_alphas[t_step]       
    sqrt_om_acum_t = sqrt_one_minus_acumprod[t_step]  
    post_var_t = posterior_variance[t_step]         

    eps_theta = model(x, t, cond)   
    mean = sqrt_recip_alpha_t * (x - beta_t / sqrt_om_acum_t * eps_theta)

    if t_step == 0: return mean
    return mean + torch.sqrt(post_var_t) * torch.randn_like(x)

"""推理過程 : 從純雜訊開始，逐步反向去噪，最後生成對應的譜面矩陣 """
@torch.no_grad()
def generate_8beats_matrix(model, cond_feat):
    x = torch.randn(1, 3, 96, 4, device=device)
    for t_step in reversed(range(T)):
        x = p_sample_cond(model, x, t_step, cond_feat)
    generated_matrix = torch.argmax(x, dim=1).squeeze(0)
    return generated_matrix.cpu().numpy()

"""輸入音檔、BPM與起始點，輸出完整的譜面矩陣"""
def generate_full_song_matrix(audio_path,  bpm, offset_ms, mert_model_name,mert_model_seq_len, diffusion_model_path, output_folder="./Output_Files"):

    print("-"*30)
    print(f"載入 MERT 模型 : {mert_model_name}")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(mert_model_name, trust_remote_code=True)
    mert_model = AutoModel.from_pretrained(mert_model_name, trust_remote_code=True).to(device)
    mert_model.eval()

    print(f"載入擴散模型 : {diffusion_model_path}")
    ddpm_model = Beatmap_Conditional_UNet(T=T).to(device)
    ddpm_model.load_state_dict(torch.load(diffusion_model_path))
    ddpm_model.eval()
    
    print("-"*30)
    print(f"正在處理歌曲: {audio_path}")
    print(f"BPM: {bpm}, Offset: {offset_ms}ms")
    
    # 1. 讀取音訊 (使用 pydub 以毫秒為單位切割，並用 librosa 轉特徵)
    audio = AudioSegment.from_file(audio_path)
    total_audio_ms = len(audio)
    
    beat_length_ms = 60000.0 / bpm
    ms_per_chunk = 8 * beat_length_ms  # 8 拍
    shift_ms = beat_length_ms / 24.0   # 與前處理保持一致的位移
    
    # 計算需要產生多少個 chunk (直到蓋滿整首歌)
    # 扣掉 offset 後的時間，除以每個 chunk 的長度，無條件進位
    remaining_ms = total_audio_ms - offset_ms
    if remaining_ms <= 0:
        print("Offset 大於歌曲總長度！")
        return None
        
    num_chunks = int(np.ceil(remaining_ms / ms_per_chunk))
    
    # 用來收集所有生成出來的矩陣
    all_matrices = []
    target_sr = processor.sampling_rate
    TARGET_SEQ_LEN = mert_model_seq_len
    
    with torch.no_grad():
        for i in tqdm(range(num_chunks), desc="生成譜面中"):
            # --- 階段 A: 準備音訊切片 ---
            theoretical_start_ms = offset_ms + (i * ms_per_chunk) - shift_ms
            start_ms = max(0, theoretical_start_ms)
            end_ms = min(start_ms + ms_per_chunk, total_audio_ms)
            
            chunk_audio = audio[start_ms:end_ms]
            
            # 將 pydub 音訊轉為 numpy array 供 MERT 使用
            samples = np.array(chunk_audio.get_array_of_samples()).astype(np.float32)
            # 如果是雙聲道，轉為單聲道
            if chunk_audio.channels == 2:
                samples = samples.reshape((-1, 2)).mean(axis=1)
            # 正規化並確保採樣率正確 (pydub 原本的採樣率 -> target_sr)
            if chunk_audio.frame_rate != target_sr:
                samples = librosa.resample(samples, orig_sr=chunk_audio.frame_rate, target_sr=target_sr)
            
            # --- 階段 B: MERT 抽特徵 ---
            inputs = processor(samples, sampling_rate=target_sr, return_tensors="pt")
            input_values = inputs.input_values.to(device)
            
            outputs = mert_model(input_values, output_hidden_states=True)
            last_hidden_state = outputs.last_hidden_state
            
            feat_transposed = last_hidden_state.transpose(1, 2)
            feat_resized = F.interpolate(feat_transposed, size=TARGET_SEQ_LEN, mode='linear', align_corners=False)
            
            # 轉換為擴散模型需要的形狀 [1, 128, 768] (已含 Batch 維度)
            cond_feat = feat_resized.transpose(1, 2)
            
            # --- 階段 C: 擴散模型生成矩陣 ---
            # 呼叫生成函式，得到 8 拍的譜面矩陣 (96 行 x 4 列)
            pred_matrix = generate_8beats_matrix(ddpm_model, cond_feat)
            all_matrices.append(pred_matrix)
            
    # 2. 拼接所有 8 拍矩陣
    if len(all_matrices) > 0:
        full_song_matrix = np.vstack(all_matrices)
        print(f"生成完畢！完整矩陣大小: {full_song_matrix.shape}")
        os.makedirs(output_folder, exist_ok=True)
        np.save(os.path.join(output_folder, f"{os.path.basename(audio_path)}_matrix.npy"), full_song_matrix)
        print(f"完整矩陣已儲存到: {os.path.join(output_folder, f'{os.path.basename(audio_path)}_matrix.npy')}")
        return full_song_matrix
    else:
        print("⚠️ 警告：未能生成任何矩陣。")
        return None

def analyze_audio_rhythm(audio_path, bpm=None):
    try:
        # 1. 取得機率矩陣
        rnn_processor = RNNDownBeatProcessor()
        activations = rnn_processor(audio_path)
        
        # 2. 取得實際節拍點 (如果已知大約的 BPM，可以加上 min_bpm/max_bpm 來加速)
        if bpm is not None:
            dbn_processor = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=300, min_bpm=bpm-20, max_bpm=bpm+20)
        else:
            dbn_processor = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=300, max_bpm=300)
        beats = dbn_processor(activations)
        
        if len(beats) < 2:
            raise ValueError("error⚠️: 音訊過短或無法偵測出足夠的節拍來計算 BPM。")
            return None
            
        # ==========================================
        # 📍 計算 Beat Length 與 BPM
        # ==========================================
        # beats[:, 0] 代表只取出陣列中所有的「時間點」欄位
        beat_times = beats[10:-10, 0]
        if len(beat_times) < 10:
            raise ValueError("error⚠️: 節拍數量太少，無法進行高精度迴歸運算")
        
        # np.diff 會算出相鄰元素之間的差值 (也就是每一拍的間隔時間)
        beat_indices = np.arange(len(beat_times))

        # 去除前後的極端值，避免對迴歸造成影響
        slope, intercept = np.polyfit(beat_indices, beat_times, 1)

        beat_length = slope
        estimated_bpm = 60.0 / beat_length
        # 換算成 BPM

        # ==========================================
        # 📍 尋找第一重拍
        # ==========================================
        downbeats = [row[0] for row in beats if row[1] == 1]
        first_downbeat = downbeats[0] if len(downbeats) > 0 else None

        # 輸出結果
        
        if first_downbeat is None:
            raise ValueError("error⚠️: 找到了節拍，但無法確定哪一個是小節的重拍。")

        # 將結果打包回傳，方便你後續的程式呼叫使用
        # return full beat information for display
        beat_times = beats[:, 0]
        if bpm is not None:
            beat_length = 60.0 / bpm
            estimated_bpm = bpm
        
        return {
            "first_downbeat": first_downbeat,
            "bpm": estimated_bpm,
            "beat_length": beat_length,
        }

    except Exception as e:
        print(f"處理過程中發生錯誤: {e}")
        return None

def generate_osu_file(note_matrix: np.ndarray, 
                      audio_filename: str, 
                      bpm: float, 
                      offset_ms: int, 
                      output_filepath: str,
                      metadata: dict = None,
                      difficulty: dict = None):
    """
    將 AI 生成的 note_matrix 轉換為 osu!mania 譜面檔案 (.osu)。
    
    參數:
    note_matrix: Y * Keys 的 numpy 二維陣列 (值: 0:無, 1:單點/起點, 2:長條持續)
    audio_filename: 音訊檔案名稱 (例如 "audio.mp3")
    bpm: 歌曲的 BPM
    offset_ms: 第一拍發生在音訊中的時間 (毫秒)
    output_filepath: 輸出的 .osu 檔案路徑
    metadata: 譜面敘述字典 (Title, Artist, Creator, Version)
    difficulty: 難度參數字典 (OD, HP)
    """
    
    # --- 1. 初始化預設參數 ---
    if metadata is None:
        metadata = {}
    title = metadata.get("Title", "AI Generated Chart")
    artist = metadata.get("Artist", "Unknown Artist")
    creator = metadata.get("Creator", "AI Charting Model")
    version = metadata.get("Version", "Demo Difficulty")
    
    if difficulty is None:
        difficulty = {}
    od = difficulty.get("OD", 5)
    hp = difficulty.get("HP", 5)
    
    keys = note_matrix.shape[1]
    
    # 計算時間步長 (因為訓練時是一拍切 12 等份)
    beat_length = 60000 / bpm
    step_ms = beat_length / 12.0
    
    # --- 2. 準備 HitObjects 字串 ---
    hit_objects_lines = []
    max_y = note_matrix.shape[0]
    
    # 遍歷矩陣尋找 Note
    for c in range(keys):
        y = 0
        while y < max_y:
            val = note_matrix[y, c]
            
            if val == 1: # 發現一個音符起點
                start_time = round(offset_ms + y * step_ms)
                
                # 往前尋找看是不是長條 (檢查後續是不是接續著 2)
                end_y = y
                while end_y + 1 < max_y and note_matrix[end_y + 1, c] == 2:
                    end_y += 1
                
                # 計算 X 座標 (將 0~3 映射到 512 的畫面寬度)
                x = int((512 / keys) * c + (256 / keys))
                y_coord = 192 # y 軸座標在 mania 中固定為 192
                
                if end_y > y:
                    # 這是一個長條 (Hold Note)
                    end_time = round(offset_ms + end_y * step_ms)
                    # 格式: x,y,time,type(128),hitSound,endTime:0:0:0:0:
                    line = f"{x},{y_coord},{start_time},128,0,{end_time}:0:0:0:0:"
                else:
                    # 這是一個單點 (Circle)
                    # 格式: x,y,time,type(1),hitSound,0:0:0:0:
                    line = f"{x},{y_coord},{start_time},1,0,0:0:0:0:"
                
                hit_objects_lines.append((start_time, line)) # 暫存起來以便後續按時間排序
                
                y = end_y # 跳過已經處理過的長條部分
            
            y += 1

    # osu 檔案要求 HitObjects 必須按照時間排序
    hit_objects_lines.sort(key=lambda item: item[0])

    # --- 3. 組合並寫入檔案 ---
    with open(output_filepath, 'w', encoding='utf-8') as f:
        # File Header
        f.write("osu file format v14\n\n")
        
        # [General]
        f.write("[General]\n")
        f.write(f"AudioFilename: {audio_filename}\n")
        f.write("AudioLeadIn: 0\n")
        f.write("Mode: 3\n") # osu!mania mode
        f.write("SpecialStyle: 0\n")
        f.write("WidescreenStoryboard: 1\n\n")
        
        # [Metadata]
        f.write("[Metadata]\n")
        f.write(f"Title:{title}\n")
        f.write(f"TitleUnicode:{title}\n")
        f.write(f"Artist:{artist}\n")
        f.write(f"ArtistUnicode:{artist}\n")
        f.write(f"Creator:{creator}\n")
        f.write(f"Version:{version}\n")
        f.write("Source:AI Generation Project\n")
        f.write("Tags:AI ML Mania\n\n")
        
        # [Difficulty]
        f.write("[Difficulty]\n")
        f.write(f"HPDrainRate:{hp}\n")
        f.write(f"CircleSize:{keys}\n")
        f.write(f"OverallDifficulty:{od}\n")
        f.write("ApproachRate:5\n")
        f.write("SliderMultiplier:1.4\n")
        f.write("SliderTickRate:1\n\n")
        
        # [Events]
        f.write("[Events]\n")
        f.write("//Background and Video events\n")
        # 如果你有背景圖，可以寫在這裡： 0,0,"bg.jpg",0,0
        f.write("\n")
        
        # [TimingPoints]
        f.write("[TimingPoints]\n")
        # 寫入定義 BPM 的紅線
        # meter 通常為 4 (4/4拍)，70是音量
        f.write(f"{offset_ms},{beat_length},4,0,0,70,1,0\n\n")
        
        # [HitObjects]
        f.write("[HitObjects]\n")
        for _, line in hit_objects_lines:
            f.write(line + "\n")

    print(f"✅ 譜面已成功生成並儲存至：{output_filepath}")


class PyGameGeneratedBeatmap:
    def __init__(self, note_matrix, bpm, offset, keys=4):
        self.note_matrix = note_matrix
        self.keys = keys
        self.beatlength = [60000.0 / bpm] # 毫秒/拍
        self.offset = offset

    def show_beatmap(self, audio_path):
        if self.note_matrix.size == 0:
            input("No beatmap available.")
            return

        if not os.path.exists(audio_path):
            input(f"Audio file not found: {audio_path}")
            return

        # --- Pygame 初始設定 ---
        pygame.init()
        pygame.mixer.init()

        # 視窗參數設定
        WIDTH, HEIGHT = 400, 800
        TRACK_WIDTH = 60
        TRACK_START_X = (WIDTH - (self.keys * TRACK_WIDTH)) // 2
        HIT_Y = HEIGHT - 100  # 判定線 Y 座標

        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Beatmap Generator Visualizer")
        clock = pygame.time.Clock()

        # 顏色定義
        COLORS = {
            "bg": (20, 20, 20),
            "track": (40, 40, 40),
            "hitline": (255, 100, 100),
            "note_1": (100, 200, 255),  # 單點 (Onset)
            "note_2": (150, 150, 255),  # 長條 (Hold)
            "grid": (60, 60, 60)
        }

        # 基礎時間與卷動參數
        step_ms = self.beatlength[0] / 12.0
        scroll_speed = 1.5  # px / ms (可依喜好調整落下速度)
        
        # 載入並播放音樂
        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()
        
        running = True
        while running:
            # 1. 處理事件 (ESC 退出)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            # 2. 獲取當前音樂時間 (毫秒)
            current_time = pygame.mixer.music.get_pos()
            if current_time == -1: # 音樂播放結束
                running = False
                break

            # 3. 畫面清理
            screen.fill(COLORS["bg"])

            # 繪製軌道底色
            for c in range(self.keys):
                rect = (TRACK_START_X + c * TRACK_WIDTH, 0, TRACK_WIDTH - 2, HEIGHT)
                pygame.draw.rect(screen, COLORS["track"], rect)

            # 繪製判定線
            pygame.draw.line(screen, COLORS["hitline"], 
                             (TRACK_START_X, HIT_Y), 
                             (TRACK_START_X + self.keys * TRACK_WIDTH, HIT_Y), 3)

            # 4. 計算可視範圍與渲染 Notes
            current_y_idx = (current_time - self.offset) / step_ms
            
            visible_rows_ahead = int(HIT_Y / scroll_speed / step_ms) + 10
            visible_rows_behind = 10
            
            start_y = max(0, int(current_y_idx - visible_rows_behind))
            end_y = min(self.note_matrix.shape[0], int(current_y_idx + visible_rows_ahead))

            segment_height = max(2, int(step_ms * scroll_speed) + 2) 

            for y in range(start_y, end_y):
                note_time = self.offset + y * step_ms
                dy = (note_time - current_time) * scroll_speed
                draw_y = HIT_Y - dy 

                if y % 12 == 0:
                    pygame.draw.line(screen, COLORS["grid"], 
                                     (TRACK_START_X, draw_y), 
                                     (TRACK_START_X + self.keys * TRACK_WIDTH, draw_y), 1)

                for c in range(self.keys):
                    val = self.note_matrix[y, c]
                    if val == 0:
                        continue
                        
                    note_x = TRACK_START_X + c * TRACK_WIDTH
                    
                    if val == 1:
                        note_rect = (note_x, draw_y - 10, TRACK_WIDTH - 2, 20)
                        pygame.draw.rect(screen, COLORS["note_1"], note_rect)
                    elif val == 2:
                        note_rect = (note_x, draw_y + int(step_ms * scroll_speed) - segment_height - 10, TRACK_WIDTH - 2, segment_height)
                        pygame.draw.rect(screen, COLORS["note_2"], note_rect)

            # 5. 更新畫面與控制 FPS
            pygame.display.flip()
            clock.tick(120)

        pygame.mixer.music.stop()
        pygame.quit()