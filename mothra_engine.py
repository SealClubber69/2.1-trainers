import numpy as np
import librosa
import subprocess
import os
import logging
import time as pytime
import pyaudio
import wave
import threading
import math
import pyopencl as cl
import pyopencl.array as cl_array
from scipy.io import wavfile
from scipy.interpolate import interp1d
import h5py
import json
import numba
from typing import List, Optional, Tuple, Dict, Any, Union
from enum import Enum, auto

import config

logger = logging.getLogger(__name__)

# --- 1. VISUALIZATION RENDERER (CPU/Numba) ---

@numba.jit(nopython=True, parallel=True, fastmath=True)
def render_pixels_cpu(mag, freq, lut, brightness, contrast, saturation, min_freq, log_min_freq, log_freq_range, norm_factor):
    height, width = mag.shape
    output = np.empty((height, width, 4), dtype=np.uint8)
    lut_len = len(lut)
    for r in numba.prange(height):
        for c in range(width):
            m, f = mag[r, c], freq[r, c]
            safe_f = max(f, min_freq)
            norm_f = np.clip((np.log(safe_f) - log_min_freq) / log_freq_range, 0.0, 1.0)
            lut_idx = int(norm_f * (lut_len - 1))
            r_val, g_val, b_val = lut[lut_idx, 0], lut[lut_idx, 1], lut[lut_idx, 2]
            m_scaled = np.clip(m * norm_factor, 0.0, 1.0)
            bright_factor = (m_scaled ** contrast) * brightness
            gray = 0.299*r_val + 0.587*g_val + 0.114*b_val
            r_final = (gray + saturation * (r_val - gray)) * bright_factor
            g_final = (gray + saturation * (g_val - gray)) * bright_factor
            b_final = (gray + saturation * (b_val - gray)) * bright_factor
            output[r, c, 0] = int(np.clip(r_final, 0, 255))
            output[r, c, 1] = int(np.clip(g_final, 0, 255))
            output[r, c, 2] = int(np.clip(b_final, 0, 255))
            output[r, c, 3] = 255
    return output

# --- 2. PHYSICS SIMULATION (CPU/Numba) ---

@numba.jit(nopython=True, parallel=True, fastmath=True, cache=True)
def run_fdtd_chunk_cpu(p_a, p_b, p_c, source_pos, source_params, wall_mask, courant_sq, wall_abs, steps_to_run, start_time_step, dt, source_scalar):
    b_prev, b_curr, b_next = p_a, p_b, p_c
    height, width = b_curr.shape
    n_sources = source_pos.shape[0]
    damping_wall = 1.0 - wall_abs
    damping_medium = 1.0 - config.FDTD_MEDIUM_DAMPING 
    w_axial, w_diag, w_center, norm = 4.0, 1.0, -20.0, 1.0 / 6.0
    
    for t in range(steps_to_run):
        current_t = (start_time_step + t) * dt
        for j in numba.prange(1, height - 1):
            for i in range(1, width - 1):
                sum_axial = (b_curr[j,i+1]+b_curr[j,i-1]+b_curr[j+1,i]+b_curr[j-1,i])
                sum_diag = (b_curr[j+1,i+1]+b_curr[j+1,i-1]+b_curr[j-1,i+1]+b_curr[j-1,i-1])
                laplacian = (w_axial*sum_axial + w_diag*sum_diag + w_center*b_curr[j,i]) * norm
                val = 2.0*b_curr[j,i] - b_prev[j,i] + courant_sq*laplacian
                if wall_mask[j, i] > 0:
                    val *= damping_wall
                else:
                    val *= damping_medium
                b_next[j, i] = val
        for s in range(n_sources):
            sx, sy = source_pos[s, 0], source_pos[s, 1]
            amp, freq, phase = source_params[s, 0], source_params[s, 1], source_params[s, 2]
            val = amp * source_scalar * math.sin(2.0 * math.pi * freq * current_t + phase)
            b_next[sy, sx] += val
        b_prev, b_curr, b_next = b_curr, b_next, b_prev

# --- Helper Functions ---

def _calculate_export_parameters(room_x, room_y, resolution):
    width, height = resolution
    grid_shape = (height, width)
    fdtd_dx = room_x / width
    fdtd_dt = config.FDTD_COURANT_NUMBER * fdtd_dx / config.SPEED_OF_SOUND_FT_S
    fdtd_courant_sq = (config.SPEED_OF_SOUND_FT_S * fdtd_dt / fdtd_dx)**2
    return grid_shape, fdtd_dt, fdtd_courant_sq

def check_ffmpeg():
    try: subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True); return True
    except (FileNotFoundError, subprocess.CalledProcessError): return False

FFMPEG_AVAILABLE = check_ffmpeg()
TEMP_DIR = os.path.join(os.getcwd(), config.TEMP_DIR_NAME)
os.makedirs(TEMP_DIR, exist_ok=True)
CREATED_TEMP_FILES = []

def cleanup_temp_files():
    for f in CREATED_TEMP_FILES:
        try: 
            if os.path.exists(f): os.remove(f)
        except OSError: pass
    CREATED_TEMP_FILES.clear()

def extract_audio(mp4_file):
    cleanup_temp_files()
    if not FFMPEG_AVAILABLE: return []
    FFMPEG_CHANNEL_LAYOUT = {'L': 'FL', 'R': 'FR', 'C': 'FC', 'SUB': 'LFE', 'RL': 'SL', 'RR': 'SR'}
    temp_files_dict = {}
    for ch, ffmpeg_ch_name in FFMPEG_CHANNEL_LAYOUT.items():
        if ch not in config.SPEAKER_ORDER: continue
        safe_name = "".join(c for c in os.path.basename(mp4_file) if c.isalnum())
        temp_path = os.path.join(TEMP_DIR, f"temp_{ch}_{safe_name[:20]}.wav")
        CREATED_TEMP_FILES.append(temp_path)
        cmd = ["ffmpeg", "-y", "-i", mp4_file, "-vn", "-af", f"pan=mono|c0={ffmpeg_ch_name}",
               "-acodec", "pcm_s16le", "-ar", str(config.TARGET_SR), temp_path]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            if os.path.exists(temp_path) and os.path.getsize(temp_path) > 44: temp_files_dict[ch] = temp_path
        except subprocess.CalledProcessError: pass
    return [temp_files_dict.get(ch) for ch in config.SPEAKER_ORDER]

def combine_audio_for_export(temp_wavs):
    if not FFMPEG_AVAILABLE: return None
    valid_files = [f for f in temp_wavs if f and os.path.exists(f)]
    if not valid_files: return None
    output_path = os.path.join(TEMP_DIR, f"combined_audio_{pytime.time()}.wav")
    CREATED_TEMP_FILES.append(output_path)
    cmd = ["ffmpeg", "-y"]
    filter_complex = "".join([f"[{i}:a]" for i in range(len(valid_files))])
    for i, f in enumerate(valid_files): cmd.extend(["-i", f])
    filter_complex += f"amerge=inputs={len(valid_files)}"
    cmd.extend(["-filter_complex", filter_complex, output_path])
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path
    except subprocess.CalledProcessError: return None

def preprocess_audio(files):
    processed_data, max_frames = {}, 0
    for ch, file in zip(config.SPEAKER_ORDER, files):
        if not file: processed_data[ch] = {'status': 'silent'}; continue
        try:
            y, sr = librosa.load(file, sr=config.TARGET_SR, mono=True)
            stft = librosa.stft(y, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
            max_frames = max(max_frames, stft.shape[1]); processed_data[ch] = {'status': 'ok', 'stft': stft}
        except Exception: processed_data[ch] = {'status': 'silent'}
    if max_frames == 0: return None, 0
    final_data = {}; fft_freqs = librosa.fft_frequencies(sr=config.TARGET_SR, n_fft=config.N_FFT)
    for ch in config.SPEAKER_ORDER:
        data = processed_data[ch]
        if data['status'] == 'silent': final_data[ch] = {k: np.zeros(max_frames) for k in ['amps', 'freqs', 'phases']}; continue
        stft = data['stft']; n_frames = stft.shape[1]; pad = max_frames - n_frames; mag, phase = np.abs(stft), np.angle(stft)
        indices = np.argmax(mag[1:, :], axis=0) + 1 if mag.shape[0] > 1 else np.zeros(n_frames, dtype=int)
        final_data[ch] = {
            'amps': np.pad(mag[indices, np.arange(n_frames)], (0, pad)),
            'freqs': np.pad(fft_freqs[indices], (0, pad)),
            'phases': np.pad(phase[indices, np.arange(n_frames)], (0, pad))}
    return final_data, max_frames

class HDF5Manager:
    @staticmethod
    def create_acoustic_record(h5_filepath, metadata, vis_engine):
        with h5py.File(h5_filepath, 'w') as hf:
            hf.attrs.update({"creation_timestamp_utc": pytime.time(), "room_dim_x": vis_engine.room_x, "room_dim_y": vis_engine.room_y,
                             "total_frames": vis_engine.total_frames, "sample_rate": vis_engine.sr, "hop_length": vis_engine.hop_length,
                             "recording_type": metadata.get("type", "unknown"), "description": metadata.get("description", ""),
                             "event_log": json.dumps(metadata.get("event_log", []))})
            spk_group = hf.create_group("speaker_positions")
            for name, pos in vis_engine.speakers.items(): spk_group.create_dataset(name, data=pos)
            hf.create_dataset("audio_wavetable", data=vis_engine.audio_wavetable, compression="gzip")
    @staticmethod
    def write_frame_to_record(h5_group, frame_index, frame_data):
        if "frames" not in h5_group:
            h, w = frame_data.shape; total_frames = h5_group.parent.attrs["total_frames"]
            h5_group.create_dataset("frames", (total_frames, h, w), dtype='f4', compression="gzip", chunks=(1, h, w))
        h5_group["frames"][frame_index, :, :] = frame_data

class EngineState(Enum):
    IDLE = auto(); GENERATING_WAVETABLE = auto(); SIMULATING = auto(); PAUSED = auto(); EXPORTING_HDF5 = auto(); EXPORTING_VIDEO = auto(); CLOSED = auto()

class EngineBase:
    def __init__(self):
        self.room_x, self.room_y = 0, 0; self.speakers = {}; self.playing, self.paused, self.manual_time = False, False, 0.0
        self.duration = 0.0; self.grid_shape = (1, 1); self.mag_grid = np.zeros((1,1), dtype=np.float32)
        self.freq_grid = np.zeros((1,1), dtype=np.float32); self.can_export = False
        self.event_log = []; self.grid_resolution = 0; self.audio_ready = False
        self.state = EngineState.IDLE
        self.export_status = {"stage": "Idle", "progress": 0.0, "cpu_op": "N/A", "gpu_op": "N/A"}
        self.video_export_status = {"stage": "Idle", "progress": 0.0}
        self.wavetable_progress = 0.0
        self.cancel_export_event = threading.Event()
    def seek(self, time): raise NotImplementedError
    def play(self): pass
    def pause(self): pass
    def resume(self): pass
    def stop(self): pass
    def close(self): self.state = EngineState.CLOSED
    def change_grid_resolution(self, direction): pass

class HDF5Player(EngineBase):
    def __init__(self, h5_filepath):
        super().__init__(); logger.info(f"Initializing HDF5Player with file: {h5_filepath}"); self.h5_file = h5py.File(h5_filepath, 'r')
        self.room_x, self.room_y = self.h5_file.attrs["room_dim_x"], self.h5_file.attrs["room_dim_y"]
        total_frames, hop_length, sr = self.h5_file.attrs["total_frames"], self.h5_file.attrs["hop_length"], self.h5_file.attrs["sample_rate"]
        self.frame_rate = sr / hop_length if hop_length > 0 else 30.0; self.duration = (total_frames - 1) / self.frame_rate if self.frame_rate > 0 else 0.0
        for name, pos_data in self.h5_file["speaker_positions"].items(): self.speakers[name] = np.array(pos_data)
        res_keys = [k for k in self.h5_file.keys() if k.startswith('resolution_')]; highest_res_key = sorted(res_keys, key=lambda k: int(k.split('x')[-1].replace(')','')), reverse=True)[0]
        self.frames_dataset = self.h5_file[highest_res_key]["frames"]; self.grid_shape = self.frames_dataset.shape[1:]; self.grid_resolution = self.grid_shape[1]
        self.mag_grid, self.freq_grid = np.zeros(self.grid_shape, dtype=np.float32), np.full(self.grid_shape, config.MIN_FREQ_HZ, dtype=np.float32)
        self.playback_start_time = 0; self.playback_speed = 1.0; self.audio_ready = True
        self.normalization_factor = config.FDTD_LIVE_VIEW_NORMALIZATION
        self.dx = self.room_x / self.grid_resolution

    def update_frame(self):
        if self.state == EngineState.SIMULATING: self.manual_time = (pytime.time() - self.playback_start_time) * self.playback_speed
        frame_index = int(np.clip(self.manual_time * self.frame_rate, 0, self.frames_dataset.shape[0] - 1))
        self.mag_grid = self.frames_dataset[frame_index, :, :]
    
    def seek(self, target_time): self.manual_time = np.clip(target_time, 0.0, self.duration); self.playback_start_time = pytime.time() - self.manual_time / self.playback_speed
    def play(self): self.state = EngineState.SIMULATING; self.playback_start_time = pytime.time() - self.manual_time / self.playback_speed
    def pause(self): self.state = EngineState.PAUSED; self.manual_time = (pytime.time() - self.playback_start_time) * self.playback_speed
    def resume(self): self.state = EngineState.SIMULATING; self.playback_start_time = pytime.time() - self.manual_time / self.playback_speed
    def stop(self): self.state = EngineState.IDLE; self.manual_time = 0.0
    def close(self): super().close(); self.h5_file.close(); logger.info("HDF5 file handle closed.")

class AudioVisualizer(EngineBase):
    def __init__(self, audio_data, total_frames, room_x, room_y, speaker_positions_dict, temp_wavs_for_playback=None):
        super().__init__()
        self.can_export = True; self.room_x, self.room_y = room_x, room_y
        self.speakers, self.speaker_keys = speaker_positions_dict, config.SPEAKER_ORDER
        self.grid_resolution = config.DEFAULT_GRID_RESOLUTION; self.grid_resolution_idx = config.RESOLUTION_STEPS.index(config.DEFAULT_GRID_RESOLUTION)
        self.audio_data = audio_data; self.total_frames = total_frames; self.sr, self.hop_length = config.TARGET_SR, config.HOP_LENGTH
        self.frame_rate = self.sr / self.hop_length if self.hop_length > 0 else 30.0
        self.duration = (self.total_frames - 1) / self.frame_rate if self.frame_rate > 1 else 0.0
        self.export_thread = None
        self.p = pyaudio.PyAudio(); self.stream = None; self.audio_position = 0
        self.temp_wavs_for_playback = temp_wavs_for_playback or []
        self.wf_objects = {ch: wave.open(f, 'rb') for ch, f in zip(self.speaker_keys, self.temp_wavs_for_playback) if f}
        self.sim_thread = None; self.stop_event = threading.Event()
        self.state_lock = threading.RLock(); self.buffer_lock = threading.Lock(); self.vis_params_lock = threading.Lock()
        self.sim_lock = threading.RLock() 
        self.audio_lock = threading.Lock() 
        self.brightness, self.contrast, self.saturation = 1.0, 1.0, 1.0; self.lut = np.zeros((256, 3), dtype=np.float32)
        self.p_curr_cpu, self.p_prev_cpu = None, None
        self.interpolators, self.audio_wavetable = {}, None
        self.sim_source_params_buffer = np.zeros((config.MAX_SPEAKERS, 3), dtype=np.float32)
        self.sim_source_pos_buffer = np.zeros((config.MAX_SPEAKERS, 2), dtype=np.int32)
        if self.total_frames >= 2:
            self.time_points = np.arange(self.total_frames) / self.frame_rate
            for ch in self.speaker_keys:
                if ch not in self.audio_data or 'amps' not in self.audio_data[ch]: continue
                cphase = np.exp(1j * self.audio_data[ch]['phases'])
                self.interpolators[ch] = { k: interp1d(self.time_points, v, bounds_error=False, fill_value=0.0) for k, v in 
                                           {'amp': self.audio_data[ch]['amps'], 'freq': self.audio_data[ch]['freqs'], 'cphase_real': cphase.real, 'cphase_imag': cphase.imag}.items() }
        self.setup_opencl(); self._setup_grid_shape(self.grid_resolution); self.generate_wavetable_sync()
        self.force_render_flag = False
        self.sim_thread = threading.Thread(target=self._simulation_loop, daemon=True); self.sim_thread.start()

    def close(self):
        logger.info("Closing AudioVisualizer engine...")
        self.state = EngineState.CLOSED
        self.stop_event.set()
        self.stop_playback()
        if self.sim_thread and self.sim_thread.is_alive():
            self.sim_thread.join(timeout=1.0)
        self.p.terminate()
        for wf in self.wf_objects.values(): wf.close()
        super().close()
    
    @property
    def sim_time_step_us(self): return self.fdtd_dt * 1e6
    @property
    def sim_steps_per_frame(self): return self.fdtd_steps_per_frame

    def generate_wavetable_sync(self):
        logger.info("Generating wavetable (Synchronous)...")
        self.audio_wavetable = np.zeros((self.total_frames, config.MAX_SPEAKERS, 3), dtype=np.float32)
        for i in range(self.total_frames):
            t = i / self.frame_rate; audio_frame_data = self.get_audio_at_time(t)
            for s_idx, ch in enumerate(config.SPEAKER_ORDER):
                d = audio_frame_data.get(ch, {'amp': 0, 'freq': 0, 'phase': 0})
                self.audio_wavetable[i, s_idx] = d['amp'], d['freq'], d['phase']
        logger.info("Wavetable generated.")
        self.audio_ready = True

    def setup_opencl(self):
        try:
            platforms = cl.get_platforms(); devices = platforms[0].get_devices(device_type=cl.device_type.GPU)
            self.cl_context = cl.Context(devices); self.cl_queue = cl.CommandQueue(self.cl_context)
            kernel_code = f"""
            __kernel void fdtd_step(__global float* p_next, __global const float* p_curr, __global const float* p_prev,
                                    __global const float* source_params, __global const int* source_pos,
                                    const uint n_sources, __global const uchar* wall_mask,
                                    const ulong width, const ulong height, const float courant_sq, const float wall_absorption,
                                    const float current_time, const float source_scalar) {{
                int i = get_global_id(0); int j = get_global_id(1); if (i >= width || j >= height) return; int idx = j * width + i;
                if (i > 0 && i < width-1 && j > 0 && j < height-1) {{
                    float p_c = p_curr[idx];
                    float sum_axial = p_curr[idx+1] + p_curr[idx-1] + p_curr[idx+width] + p_curr[idx-width];
                    float sum_diag = p_curr[idx+width+1] + p_curr[idx+width-1] + p_curr[idx-width+1] + p_curr[idx-width-1];
                    float laplacian = (4.0f * sum_axial + 1.0f * sum_diag - 20.0f * p_c) / 6.0f;
                    float new_val = 2.0f * p_curr[idx] - p_prev[idx] + courant_sq * laplacian;
                    if (wall_mask[idx] > 0) {{ new_val *= (1.0f - wall_absorption); }} 
                    else {{ new_val *= (1.0f - {config.FDTD_MEDIUM_DAMPING}f); }}
                    p_next[idx] = new_val;
                }} else {{ p_next[idx] = 0.0f; }}
                for(uint s=0; s < n_sources; ++s) {{
                    if(source_pos[s*2] == i && source_pos[s*2+1] == j) {{
                        float amp=source_params[s*3], freq=source_params[s*3+1], phase=source_params[s*3+2];
                        p_next[idx] += amp * source_scalar * sin(2.0f * 3.14159f * freq * current_time + phase);
                    }}
                }}
            }}
            __kernel void calculate_freq_grid(__global float *freq_output, __global const float *speakers, const ulong width, const ulong height, const float room_x, const float room_y) {{
                int i = get_global_id(0); int j = get_global_id(1); if (i >= width || j >= height) return;
                float2 grid_pos = (float2)(((float)i / (float)(width - 1) - 0.5f) * room_x, (0.5f - (float)j / (float)(height - 1)) * room_y);
                float total_weight = 0.0f, weighted_freq_sum = 0.0f;
                for (int s = 0; s < {config.MAX_SPEAKERS}; ++s) {{
                    float amp = speakers[s * 5 + 2]; if (amp < {config.EPSILON}f) continue;
                    float2 spk_pos = (float2)(speakers[s * 5 + 0], speakers[s * 5 + 1]); float freq = speakers[s * 5 + 3];
                    float weight = amp / (pow(distance(grid_pos, spk_pos), 4.0f) + 0.1f); 
                    if (freq > {config.MIN_FREQ_HZ}f) {{ weighted_freq_sum += weight * freq; total_weight += weight; }}
                }}
                freq_output[j*width+i] = (total_weight > {config.EPSILON}f) ? (weighted_freq_sum / total_weight) : 0.0f;
            }}
            __kernel void render_pixels(__global uchar4 *pixel_output, __global const float *mag_input, __global const float *freq_input, __global const float *lut_input_flat, const ulong width, const ulong height, const float norm_factor, const float brightness, const float contrast, const float saturation) {{
                int i = get_global_id(0); int j = get_global_id(1); if (i >= width || j >= height) return; int idx = j * width + i;
                float mag = fabs(mag_input[idx]); float freq = freq_input[idx];
                float norm_log_freq = clamp((log(max(freq, {config.MIN_FREQ_HZ}f)) - {config.LOG_MIN_FREQ}f) / ({config.LOG_MAX_FREQ - config.LOG_MIN_FREQ}f), 0.0f, 1.0f);
                int flat_lut_idx = (int)(norm_log_freq * 255.0f) * 3;
                float3 rgb_color = (float3)(lut_input_flat[flat_lut_idx], lut_input_flat[flat_lut_idx+1], lut_input_flat[flat_lut_idx+2]);
                float mag_scaled = clamp(mag * norm_factor, 0.0f, 1.0f);
                float bright_val = pow(mag_scaled, contrast);
                float gray = dot(rgb_color, (float3)(0.299f, 0.587f, 0.114f));
                float3 sat_rgb = mix((float3)(gray), rgb_color, saturation);
                float3 final_rgb = clamp(sat_rgb * bright_val * brightness, 0.0f, 255.0f);
                pixel_output[idx] = (uchar4)((uchar)final_rgb.x, (uchar)final_rgb.y, (uchar)final_rgb.z, 255);
            }}"""
            self.cl_program = cl.Program(self.cl_context, kernel_code).build()
            logging.info(f"OpenCL context created on: {devices[0].name}")
        except Exception as e: logger.error(f"Failed to initialize PyOpenCL: {e}"); self.cl_context = None

    def _setup_grid_shape(self, grid_pixels_x: int):
        self.grid_resolution = grid_pixels_x
        self.grid_resolution_idx = config.RESOLUTION_STEPS.index(grid_pixels_x)
        height = max(2, (int(grid_pixels_x * (self.room_y / self.room_x)) // 2) * 2)
        self.grid_shape = (height, grid_pixels_x)
        self.fdtd_dx = self.room_x / self.grid_shape[1]
        self.fdtd_dt = config.FDTD_COURANT_NUMBER * self.fdtd_dx / config.SPEED_OF_SOUND_FT_S
        self.fdtd_courant_sq = (config.SPEED_OF_SOUND_FT_S * self.fdtd_dt / self.fdtd_dx)**2
        self.fdtd_steps_per_frame = max(1, int((self.hop_length / self.sr) / self.fdtd_dt))
        self.source_normalization_scalar = (self.fdtd_dx / (config.DEFAULT_ROOM_X / config.DEFAULT_GRID_RESOLUTION)) * config.FDTD_SOURCE_AMPLITUDE_SCALAR
        logging.info(f"Grid: {self.grid_shape[1]}x{self.grid_shape[0]}, dx={self.fdtd_dx:.4f}ft, dt={self.fdtd_dt*1e6:.2f}us")
        self.front_buffer = np.zeros((height, grid_pixels_x, 4), dtype=np.uint8)
        self.back_buffer = np.zeros((height, grid_pixels_x, 4), dtype=np.uint8)
        self.wall_mask_cpu = np.zeros(self.grid_shape, dtype=np.uint8)
        self.wall_mask_cpu[[0, -1], :] = 1; self.wall_mask_cpu[:, [0, -1]] = 1
        
        if self.cl_context:
            mf = cl.mem_flags; grid_size_bytes = height * grid_pixels_x * 4
            self.cl_p_a = cl.Buffer(self.cl_context, mf.READ_WRITE, grid_size_bytes)
            self.cl_p_b = cl.Buffer(self.cl_context, mf.READ_WRITE, grid_size_bytes)
            self.cl_p_c = cl.Buffer(self.cl_context, mf.READ_WRITE, grid_size_bytes)
            self.cl_p_next, self.cl_p_curr, self.cl_p_prev = self.cl_p_a, self.cl_p_b, self.cl_p_c
            self.cl_freq_buf = cl.Buffer(self.cl_context, mf.READ_WRITE, grid_size_bytes)
            self.cl_pixel_output_buf = cl.Buffer(self.cl_context, mf.WRITE_ONLY, self.back_buffer.nbytes)
            self.cl_sources_params_buf = cl.Buffer(self.cl_context, mf.READ_ONLY, config.MAX_SPEAKERS*3*4)
            self.cl_sources_pos_buf = cl.Buffer(self.cl_context, mf.READ_ONLY, config.MAX_SPEAKERS*2*4)
            self.cl_lut_buf = cl.Buffer(self.cl_context, mf.READ_ONLY, 256*3*4)
            self.cl_speakers_buf = cl.Buffer(self.cl_context, mf.READ_ONLY, config.MAX_SPEAKERS*5*4)
            self.cl_wall_mask = cl.Buffer(self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=self.wall_mask_cpu)
            self.cl_fdtd_kernel = cl.Kernel(self.cl_program, "fdtd_step")
            self.cl_freq_grid_kernel = cl.Kernel(self.cl_program, "calculate_freq_grid")
            self.cl_render_kernel = cl.Kernel(self.cl_program, "render_pixels")
        self.reset_fdtd_state()

    def reset_fdtd_state(self):
        with self.sim_lock:
            self.fdtd_time_steps_elapsed = 0
            if self.cl_context and self.cl_p_a:
                for buf in [self.cl_p_a, self.cl_p_b, self.cl_p_c]:
                    cl.enqueue_fill_buffer(self.cl_queue, buf, np.float32(0), 0, buf.size)
                self.cl_queue.finish()
            else: 
                self.p_curr_cpu = np.zeros(self.grid_shape, dtype=np.float32)
                self.p_prev_cpu = np.zeros(self.grid_shape, dtype=np.float32)
                self.p_next_cpu = np.zeros(self.grid_shape, dtype=np.float32)

    def change_grid_resolution(self, direction):
        with self.state_lock:
            with self.sim_lock:
                current_absolute_time = self.fdtd_time_steps_elapsed * self.fdtd_dt
                if direction == 'up': self.grid_resolution_idx = min(len(config.RESOLUTION_STEPS)-1, self.grid_resolution_idx+1)
                else: self.grid_resolution_idx = max(0, self.grid_resolution_idx-1)
                self._setup_grid_shape(config.RESOLUTION_STEPS[self.grid_resolution_idx])
                self.fdtd_time_steps_elapsed = int(current_absolute_time / self.fdtd_dt)
                self.force_render_flag = True

    def audio_callback(self, in_data, frame_count, time_info, status):
        if status: logger.warning(f"Audio Callback Status: {status} (Possible Underrun)")
        with self.audio_lock:
            if self.state not in [EngineState.SIMULATING, EngineState.PAUSED]:
                return (np.zeros(frame_count * config.MAX_SPEAKERS, dtype=np.int16).tobytes(), pyaudio.paComplete)
            data = np.zeros((frame_count, config.MAX_SPEAKERS), dtype=np.int16)
            max_f = max((wf.getnframes() for wf in self.wf_objects.values()), default=0)
            for i, ch in enumerate(config.SPEAKER_ORDER):
                if (wf := self.wf_objects.get(ch)) and self.audio_position < max_f:
                    wf.setpos(self.audio_position); raw = wf.readframes(frame_count)
                    samples = np.frombuffer(raw, dtype=np.int16); data[:len(samples), i] = samples
            self.audio_position += frame_count
            if self.audio_position >= max_f: self.stop()
            return (data.tobytes(), pyaudio.paContinue)

    def start_playback(self, start_time=0.0):
        if not self.wf_objects: return
        with self.audio_lock: self.audio_position = int(start_time * self.sr)
        with self.state_lock:
            if self.stream is None or not self.stream.is_active():
                self.stream = self.p.open(format=pyaudio.paInt16, channels=config.MAX_SPEAKERS, rate=self.sr, output=True, stream_callback=self.audio_callback, frames_per_buffer=8192)
    
    def stop_playback(self):
        with self.state_lock:
            if self.stream:
                try: self.stream.stop_stream(); self.stream.close()
                except OSError as e: logger.error(f"Error closing audio stream: {e}")
                finally: self.stream = None
    
    def play(self):
        with self.state_lock:
            if self.state == EngineState.IDLE and self.audio_ready:
                self.state = EngineState.SIMULATING; self.playback_start_time = pytime.time() - self.manual_time
                self.start_playback(self.manual_time)
    def pause(self):
        with self.state_lock:
            if self.state == EngineState.SIMULATING:
                self.state = EngineState.PAUSED; self.manual_time = pytime.time() - self.playback_start_time; self.stop_playback()
    def resume(self):
        with self.state_lock:
            if self.state == EngineState.PAUSED:
                self.state = EngineState.SIMULATING; self.playback_start_time = pytime.time() - self.manual_time; self.start_playback(self.manual_time)
    def stop(self):
        with self.state_lock:
            self.state = EngineState.IDLE; self.manual_time = 0.0; self.stop_playback(); self.reset_fdtd_state()
            self.force_render_flag = True
    def seek(self, target_time):
        with self.state_lock:
            if self.audio_ready:
                self.manual_time = np.clip(target_time, 0.0, self.duration); self.reset_fdtd_state()
                self.force_render_flag = True
                if self.state == EngineState.SIMULATING: self.stop_playback(); self.start_playback(self.manual_time)
                elif self.state == EngineState.PAUSED: self.playback_start_time = pytime.time() - self.manual_time
    def get_audio_at_time(self, time_sec):
        t = np.clip(time_sec, 0.0, self.duration); data = {}
        for ch, interp in self.interpolators.items():
            cphase_real, cphase_imag = float(interp['cphase_real'](t)), float(interp['cphase_imag'](t))
            data[ch] = {'amp': float(interp['amp'](t)), 'freq': float(interp['freq'](t)), 'phase': np.arctan2(cphase_imag, cphase_real)}
        return data

    def start_export_in_thread(self, base_folder_path, resolutions, metadata):
        if self.state != EngineState.IDLE: return
        self.state = EngineState.EXPORTING_HDF5
        self.cancel_export_event.clear()
        timestamp = pytime.strftime("%Y%m%d-%H%M%S"); dataset_filepath = os.path.join(base_folder_path, f"MothraRecord_{timestamp}.h5")
        logger.info(f"Creating new Acoustic Record: {dataset_filepath}");
        self.export_thread = threading.Thread(target=self.export_simulation, args=(dataset_filepath, resolutions, metadata, self.event_log), daemon=True)
        self.export_thread.start(); self.event_log = []
    
    def export_simulation(self, h5_filepath, resolutions, metadata, event_log):
        self.export_status["stage"] = "Initializing HDF5"; metadata["event_log"] = event_log
        HDF5Manager.create_acoustic_record(h5_filepath, metadata, self)
        with h5py.File(h5_filepath, 'a') as hf:
            total_exports = len(resolutions)
            for idx, (res_label, (width, height)) in enumerate(resolutions):
                self.export_status["stage"] = f"Exporting {res_label} ({idx+1}/{total_exports})"
                res_group = hf.create_group(f"resolution_{res_label}")
                export_dx = self.room_x / width; export_dt = config.FDTD_COURANT_NUMBER * export_dx / config.SPEED_OF_SOUND_FT_S
                export_courant_sq = (config.SPEED_OF_SOUND_FT_S * export_dt / export_dx)**2
                export_steps_per_frame = max(1, int((self.hop_length / self.sr) / export_dt))
                export_scalar = (export_dx / (config.DEFAULT_ROOM_X / config.DEFAULT_GRID_RESOLUTION)) * config.FDTD_SOURCE_AMPLITUDE_SCALAR
                p_curr,p_prev,p_next = np.zeros((height,width),dtype=np.float32),np.zeros((height,width),dtype=np.float32),np.zeros((height,width),dtype=np.float32)
                total_fdtd_steps = 0
                wall_mask = np.zeros((height, width), dtype=np.uint8); wall_mask[[0, -1], :] = 1; wall_mask[:, [0, -1]] = 1
                exp_src_params = np.zeros((config.MAX_SPEAKERS, 3), dtype=np.float32)
                exp_src_pos = np.zeros((config.MAX_SPEAKERS, 2), dtype=np.int32)

                for i in range(self.total_frames):
                    if self.cancel_export_event.is_set(): self.export_status["stage"] = "Cancelled"; break
                    self.export_status["cpu_op"] = f"Simulating frame {i+1}/{self.total_frames}"
                    frame_audio_data = self.audio_wavetable[i]
                    count = 0
                    for s_idx, ch in enumerate(config.SPEAKER_ORDER):
                        amp, freq, phase = frame_audio_data[s_idx]
                        if amp > config.EPSILON:
                            spk_x, spk_y = self.speakers[ch]
                            grid_x = int((spk_x + self.room_x/2) / self.room_x * width)
                            grid_y = int((-spk_y + self.room_y/2) / self.room_y * height)
                            if 0 <= grid_x < width and 0 <= grid_y < height:
                                exp_src_params[count] = [amp, freq, phase]; exp_src_pos[count] = [grid_x, grid_y]
                                count += 1
                    run_fdtd_chunk_cpu(p_prev,p_curr,p_next,exp_src_pos[:count],exp_src_params[:count],wall_mask,export_courant_sq,config.WALL_ABSORPTION,export_steps_per_frame,total_fdtd_steps,export_dt,export_scalar)
                    rot = export_steps_per_frame % 3
                    if rot == 1: p_prev,p_curr,p_next = p_curr,p_next,p_prev
                    elif rot == 2: p_prev,p_curr,p_next = p_next,p_prev,p_curr
                    total_fdtd_steps += export_steps_per_frame
                    self.export_status["gpu_op"] = f"Saving frame {i+1}"
                    HDF5Manager.write_frame_to_record(res_group, i, np.abs(p_curr))
                    self.export_status["progress"] = (idx / total_exports) + ((i + 1) / self.total_frames) / total_exports
                if self.cancel_export_event.is_set(): break
        self.state = EngineState.IDLE
        if self.export_status["stage"] != "Cancelled": self.export_status["stage"] = "Complete"
        logging.info(f"Acoustic Record saved to {h5_filepath}")

    def start_video_export_in_thread(self, export_config: Dict):
        if self.state != EngineState.IDLE: return logger.warning("Busy.")
        if not self.audio_ready: return logger.warning("Audio not ready.")
        self.state = EngineState.EXPORTING_VIDEO
        self.cancel_export_event.clear()
        self.video_export_status = {"stage": "Initializing", "progress": 0.0}
        self.export_thread = threading.Thread(target=self.export_video_with_audio, args=(export_config,), daemon=True)
        self.export_thread.start()

    def export_video_with_audio(self, export_config: Dict):
        output_filepath, resolution, include_audio = export_config['filepath'], export_config['resolution'], export_config['include_audio']
        width, height = ((resolution[0] // 2) * 2, (resolution[1] // 2) * 2)
        audio_filepath = combine_audio_for_export(self.temp_wavs_for_playback) if include_audio else None
        (height, width), fdtd_dt_export, fdtd_courant_sq_export = _calculate_export_parameters(self.room_x, self.room_y, (width, height))
        fdtd_dx_export = self.room_x / width
        export_scalar = (fdtd_dx_export / (config.DEFAULT_ROOM_X / config.DEFAULT_GRID_RESOLUTION)) * config.FDTD_SOURCE_AMPLITUDE_SCALAR
        command = ['ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-s', f'{width}x{height}', '-pix_fmt', 'rgba', '-r', str(config.EXPORT_VIDEO_FRAMERATE), '-i', '-']
        if audio_filepath: command.extend(['-i', audio_filepath])
        command.extend(['-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p'])
        if audio_filepath: command.extend(['-c:a', 'aac', '-b:a', '384k', '-map', '0:v:0', '-map', '1:a:0'])
        command.append(output_filepath)
        
        mf = cl.mem_flags; grid_size_bytes = height * width * 4
        p_a,p_b,p_c = cl.Buffer(self.cl_context,mf.READ_WRITE,grid_size_bytes),cl.Buffer(self.cl_context,mf.READ_WRITE,grid_size_bytes),cl.Buffer(self.cl_context,mf.READ_WRITE,grid_size_bytes)
        p_next, p_curr, p_prev = p_a, p_b, p_c
        cl_pixel_buf = cl.Buffer(self.cl_context, mf.WRITE_ONLY, grid_size_bytes)
        cl_export_freq_buf = cl.Buffer(self.cl_context, mf.READ_WRITE, grid_size_bytes)
        cl_lut_buf = cl.Buffer(self.cl_context, mf.READ_ONLY, 256 * 3 * 4)
        cl_src_p = cl.Buffer(self.cl_context, mf.READ_ONLY, config.MAX_SPEAKERS * 3 * 4)
        cl_src_pos = cl.Buffer(self.cl_context, mf.READ_ONLY, config.MAX_SPEAKERS * 2 * 4)
        wall_mask = np.zeros((height, width), dtype=np.uint8); wall_mask[[0, -1], :] = 1; wall_mask[:, [0, -1]] = 1
        cl_wall = cl.Buffer(self.cl_context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=wall_mask)
        for buf in [p_a, p_b, p_c]: cl.enqueue_fill_buffer(self.cl_queue, buf, np.float32(0), 0, buf.size).wait()
        
        export_frame_buffer = np.zeros((height, width, 4), dtype=np.uint8)
        total_export_frames = int(self.duration * config.EXPORT_VIDEO_FRAMERATE)
        export_time_steps_elapsed = 0
        ffmpeg_process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            for i in range(total_export_frames):
                if self.cancel_export_event.is_set(): break
                self.video_export_status["progress"] = (i + 1) / total_export_frames
                time_sec = i / config.EXPORT_VIDEO_FRAMERATE
                frame_index = int(np.clip(time_sec * self.frame_rate, 0, self.total_frames - 1))
                frame_audio_data = self.audio_wavetable[frame_index]
                target_elapsed = round(time_sec / fdtd_dt_export)
                steps_this_frame = max(0, target_elapsed - export_time_steps_elapsed)
                
                s_params, s_pos = [], []
                for s_idx, ch in enumerate(config.SPEAKER_ORDER):
                    amp, freq, phase = frame_audio_data[s_idx]
                    if amp > config.EPSILON:
                        spk_x, spk_y = self.speakers[ch]
                        gx, gy = int((spk_x+self.room_x/2)/self.room_x*width), int((-spk_y+self.room_y/2)/self.room_y*height)
                        s_params.append([amp,freq,phase]); s_pos.append([gx,gy])
                
                n_src = len(s_params)
                if n_src > 0:
                    cl.enqueue_copy(self.cl_queue, cl_src_p, np.array(s_params,dtype=np.float32))
                    cl.enqueue_copy(self.cl_queue, cl_src_pos, np.array(s_pos,dtype=np.int32))
                
                for _ in range(steps_this_frame):
                    current_t = export_time_steps_elapsed * fdtd_dt_export
                    self.cl_fdtd_kernel(self.cl_queue,(width,height),None,p_next,p_curr,p_prev,cl_src_p,cl_src_pos,np.uint32(n_src),cl_wall,np.uint64(width),np.uint64(height),np.float32(fdtd_courant_sq_export),np.float32(config.WALL_ABSORPTION),np.float32(current_t),np.float32(export_scalar))
                    p_prev,p_curr,p_next = p_curr,p_next,p_prev
                    export_time_steps_elapsed += 1
                
                spk_data = np.zeros((config.MAX_SPEAKERS,5),dtype=np.float32)
                for idx,ch in enumerate(config.SPEAKER_ORDER): spk_data[idx]=[self.speakers[ch][0],self.speakers[ch][1],*frame_audio_data[idx]]
                cl_spk_buf = cl.Buffer(self.cl_context, mf.READ_ONLY|mf.COPY_HOST_PTR, hostbuf=spk_data)
                self.cl_freq_grid_kernel(self.cl_queue,(width,height),None,cl_export_freq_buf,cl_spk_buf,np.uint64(width),np.uint64(height),np.float32(self.room_x),np.float32(self.room_y))
                
                norm = 1.0 / (np.max(frame_audio_data[:,0]) * config.FDTD_LIVE_VIEW_NORMALIZATION + config.EPSILON)
                with self.vis_params_lock:
                    cl.enqueue_copy(self.cl_queue, cl_lut_buf, self.lut)
                    b, c, s = self.brightness, self.contrast, self.saturation
                self.cl_render_kernel(self.cl_queue,(width,height),None,cl_pixel_buf,p_curr,cl_export_freq_buf,cl_lut_buf,np.uint64(width),np.uint64(height),np.float32(norm),np.float32(b),np.float32(c),np.float32(s))
                cl.enqueue_copy(self.cl_queue, export_frame_buffer, cl_pixel_buf, is_blocking=True)
                ffmpeg_process.stdin.write(export_frame_buffer.tobytes())
                cl_spk_buf.release()
        except Exception as e: logger.error(f"Export Error: {e}")
        finally:
            if ffmpeg_process: ffmpeg_process.terminate()
            self.state = EngineState.IDLE
            self.video_export_status["stage"] = "Complete"

    def set_visual_params(self, lut, brightness, contrast, saturation):
        with self.vis_params_lock: self.lut = lut.astype(np.float32); self.brightness = brightness; self.contrast = contrast; self.saturation = saturation
    
    def get_latest_frame(self):
        if self.front_buffer is None: return None
        with self.buffer_lock: return self.front_buffer

    def _simulation_loop(self):
        logger.info("Simulation thread started.")
        while not self.stop_event.is_set():
            should_run = (self.state in [EngineState.SIMULATING, EngineState.PAUSED]) or self.force_render_flag
            if not should_run:
                pytime.sleep(0.01); continue
            
            with self.sim_lock:
                loop_start_time = pytime.time()
                with self.state_lock:
                    if self.state == EngineState.SIMULATING: 
                        self.manual_time = pytime.time() - self.playback_start_time
                    if self.manual_time > self.duration: 
                        self.stop(); continue
                    frame_index = int(np.clip(self.manual_time * self.frame_rate, 0, self.total_frames - 1))
                    current_manual_time = self.manual_time

                frame_audio_data = self.audio_wavetable[frame_index]
                width, height = self.grid_shape[1], self.grid_shape[0]
                steps_to_catch_up = int((current_manual_time - (self.fdtd_time_steps_elapsed*self.fdtd_dt)) / self.fdtd_dt)
                if abs(steps_to_catch_up) > (self.fdtd_steps_per_frame * 15):
                     self.fdtd_time_steps_elapsed = int(current_manual_time / self.fdtd_dt); steps_to_catch_up = 0
                
                if steps_to_catch_up > 0:
                    src_count = 0
                    for s_idx, ch in enumerate(config.SPEAKER_ORDER):
                        amp, freq, phase = frame_audio_data[s_idx]
                        if amp > config.EPSILON:
                            spk_x, spk_y = self.speakers[ch]
                            gx,gy = int((spk_x+self.room_x/2)/self.room_x*width), int((-spk_y+self.room_y/2)/self.room_y*height)
                            if 0<=gx<width and 0<=gy<height:
                                self.sim_source_params_buffer[src_count] = [amp,freq,phase]
                                self.sim_source_pos_buffer[src_count] = [gx,gy]
                                src_count += 1
                    if self.cl_context:
                        if src_count > 0:
                            cl.enqueue_copy(self.cl_queue, self.cl_sources_params_buf, self.sim_source_params_buffer[:src_count])
                            cl.enqueue_copy(self.cl_queue, self.cl_sources_pos_buf, self.sim_source_pos_buffer[:src_count])
                        for i in range(steps_to_catch_up):
                            current_t = self.fdtd_time_steps_elapsed * self.fdtd_dt
                            self.cl_fdtd_kernel(self.cl_queue,self.grid_shape[::-1],None,self.cl_p_next,self.cl_p_curr,self.cl_p_prev,self.cl_sources_params_buf,self.cl_sources_pos_buf,np.uint32(src_count),self.cl_wall_mask,np.uint64(width),np.uint64(height),np.float32(self.fdtd_courant_sq),np.float32(config.WALL_ABSORPTION),np.float32(current_t),np.float32(self.source_normalization_scalar))
                            self.cl_p_prev,self.cl_p_curr,self.cl_p_next = self.cl_p_curr,self.cl_p_next,self.cl_p_prev
                            self.fdtd_time_steps_elapsed += 1
                    else:
                        run_fdtd_chunk_cpu(self.p_prev_cpu,self.p_curr_cpu,self.p_next_cpu,self.sim_source_pos_buffer[:src_count],self.sim_source_params_buffer[:src_count],self.wall_mask_cpu,self.fdtd_courant_sq,config.WALL_ABSORPTION,steps_to_catch_up,self.fdtd_time_steps_elapsed,self.fdtd_dt,self.source_normalization_scalar)
                        self.fdtd_time_steps_elapsed += steps_to_catch_up
                        if (rot := steps_to_catch_up % 3) == 1: self.p_prev_cpu,self.p_curr_cpu,self.p_next_cpu = self.p_curr_cpu,self.p_next_cpu,self.p_prev_cpu
                        elif rot == 2: self.p_prev_cpu,self.p_curr_cpu,self.p_next_cpu = self.p_next_cpu,self.p_prev_cpu,self.p_curr_cpu

                with self.buffer_lock:
                    if self.cl_context:
                        spk_data = np.zeros((config.MAX_SPEAKERS,5),dtype=np.float32)
                        for idx,ch in enumerate(config.SPEAKER_ORDER): spk_data[idx]=[self.speakers[ch][0],self.speakers[ch][1],*frame_audio_data[idx]]
                        cl.enqueue_copy(self.cl_queue, self.cl_speakers_buf, spk_data)
                        self.cl_freq_grid_kernel(self.cl_queue,self.grid_shape[::-1],None,self.cl_freq_buf,self.cl_speakers_buf,np.uint64(width),np.uint64(height),np.float32(self.room_x),np.float32(self.room_y))
                        with self.vis_params_lock:
                            cl.enqueue_copy(self.cl_queue, self.cl_lut_buf, self.lut)
                            b,c,s = self.brightness, self.contrast, self.saturation
                        norm = 1.0 / (np.max(frame_audio_data[:,0]) * config.FDTD_LIVE_VIEW_NORMALIZATION + config.EPSILON)
                        self.cl_render_kernel(self.cl_queue,self.grid_shape[::-1],None,self.cl_pixel_output_buf,self.cl_p_curr,self.cl_freq_buf,self.cl_lut_buf,np.uint64(width),np.uint64(height),np.float32(norm),np.float32(b),np.float32(c),np.float32(s))
                        cl.enqueue_copy(self.cl_queue, self.back_buffer, self.cl_pixel_output_buf)
                    else:
                        self.freq_grid.fill(config.MIN_FREQ_HZ)
                        norm = 1.0 / (np.max(frame_audio_data[:,0]) * config.FDTD_LIVE_VIEW_NORMALIZATION + config.EPSILON)
                        with self.vis_params_lock:
                            self.back_buffer = render_pixels_cpu(np.abs(self.p_curr_cpu),self.freq_grid,self.lut,self.brightness,self.contrast,self.saturation,config.MIN_FREQ_HZ,config.LOG_MIN_FREQ,config.LOG_MAX_FREQ-config.LOG_MIN_FREQ,norm)
                    self.front_buffer, self.back_buffer = self.back_buffer, self.front_buffer
            pytime.sleep(0.002)
            self.force_render_flag = False