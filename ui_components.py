import pygame
import numpy as np
import tkinter as tk
from tkinter import simpledialog, filedialog, messagebox, ttk
import config
import colorsys

def create_gradient_lut(gradient, size=256):
    """Generates a color lookup table (LUT) from a sparse gradient."""
    log_min = config.LOG_MIN_FREQ
    log_max = config.LOG_MAX_FREQ
    
    if not gradient: 
        return np.zeros((size, 3))

    gradient = sorted(gradient, key=lambda x: x[0])
    stops_freq = [x[0] for x in gradient]
    stops_color = [x[1] for x in gradient]

    if stops_freq[0] > config.MIN_FREQ_HZ:
        stops_freq.insert(0, config.MIN_FREQ_HZ)
        stops_color.insert(0, stops_color[0])
    if stops_freq[-1] < config.MAX_FREQ_HZ:
        stops_freq.append(config.MAX_FREQ_HZ)
        stops_color.append(stops_color[-1])
    
    xp = np.log(np.maximum(stops_freq, 1.0))
    fp_r = np.array([c[0] for c in stops_color])
    fp_g = np.array([c[1] for c in stops_color])
    fp_b = np.array([c[2] for c in stops_color])

    target_x = np.linspace(log_min, log_max, size)

    lut_r = np.interp(target_x, xp, fp_r)
    lut_g = np.interp(target_x, xp, fp_g)
    lut_b = np.interp(target_x, xp, fp_b)

    lut = np.stack((lut_r, lut_g, lut_b), axis=-1)
    return np.clip(lut, 0, 255)

class ExportDialog(simpledialog.Dialog):
    def body(self, master):
        self.title("Create Acoustic Record"); meta_frame = ttk.LabelFrame(master, text="Metadata")
        meta_frame.pack(padx=10, pady=10, fill="x")
        ttk.Label(meta_frame, text="Recording Type:").grid(row=0, sticky='w')
        self.rec_type = tk.StringVar(value="sequential")
        ttk.Radiobutton(meta_frame, text="Sequential (separate clips)", variable=self.rec_type, value="sequential").grid(row=1, column=0, sticky='w')
        ttk.Radiobutton(meta_frame, text="Continuous (single long recording)", variable=self.rec_type, value="continuous").grid(row=2, column=0, sticky='w')
        ttk.Label(meta_frame, text="\nDescription:").grid(row=3, sticky='w')
        self.desc_text = tk.Text(meta_frame, height=3, width=50); self.desc_text.grid(row=4, columnspan=2, sticky='ew')
        self.desc_text.insert("1.0", "Simulation of...")
        res_frame = ttk.LabelFrame(master, text="Export Resolutions"); res_frame.pack(padx=10, pady=10, fill="x")
        self.res_vars = {}; self.resolutions = {
            "SD (640x480)": (640, 480), "HD (1280x720)": (1280, 720),
            "FHD (1920x1080)": (1920, 1080), "QHD (2560x1440)": (2560, 1440),
        }
        for i, (label, res) in enumerate(self.resolutions.items()):
            var = tk.BooleanVar(); chk = ttk.Checkbutton(res_frame, text=label, variable=var)
            chk.grid(row=i, column=0, sticky='w'); self.res_vars[label] = var
        self.select_all_var = tk.BooleanVar()
        all_chk = ttk.Checkbutton(res_frame, text="Select All", variable=self.select_all_var, command=self.toggle_all)
        all_chk.grid(row=len(self.resolutions), columnspan=2, sticky='w', pady=5)
        return self.desc_text

    def toggle_all(self):
        for var in self.res_vars.values(): var.set(self.select_all_var.get())

    def apply(self):
        selected_resolutions = [(label.split(" ")[0], self.resolutions[label]) for label, var in self.res_vars.items() if var.get()]
        if not selected_resolutions:
            messagebox.showerror("No Resolution Selected", "Please select at least one resolution to export.", parent=self)
            self.result = None; return
        self.result = {
            "metadata": { "type": self.rec_type.get(), "description": self.desc_text.get("1.0", "end-1c") },
            "resolutions": selected_resolutions
        }

class VideoExportDialog(simpledialog.Dialog):
    def body(self, master):
        self.title("Configure Video Export")
        res_frame = ttk.LabelFrame(master, text="Video Resolution")
        res_frame.pack(padx=10, pady=10, fill="x", expand=True)
        self.resolutions = {
            "1280x720 (720p HD)": (1280, 720),
            "1920x1080 (1080p FHD)": (1920, 1080),
            "2560x1440 (1440p QHD)": (2560, 1440),
            "3840x2160 (4K UHD)": (3840, 2160),
            "640x480 (SD Legacy)": (640, 480),
        }
        self.res_var = tk.StringVar(value="1920x1080 (1080p FHD)")
        ttk.Label(res_frame, text="Select a standard output resolution:").pack(pady=5)
        dropdown = ttk.OptionMenu(res_frame, self.res_var, self.res_var.get(), *self.resolutions.keys())
        dropdown.pack(pady=5, padx=10, fill='x')
        audio_frame = ttk.LabelFrame(master, text="Audio")
        audio_frame.pack(padx=10, pady=(0, 10), fill="x", expand=True)
        self.audio_var = tk.BooleanVar(value=True)
        chk = ttk.Checkbutton(audio_frame, text="Include Audio in Export", variable=self.audio_var)
        chk.pack(pady=5, padx=10, anchor='w')
        self.result = None
        return dropdown

    def apply(self):
        selected_key = self.res_var.get()
        selected_res = self.resolutions.get(selected_key)
        if not selected_res:
            messagebox.showerror("Invalid Selection", "An unknown resolution was selected.", parent=self)
            self.result = None
            return
        self.result = { "resolution": selected_res, "include_audio": self.audio_var.get() }

class Slider:
    def __init__(self, rect, min_val, max_val, initial_val, label):
        self.rect = rect; self.min_val = min_val; self.max_val = max_val; self.value = initial_val; self.label = label
        self.handle_rect = pygame.Rect(0, 0, 10, self.rect.height + 4)
        self.update_handle_pos(); self.dragging = False

    def update_handle_pos(self):
        ratio = (self.value - self.min_val) / (self.max_val - self.min_val) if (self.max_val - self.min_val) != 0 else 0
        self.handle_rect.centerx = self.rect.left + ratio * self.rect.width
        self.handle_rect.centery = self.rect.centery

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos) or self.handle_rect.collidepoint(event.pos):
                self.dragging = True
                return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True
        if self.dragging and event.type == pygame.MOUSEMOTION:
            if self.rect.width > 0:
                ratio = np.clip((event.pos[0] - self.rect.left) / self.rect.width, 0, 1)
                self.value = self.min_val + ratio * (self.max_val - self.min_val)
                self.update_handle_pos()
            return True
        return False

    def draw(self, screen, font):
        label_surf = font.render(f"{self.label}: {self.value:.2f}", True, config.COLOR_TEXT)
        screen.blit(label_surf, (self.rect.left, self.rect.top - 20))
        pygame.draw.rect(screen, config.COLOR_BORDER, self.rect, border_radius=3)
        pygame.draw.rect(screen, config.COLOR_ACCENT, self.handle_rect, border_radius=3)

class Timeline:
    def __init__(self, rect, duration, font):
        self.rect = rect; self.font = font; self.duration = duration if duration > 0 else 1.0
        self.view_start_time = 0.0; self.view_end_time = self.duration; self.playhead_time = 0.0
        self.dragging_playhead = False; self.dragging_view = False; self.drag_start_x = 0
        self.keyframes = {}; self.events = []

    def time_to_x(self, time):
        view_duration = self.view_end_time - self.view_start_time
        if view_duration <= 0: return self.rect.left
        ratio = (time - self.view_start_time) / view_duration
        return self.rect.left + int(ratio * self.rect.width)

    def x_to_time(self, x):
        ratio = np.clip((x - self.rect.left) / self.rect.width, 0, 1) if self.rect.width > 0 else 0
        view_duration = self.view_end_time - self.view_start_time
        return self.view_start_time + ratio * view_duration

    def set_duration(self, duration):
        self.duration = duration if duration > 0 else 1.0; self.view_start_time = 0.0; self.view_end_time = self.duration

    def add_keyframe(self, time, gradient):
        self.keyframes[time] = gradient

    def set_events(self, event_log):
        self.events = event_log

    def get_interpolated_gradient(self, time):
        if not self.keyframes: return None
        sorted_times = sorted(self.keyframes.keys())
        start_time = None
        for t in sorted_times:
            if t <= time: start_time = t
            else: break
        return self.keyframes[start_time] if start_time is not None else self.keyframes[sorted_times[0]]

    def handle_event(self, event, current_time):
        self.playhead_time = current_time; pos = pygame.mouse.get_pos()
        if self.rect.collidepoint(pos) and event.type == pygame.MOUSEWHEEL:
            self.zoom(1.1 if event.y > 0 else 1 / 1.1, pos[0])
            return None
        if event.type == pygame.MOUSEBUTTONDOWN and self.rect.collidepoint(pos):
            if event.button == 1: self.dragging_playhead = True; return self.x_to_time(pos[0])
            if event.button == 3: self.dragging_view = True; self.drag_start_x = pos[0]
        if event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1: self.dragging_playhead = False
            if event.button == 3: self.dragging_view = False
        if event.type == pygame.MOUSEMOTION:
            if self.dragging_playhead: return self.x_to_time(pos[0])
            if self.dragging_view and self.rect.width > 0:
                dx = pos[0] - self.drag_start_x
                dt = (dx / self.rect.width) * (self.view_end_time - self.view_start_time)
                self.pan(-dt); self.drag_start_x = pos[0]
        return None

    def zoom(self, factor, mouse_x):
        mouse_time = self.x_to_time(mouse_x)
        view_duration = self.view_end_time - self.view_start_time
        new_duration = np.clip(view_duration / factor, 0.1, self.duration)
        ratio = (mouse_time - self.view_start_time) / view_duration if view_duration > 0 else 0
        self.view_start_time = mouse_time - ratio * new_duration
        self.view_end_time = self.view_start_time + new_duration
        self.pan(0)

    def pan(self, dt):
        self.view_start_time += dt; self.view_end_time += dt
        view_duration = self.view_end_time - self.view_start_time
        if self.view_start_time < 0: self.view_start_time = 0; self.view_end_time = view_duration
        if self.view_end_time > self.duration: self.view_end_time = self.duration; self.view_start_time = self.duration - view_duration

    def draw(self, screen):
        pygame.draw.rect(screen, config.COLOR_UI_BG_DARK, self.rect)
        for time in self.keyframes:
            if self.view_start_time <= time <= self.view_end_time:
                x = self.time_to_x(time)
                pygame.draw.polygon(screen, config.COLOR_TOOL, [(x, self.rect.bottom), (x - 5, self.rect.bottom + 5), (x + 5, self.rect.bottom + 5)])
        
        if hasattr(self, 'events'):
            for event in self.events:
                time = event["time_sec"]
                if self.view_start_time <= time <= self.view_end_time:
                    x = self.time_to_x(time)
                    pygame.draw.circle(screen, config.COLOR_PROBE, (x, self.rect.centery), 4)

        playhead_x = self.time_to_x(self.playhead_time)
        if self.rect.left <= playhead_x <= self.rect.right:
            pygame.draw.line(screen, config.COLOR_WARN, (playhead_x, self.rect.top), (playhead_x, self.rect.bottom), 2)
            pygame.draw.polygon(screen, config.COLOR_WARN, [(playhead_x, self.rect.top), (playhead_x - 6, self.rect.top - 8), (playhead_x + 6, self.rect.top - 8)])
        pygame.draw.rect(screen, config.COLOR_BORDER, self.rect, 1)

class TextInputBox:
    def __init__(self, x, y, w, h, font, initial_text=''):
        self.rect = pygame.Rect(x, y, w, h); self.color = config.COLOR_BORDER; self.text = initial_text; self.font = font
        self.txt_surface = font.render(initial_text, True, config.COLOR_TEXT); self.active = False
        self.cursor_visible, self.cursor_timer = True, 0

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
            self.color = config.COLOR_ACCENT if self.active else config.COLOR_BORDER
        if event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_RETURN:
                self.active = False; self.color = config.COLOR_BORDER; return "enter"
            elif event.key == pygame.K_BACKSPACE: self.text = self.text[:-1]
            else:
                if event.unicode.isdigit() or (event.unicode=='.' and '.' not in self.text) or (event.unicode=='-' and not self.text): self.text += event.unicode
            self.txt_surface = self.font.render(self.text, True, config.COLOR_TEXT)
        return None

    def update(self, dt):
        if self.active:
            self.cursor_timer += dt
            if self.cursor_timer >= 500: self.cursor_timer=0; self.cursor_visible=not self.cursor_visible

    def draw(self, screen, dt):
        self.update(dt)
        screen.blit(self.txt_surface, (self.rect.x + 5, self.rect.y + 5))
        if self.active and self.cursor_visible:
            cursor_x = self.rect.x + 5 + self.txt_surface.get_width()
            pygame.draw.line(screen, config.COLOR_TEXT, (cursor_x, self.rect.y + 5), (cursor_x, self.rect.y + self.rect.height - 5), 2)
        pygame.draw.rect(screen, self.color, self.rect, 2, border_radius=3)

    def get_value(self):
        try: return float(self.text)
        except ValueError: return 0.0

class ColorWheel:
    def __init__(self, x, y, radius=80):
        self.x, self.y, self.radius = x, y, radius
        self.rect = pygame.Rect(x - radius, y - radius, radius * 2, radius * 2)
        self.value_slider_rect = pygame.Rect(x + radius + 10, y - radius, 20, radius * 2)
        self.h, self.s, self.v = 0.0, 1.0, 1.0
        self.dragging_wheel, self.dragging_value = False, False
        self._create_surfaces()

    def _create_surfaces(self):
        size = self.radius * 2
        self.wheel_surf = pygame.Surface((size, size), pygame.SRCALPHA)
        self.value_surf = pygame.Surface((20, size))
        y_grid, x_grid = np.ogrid[:size, :size]
        dx, dy = x_grid - self.radius, y_grid - self.radius
        dist = np.sqrt(dx**2 + dy**2)
        angles = np.arctan2(-dy, dx)
        hues = (angles + np.pi) / (2 * np.pi)
        sats = dist / self.radius
        mask = dist <= self.radius
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        c = sats * 1.0 
        x_val = c * (1 - np.abs((hues * 6) % 2 - 1))
        m = 1.0 - c
        sextant = (hues * 6).astype(int) % 6
        r_prime=np.select([sextant==0,sextant==1,sextant==2,sextant==3,sextant==4,sextant==5],[c,x_val,0,0,x_val,c],default=0)
        g_prime=np.select([sextant==0,sextant==1,sextant==2,sextant==3,sextant==4,sextant==5],[x_val,c,c,x_val,0,0],default=0)
        b_prime=np.select([sextant==0,sextant==1,sextant==2,sextant==3,sextant==4,sextant==5],[0,0,x_val,c,c,x_val],default=0)
        rgba[...,0]=((r_prime+m)*255).astype(np.uint8);rgba[...,1]=((g_prime+m)*255).astype(np.uint8);rgba[...,2]=((b_prime+m)*255).astype(np.uint8)
        rgba[...,3]=(mask*255).astype(np.uint8)
        pygame.surfarray.pixels3d(self.wheel_surf)[:]=rgba[...,:3];pygame.surfarray.pixels_alpha(self.wheel_surf)[:]=rgba[...,3]
        self._update_value_surf()

    def _update_value_surf(self):
        w, h = 20, self.radius * 2
        v_range = np.linspace(1, 0, h).reshape(-1, 1)
        base_r, base_g, base_b = colorsys.hsv_to_rgb(self.h, self.s, 1.0)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[...,0]=(base_r*v_range*255).astype(np.uint8);arr[...,1]=(base_g*v_range*255).astype(np.uint8);arr[...,2]=(base_b*v_range*255).astype(np.uint8)
        pygame.surfarray.blit_array(self.value_surf, np.transpose(arr, (1, 0, 2)))

    def handle_event(self, event):
        if event.type not in(pygame.MOUSEBUTTONDOWN,pygame.MOUSEBUTTONUP,pygame.MOUSEMOTION):return False
        pos = event.pos
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(pos): self.dragging_wheel = True
            elif self.value_slider_rect.collidepoint(pos): self.dragging_value = True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1: self.dragging_wheel, self.dragging_value = False, False
        if event.type == pygame.MOUSEMOTION and (self.dragging_wheel or self.dragging_value):
            if self.dragging_wheel:
                dx, dy = pos[0]-self.x, pos[1]-self.y; dist = np.sqrt(dx**2+dy**2)
                if dist <= self.radius:
                    angle=np.arctan2(-dy,dx);self.h=(angle+np.pi)/(2*np.pi);self.s=dist/self.radius;self._update_value_surf()
            elif self.dragging_value: self.v = 1.0 - np.clip((pos[1] - self.value_slider_rect.y) / self.value_slider_rect.height, 0, 1)
            return True
        return self.dragging_wheel or self.dragging_value

    def get_color(self): r,g,b=colorsys.hsv_to_rgb(self.h,self.s,self.v);return[int(r*255),int(g*255),int(b*255)]
    def set_color(self,rgb):r,g,b=[c/255.0 for c in rgb];self.h,self.s,self.v=colorsys.rgb_to_hsv(r,g,b);self._update_value_surf()
    def draw(self,screen):
        screen.blit(self.wheel_surf,self.rect);screen.blit(self.value_surf,self.value_slider_rect)
        angle_rad=self.h*2*np.pi-np.pi;indicator_x=self.x+int(self.s*self.radius*np.cos(angle_rad));indicator_y=self.y-int(self.s*self.radius*np.sin(angle_rad))
        pygame.draw.circle(screen,(0,0,0),(indicator_x,indicator_y),5,2);pygame.draw.circle(screen,(255,255,255),(indicator_x,indicator_y),4,1)
        value_y=self.value_slider_rect.y+int((1.0-self.v)*self.value_slider_rect.height)
        pygame.draw.line(screen,(0,0,0),(self.value_slider_rect.left,value_y),(self.value_slider_rect.right,value_y),3)
        pygame.draw.line(screen,(255,255,255),(self.value_slider_rect.left,value_y),(self.value_slider_rect.right,value_y),1)