import logging_setup
import logging
import sys
import os
import atexit
import pygame
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import numpy as np
import psutil
import json
from typing import Dict, Any, Optional
from enum import Enum, auto
import matplotlib
matplotlib.use('Agg') 

import mothra_engine as engine
from mothra_engine import EngineState
import config
from ui_components import ExportDialog, VideoExportDialog, Slider, Timeline, create_gradient_lut, TextInputBox, ColorWheel
from tools import ToolManager, Tool

class AppMode(Enum):
    SIMULATION = auto()
    COLOR_MAPPER = auto()

class ControlsPanel:
    def __init__(self, rect: pygame.Rect, fonts: Dict[str, pygame.font.Font], gui_callback: 'MothraGUI'):
        self.rect = rect
        self.fonts = fonts
        self.gui = gui_callback
        self.ui_elements: Dict[str, Any] = {}
        self._setup_ui()

    def _setup_ui(self):
        m = config.UI_PADDING
        btn_h = 30
        self.ui_elements['play_button'] = pygame.Rect(self.rect.left + m, self.rect.top + 30 + m, (self.rect.width - 3*m)//2, btn_h)
        self.ui_elements['stop_button'] = pygame.Rect(self.ui_elements['play_button'].right + m, self.rect.top + 30 + m, (self.rect.width - 3*m)//2, btn_h)
        slider_y = self.ui_elements['play_button'].bottom + 40
        slider_width = self.rect.width - 2*m
        self.ui_elements['brightness_slider'] = Slider(pygame.Rect(self.rect.left + m, slider_y + 20, slider_width, 10), 0.1, 2.0, 1.0, "Brightness")
        self.ui_elements['contrast_slider'] = Slider(pygame.Rect(self.rect.left + m, slider_y + 70, slider_width, 10), 0.1, 3.0, 1.0, "Contrast")
        self.ui_elements['saturation_slider'] = Slider(pygame.Rect(self.rect.left + m, slider_y + 120, slider_width, 10), 0.0, 2.0, 1.0, "Saturation")
        grid_y = self.ui_elements['saturation_slider'].rect.bottom + 20
        self.ui_elements['toggle_grid_button'] = pygame.Rect(self.rect.left + m, grid_y, 100, 25)
        self.ui_elements['grid_spacing_input'] = TextInputBox(self.ui_elements['toggle_grid_button'].right + 10, grid_y, 60, 25, self.fonts['small'], str(self.gui.grid_spacing_ft))
        self.ui_elements['toggle_sim_grid_button'] = pygame.Rect(self.rect.left + m, grid_y + 30, 100, 25)
        mapper_y = self.ui_elements['toggle_sim_grid_button'].bottom + 15
        btn_w_large = 100 * 1.4
        self.ui_elements['edit_gradient_button'] = pygame.Rect(self.rect.centerx - btn_w_large/2, mapper_y, btn_w_large, 30)
        self.ui_elements['add_grad_keyframe_button'] = pygame.Rect(self.rect.centerx - btn_w_large/2, self.ui_elements['edit_gradient_button'].bottom + m, btn_w_large, 30)

    def handle_event(self, event: pygame.event.Event):
        pos = event.pos if hasattr(event, 'pos') else (0,0)
        is_busy = not self.gui.vis or self.gui.vis.state not in [EngineState.IDLE, EngineState.SIMULATING, EngineState.PAUSED]
        
        for slider in ['brightness_slider', 'contrast_slider', 'saturation_slider']:
            if self.ui_elements[slider].handle_event(event):
                self.gui.rebuild_lut()
        
        if self.ui_elements['grid_spacing_input'].handle_event(event) == "enter":
            self.gui.grid_spacing_ft = self.ui_elements['grid_spacing_input'].get_value()

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.ui_elements['play_button'].collidepoint(pos) and not is_busy:
                if self.gui.vis.state == EngineState.SIMULATING: self.gui.vis.pause()
                elif self.gui.vis.state == EngineState.PAUSED: self.gui.vis.resume()
                else: self.gui.vis.play()
            elif self.ui_elements['stop_button'].collidepoint(pos) and not is_busy: self.gui.vis.stop()
            elif self.ui_elements['toggle_grid_button'].collidepoint(pos): self.gui.grid_visible = not self.gui.grid_visible
            elif self.ui_elements['toggle_sim_grid_button'].collidepoint(pos): self.gui.sim_grid_visible = not self.gui.sim_grid_visible
            elif self.ui_elements['edit_gradient_button'].collidepoint(pos): self.gui.toggle_color_mapper_view()
            elif self.ui_elements['add_grad_keyframe_button'].collidepoint(pos) and not is_busy: self.gui.add_gradient_keyframe()

    def draw(self, screen: pygame.Surface, dt: int):
        self.gui.draw_label("Visual Controls", self.rect.centerx, self.rect.top + 15, self.fonts['main'], center=True)
        self.gui.draw_button(self.ui_elements['play_button'], "Pause" if self.gui.vis and self.gui.vis.state == EngineState.SIMULATING else "Play", config.COLOR_GO)
        self.gui.draw_button(self.ui_elements['stop_button'], "Stop", config.COLOR_WARN)
        for slider in ['brightness_slider', 'contrast_slider', 'saturation_slider']:
            self.ui_elements[slider].draw(screen, self.fonts['small'])
        self.gui.draw_button(self.ui_elements['toggle_grid_button'], "Hide Grid" if self.gui.grid_visible else "Show Grid", config.COLOR_TOOL)
        self.ui_elements['grid_spacing_input'].draw(screen, dt)
        self.gui.draw_label("ft", self.ui_elements['grid_spacing_input'].rect.right + 5, self.ui_elements['grid_spacing_input'].rect.centery, self.fonts['small'], center=True)
        self.gui.draw_button(self.ui_elements['toggle_sim_grid_button'], "Hide Sim Grid" if self.gui.sim_grid_visible else "Show Sim Grid", config.COLOR_TOOL)
        self.gui.draw_button(self.ui_elements['edit_gradient_button'], "Color Mapper", config.COLOR_ACCENT)
        self.gui.draw_button(self.ui_elements['add_grad_keyframe_button'], "Add Keyframe", config.COLOR_TOOL)

class PropertiesPanel:
    def __init__(self, rect: pygame.Rect, fonts: Dict[str, pygame.font.Font], gui_callback: 'MothraGUI'):
        self.rect = rect
        self.fonts = fonts
        self.gui = gui_callback
        self.current_tool: Optional[Tool] = None
        self.property_editors: Dict[str, TextInputBox] = {}

    def set_tool(self, tool: Optional[Tool]):
        if tool != self.current_tool:
            self.current_tool = tool
            self.property_editors.clear()
            if self.current_tool:
                self.property_editors = self.current_tool.get_property_editors(self.rect, self.fonts['small'])

    def handle_event(self, event: pygame.event.Event):
        for name, editor in self.property_editors.items():
            if editor.handle_event(event) == "enter":
                point_index = int(name[1])
                axis = name[3]
                self.gui.tool_manager.update_selected_tool_point(point_index, axis, editor.get_value())

    def draw(self, screen: pygame.Surface, dt: int):
        if not self.current_tool: return
        self.gui.draw_label(f"Properties: {self.current_tool.name}", self.rect.centerx, self.rect.top + 15, self.fonts['main'], center=True)
        for name, editor in self.property_editors.items():
            label_text = name.replace('_', ' ').upper()
            self.gui.draw_label(label_text, editor.rect.left, editor.rect.top - 15, self.fonts['small'])
            editor.draw(screen, dt)
            
    def is_any_input_active(self) -> bool:
        return any(editor.active for editor in self.property_editors.values())

class SidePanelManager:
    def __init__(self, rect: pygame.Rect, fonts: Dict[str, pygame.font.Font], gui: 'MothraGUI'):
        self.rect = rect
        self.controls_panel = ControlsPanel(rect, fonts, gui)
        self.properties_panel = PropertiesPanel(rect, fonts, gui)
    
    def handle_event(self, event: pygame.event.Event, selected_tool: Optional[Tool]):
        self.properties_panel.set_tool(selected_tool)
        if selected_tool:
            self.properties_panel.handle_event(event)
        else:
            self.controls_panel.handle_event(event)

    def draw(self, screen: pygame.Surface, dt: int, selected_tool: Optional[Tool]):
        pygame.draw.rect(screen, config.COLOR_UI_BG, self.rect)
        pygame.draw.rect(screen, config.COLOR_BORDER, self.rect, 1)
        if selected_tool:
            self.properties_panel.draw(screen, dt)
        else:
            self.controls_panel.draw(screen, dt)

    def is_any_input_active(self, selected_tool: Optional[Tool]) -> bool:
        if selected_tool:
            return self.properties_panel.is_any_input_active()
        return self.controls_panel.ui_elements['grid_spacing_input'].active

class MothraGUI:
    def __init__(self):
        self.vis = None
        self.app_mode = AppMode.SIMULATION
        self.tool_manager = ToolManager()
        self.process = psutil.Process(os.getpid()); self.process.cpu_percent(interval=None)
        self.cpu_usage, self.ram_usage_mb, self.last_resource_update = 0, 0, 0
        pygame.init()
        self.screen = pygame.display.set_mode((1280, 850), pygame.RESIZABLE)
        pygame.display.set_caption("Mothra Audio Weaver"); self.clock = pygame.time.Clock()
        self.FONT = pygame.font.Font(None,24); self.FONT_SMALL = pygame.font.Font(None,18); self.FONT_MONO = pygame.font.Font(pygame.font.get_default_font(),16)
        self.fonts = {'main': self.FONT, 'small': self.FONT_SMALL, 'mono': self.FONT_MONO}
        self.ui_elements = {}
        self.side_panel_manager: Optional[SidePanelManager] = None
        self.selected_speaker = None
        self.move_increment_ft = config.INCREMENT_FT
        self.grid_surface = None
        self.timeline = Timeline(pygame.Rect(0,0,1,1), 1.0, self.FONT_SMALL)
        self.grid_visible = False
        self.grid_spacing_ft = 1.0
        self.sim_grid_visible = False
        self.setup_color_mapper_ui()
        self.update_ui_layout(self.screen.get_size())

    def setup_color_mapper_ui(self):
        default_name = next((n for n,g in config.PALETTE_PRESETS.items() if g == config.DEFAULT_FREQ_GRADIENT), "Gobsmacked")
        self.selected_preset_name=default_name
        self.active_gradient=[[g[0],list(g[1])] for g in config.DEFAULT_FREQ_GRADIENT]
        self.gradient_lut=create_gradient_lut(config.DEFAULT_FREQ_GRADIENT)
        self.selected_gradient_idx = -1
        self.scroll_offset = 0
        self.mapper_freq_input=TextInputBox(0,0,100,30,self.FONT)
        self.color_wheel=ColorWheel(0,0)
        self.preset_dropdown_open=False
        self.mapper_mode='simple'

    def draw_label(self, text, x, y, font, color=config.COLOR_TEXT, center=False):
        text_surface = font.render(text, True, color)
        text_rect = text_surface.get_rect()
        if center: text_rect.center = (x, y)
        else: text_rect.topleft = (x, y)
        self.screen.blit(text_surface, text_rect)

    def _create_new_session(self, engine_instance):
        if self.vis: self.vis.close()
        self.vis = engine_instance; self.grid_surface = pygame.Surface(self.vis.grid_shape[::-1], pygame.SRCALPHA)
        self.timeline = Timeline(self.ui_elements['timeline_rect'], self.vis.duration, self.FONT_SMALL)
        self.active_gradient = [[g[0], list(g[1])] for g in config.DEFAULT_FREQ_GRADIENT]
        self.timeline.add_keyframe(0.0, self.active_gradient); self.rebuild_lut(); self.update_ui_layout(self.screen.get_size())

    def _load_mp4(self):
        if not engine.FFMPEG_AVAILABLE: 
            messagebox.showerror("Error","FFmpeg is required.")
            return
        root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
        try:
            filepath = filedialog.askopenfilename(title="Select MP4 File",filetypes=[("MP4 files","*.mp4")])
        finally:
            root.destroy()
        
        if not filepath: return
        try:
            temp_files = engine.extract_audio(filepath)
            if not any(f for f in temp_files): raise RuntimeError("Audio extraction failed.")
            audio_data, total_frames = engine.preprocess_audio(temp_files)
            if not audio_data or total_frames==0: raise RuntimeError("Failed to process audio data.")
            sim_engine=engine.AudioVisualizer(audio_data=audio_data,total_frames=total_frames,room_x=config.DEFAULT_ROOM_X,room_y=config.DEFAULT_ROOM_Y,speaker_positions_dict=config.SPEAKER_POSITIONS.copy(),temp_wavs_for_playback=temp_files)
            self._create_new_session(sim_engine)
        except Exception as e: logging.error(f"Failed to load MP4: {e}",exc_info=True); messagebox.showerror("MP4 Load Error",f"Could not load or process file.\n\nError: {e}"); self.vis=None

    def _load_hdf5(self):
        root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
        try:
            filepath = filedialog.askopenfilename(title="Select Acoustic Record",filetypes=[("HDF5 Record","*.h5")])
        finally:
            root.destroy()
            
        if not filepath: return
        try: self._create_new_session(engine.HDF5Player(filepath))
        except Exception as e: logging.error(f"Failed to load HDF5: {e}",exc_info=True); messagebox.showerror("HDF5 Load Error",f"Could not load record.\n\nError: {e}"); self.vis=None

    def _save_palette(self):
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        try:
            filepath = filedialog.asksaveasfilename(title="Save Color Palette",defaultextension=".mothra_palette",filetypes=[("Mothra Palette Files","*.mothra_palette")])
        finally:
            root.destroy()
            
        if not filepath: return
        try:
            with open(filepath, 'w') as f: json.dump(self.active_gradient, f, indent=2)
        except Exception as e: messagebox.showerror("Save Error",f"Could not save palette file.\nError: {e}")

    def _load_palette(self):
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        try:
            filepath = filedialog.askopenfilename(title="Load Color Palette",filetypes=[("Mothra Palette Files","*.mothra_palette")])
        finally:
            root.destroy()
            
        if not filepath: return
        try:
            with open(filepath,'r') as f: loaded_data=json.load(f)
            if not isinstance(loaded_data,list): raise ValueError("File is not a list.")
            valid_gradient=[[item[0],list(item[1])] for item in loaded_data if isinstance(item,list) and len(item)==2 and isinstance(item[0],(int,float)) and isinstance(item[1],list) and len(item[1])==3]
            if len(valid_gradient)!=len(loaded_data): raise ValueError("Invalid data structure in palette file.")
            self.active_gradient=sorted(valid_gradient,key=lambda x:x[0]); self.selected_gradient_idx=-1
        except Exception as e: messagebox.showerror("Load Error",f"Could not load or parse palette file.\nError: {e}")

    def rebuild_lut(self):
        if not self.vis: return
        interp_grad = self.timeline.get_interpolated_gradient(self.vis.manual_time) or self.active_gradient
        self.gradient_lut = create_gradient_lut(interp_grad)
        if isinstance(self.vis, engine.AudioVisualizer):
            sliders = self.side_panel_manager.controls_panel.ui_elements
            self.vis.set_visual_params(self.gradient_lut, sliders['brightness_slider'].value, sliders['contrast_slider'].value, sliders['saturation_slider'].value)

    def update_ui_layout(self, size):
        w,h=size;TOP_BAR_H,BOTTOM_BAR_H=40,60;PAD=config.UI_PADDING
        self.ui_elements['top_bar']=pygame.Rect(0,0,w,TOP_BAR_H);btn_w,btn_h,m=120,30,10
        self.ui_elements['load_mp4_button']=pygame.Rect(m,(TOP_BAR_H-btn_h)//2,btn_w,btn_h)
        self.ui_elements['load_hdf5_button']=pygame.Rect(self.ui_elements['load_mp4_button'].right+m,(TOP_BAR_H-btn_h)//2,btn_w,btn_h)
        self.ui_elements['export_button']=pygame.Rect(self.ui_elements['load_hdf5_button'].right+m,(TOP_BAR_H-btn_h)//2,btn_w+20,btn_h)
        self.ui_elements['export_video_button']=pygame.Rect(self.ui_elements['export_button'].right+m,(TOP_BAR_H-btn_h)//2,btn_w+20,btn_h)
        self.ui_elements['bottom_bar']=pygame.Rect(0,h-BOTTOM_BAR_H,w,BOTTOM_BAR_H)
        LAYERS_W,SIDE_W=config.LAYERS_PANEL_WIDTH,config.SIDE_PANEL_WIDTH
        self.ui_elements['layers_panel']=pygame.Rect(PAD,TOP_BAR_H+PAD,LAYERS_W,h-TOP_BAR_H-BOTTOM_BAR_H-2*PAD)
        side_panel_rect = pygame.Rect(w-SIDE_W-PAD,TOP_BAR_H+PAD,SIDE_W,h-TOP_BAR_H-BOTTOM_BAR_H-2*PAD)
        self.side_panel_manager = SidePanelManager(side_panel_rect, self.fonts, self)
        timeline_h=40;self.ui_elements['timeline_rect']=pygame.Rect(self.ui_elements['layers_panel'].right+PAD,h-BOTTOM_BAR_H-timeline_h-PAD,w-(LAYERS_W+SIDE_W+4*PAD),timeline_h)
        if hasattr(self,'timeline'):self.timeline.rect=self.ui_elements['timeline_rect']
        self.main_view_rect=pygame.Rect(self.ui_elements['layers_panel'].right+PAD,TOP_BAR_H+PAD,self.ui_elements['timeline_rect'].width,h-TOP_BAR_H-BOTTOM_BAR_H-timeline_h-3*PAD)
        if self.vis and self.main_view_rect.width > 0 and self.main_view_rect.height > 0:
            native_w, native_h = self.vis.grid_shape[1], self.vis.grid_shape[0]
            scale = min(self.main_view_rect.width/native_w,self.main_view_rect.height/native_h) if native_w>0 and native_h>0 else 1
            scaled_w,scaled_h = native_w*scale,native_h*scale
            self.grid_screen_rect = pygame.Rect(self.main_view_rect.left+(self.main_view_rect.width-scaled_w)//2,self.main_view_rect.top+(self.main_view_rect.height-scaled_h)//2,scaled_w,scaled_h)
        else: self.grid_screen_rect = pygame.Rect(self.main_view_rect.left,self.main_view_rect.top,self.main_view_rect.width,self.main_view_rect.height)
        btn_w,btn_h,m=100,30,10;self.ui_elements['res_down_button']=pygame.Rect(w-2*btn_w-2*m-80,(TOP_BAR_H-btn_h)//2,btn_w,btn_h);self.ui_elements['res_up_button']=pygame.Rect(w-btn_w-m-80,(TOP_BAR_H-btn_h)//2,btn_w,btn_h)
        y_bottom=self.ui_elements['bottom_bar'].centery;btn_w,btn_h=90,30;m=10
        self.ui_elements['ruler_button']=pygame.Rect(m,y_bottom-btn_h//2,btn_w,btn_h)
        self.ui_elements['protractor_button']=pygame.Rect(self.ui_elements['ruler_button'].right+m,y_bottom-btn_h//2,btn_w+10,btn_h)
        self.ui_elements['probe_button']=pygame.Rect(self.ui_elements['protractor_button'].right+m,y_bottom-btn_h//2,btn_w,btn_h)
        self.ui_elements['text_button']=pygame.Rect(self.ui_elements['probe_button'].right+m,y_bottom-btn_h//2,btn_w,btn_h)
        self.ui_elements['resource_info_rect']=pygame.Rect(w-650-m,self.ui_elements['bottom_bar'].top,650,self.ui_elements['bottom_bar'].height)

    def is_any_input_active(self):
        if self.app_mode == AppMode.COLOR_MAPPER: return self.mapper_freq_input.active
        elif self.app_mode == AppMode.SIMULATION: return self.side_panel_manager.is_any_input_active(self.tool_manager.get_selected_tool())
        return False

    def run(self):
        self.running = True
        while self.running:
            dt = self.clock.tick(60)
            events = pygame.event.get()
            for e in events: self.handle_event(e)
            self.draw(dt)
            pygame.display.flip()
        if self.vis: self.vis.close()
        pygame.quit()
        logging.info("Main loop finished successfully.")

    def handle_event(self, event):
        pos = event.pos if hasattr(event, 'pos') else (0,0)
        if event.type == pygame.QUIT: self.running = False; return
        if event.type == pygame.VIDEORESIZE: self.update_ui_layout(event.size); return
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_DELETE, pygame.K_BACKSPACE) and not self.is_any_input_active():
                if self.app_mode == AppMode.SIMULATION: self.tool_manager.delete_selected(); return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.app_mode == AppMode.SIMULATION:
                if self.ui_elements['load_mp4_button'].collidepoint(pos): self._load_mp4(); return
                if self.ui_elements['load_hdf5_button'].collidepoint(pos): self._load_hdf5(); return
        if self.app_mode == AppMode.SIMULATION: self.handle_simulation_view_event(event)
        elif self.app_mode == AppMode.COLOR_MAPPER: self.handle_color_mapper_view_event(event)

    def handle_simulation_view_event(self, event):
        pos = event.pos if hasattr(event, 'pos') else (0,0)
        is_busy = self.vis and (self.vis.state not in [EngineState.IDLE, EngineState.SIMULATING, EngineState.PAUSED])
        self.side_panel_manager.handle_event(event, self.tool_manager.get_selected_tool())
        if self.vis and not is_busy:
            new_time = self.timeline.handle_event(event, self.vis.manual_time)
            if new_time is not None: self.vis.seek(new_time)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.side_panel_manager.rect.collidepoint(pos):
                if self.ui_elements['export_button'].collidepoint(pos): self.run_export_dialog()
                elif self.ui_elements['export_video_button'].collidepoint(pos): self.run_video_export_dialog()
                elif self.ui_elements['res_down_button'].collidepoint(pos): self.change_resolution('down')
                elif self.ui_elements['res_up_button'].collidepoint(pos): self.change_resolution('up')
                elif self.ui_elements['ruler_button'].collidepoint(pos): self.tool_manager.set_active_tool_type('ruler')
                elif self.ui_elements['protractor_button'].collidepoint(pos): self.tool_manager.set_active_tool_type('protractor')
                elif self.ui_elements['probe_button'].collidepoint(pos): self.tool_manager.set_active_tool_type('probe')
                elif self.ui_elements['text_button'].collidepoint(pos): self.tool_manager.set_active_tool_type('text')
                elif self.ui_elements['layers_panel'].collidepoint(pos): self.handle_layers_panel_click(pos)
                elif self.grid_screen_rect.collidepoint(pos): self.handle_grid_click(pos)
                else: self.tool_manager.deselect_all()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3 and self.vis and self.grid_screen_rect.collidepoint(pos):
            clicked_speaker = next((ch for ch,spk_pos in self.vis.speakers.items() if pygame.Rect(self.grid_to_screen_coords(spk_pos)[0]-8, self.grid_to_screen_coords(spk_pos)[1]-8, 16, 16).collidepoint(pos)), None)
            if clicked_speaker: self.show_speaker_context_menu(clicked_speaker, pos)
            else: self.selected_speaker = None
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.vis and self.grid_screen_rect.collidepoint(pos):
            self.selected_speaker = next((ch for ch,spk_pos in self.vis.speakers.items() if pygame.Rect(self.grid_to_screen_coords(spk_pos)[0]-8, self.grid_to_screen_coords(spk_pos)[1]-8, 16, 16).collidepoint(pos)), None)
        elif event.type == pygame.KEYDOWN and self.vis and not is_busy:
            if self.selected_speaker:
                if event.key == pygame.K_c:
                    self.vis.speakers[self.selected_speaker] = np.array([0.0, 0.0])
                    self.vis.reset_fdtd_state()
                    self.vis.force_render_flag = True
                else: self.handle_speaker_move(event.key)

    def show_speaker_context_menu(self, speaker_name, pos):
        root = tk.Tk(); root.withdraw()
        menu = tk.Menu(root, tearoff=0)
        menu.add_command(label=f"Speaker: {speaker_name}", state="disabled")
        menu.add_separator()
        menu.add_command(label="Move to Top Wall", command=lambda: self.move_speaker_to_wall(speaker_name, 'top'))
        menu.add_command(label="Move to Bottom Wall", command=lambda: self.move_speaker_to_wall(speaker_name, 'bottom'))
        menu.add_command(label="Move to Left Wall", command=lambda: self.move_speaker_to_wall(speaker_name, 'left'))
        menu.add_command(label="Move to Right Wall", command=lambda: self.move_speaker_to_wall(speaker_name, 'right'))
        x, y = root.winfo_pointerxy()
        menu.tk_popup(x, y)

    def move_speaker_to_wall(self, speaker_name, wall):
        if not self.vis: return
        pos = self.vis.speakers[speaker_name].copy()
        padding = 0.5
        if wall == 'top': pos[1] = self.vis.room_y / 2 - padding
        elif wall == 'bottom': pos[1] = -self.vis.room_y / 2 + padding
        elif wall == 'left': pos[0] = -self.vis.room_x / 2 + padding
        elif wall == 'right': pos[0] = self.vis.room_x / 2 - padding
        self.vis.speakers[speaker_name] = pos
        self.vis.reset_fdtd_state()
        self.vis.force_render_flag = True

    def handle_color_mapper_view_event(self, event):
        pos = event.pos if hasattr(event, 'pos') else (0,0)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.app_mode = AppMode.SIMULATION
            if self.vis: self.rebuild_lut()
            return
        if 'mapper_back_button' in self.ui_elements and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.ui_elements['mapper_back_button'].collidepoint(pos):
                self.app_mode = AppMode.SIMULATION
                if self.vis: self.rebuild_lut()
                return
        if self.mapper_freq_input.handle_event(event) or self.color_wheel.handle_event(event): return
        if event.type == pygame.MOUSEWHEEL: self.scroll_offset = max(0, self.scroll_offset - event.y * 20)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            dropdown_rect = self.ui_elements.get('mapper_preset_dropdown')
            if dropdown_rect and self.preset_dropdown_open:
                options_rect = pygame.Rect(dropdown_rect.x, dropdown_rect.bottom, dropdown_rect.width, 35 * len(config.PALETTE_PRESETS))
                if not options_rect.collidepoint(pos): self.preset_dropdown_open = False; return
                for i, name in enumerate(config.PALETTE_PRESETS.keys()):
                    if pygame.Rect(dropdown_rect.x,dropdown_rect.bottom+i*35,dropdown_rect.width,35).collidepoint(pos):
                        self.selected_preset_name = name; self.active_gradient = [list(stop) for stop in config.PALETTE_PRESETS[name]]
                        self.selected_gradient_idx, self.preset_dropdown_open = -1, False; return
                return
            if dropdown_rect and dropdown_rect.collidepoint(pos): self.preset_dropdown_open = True; return
            list_rect = pygame.Rect(self.main_view_rect.x + 20, self.main_view_rect.y + 80, 300, self.main_view_rect.height - 120)
            if list_rect.collidepoint(pos):
                clicked_idx = (pos[1] - list_rect.y + self.scroll_offset) // 35
                if 0 <= clicked_idx < len(self.active_gradient):
                    self.selected_gradient_idx = clicked_idx; freq, color = self.active_gradient[clicked_idx]
                    self.mapper_freq_input.text = f"{freq:.1f}"; self.color_wheel.set_color(color)
            if self.ui_elements.get('mapper_mode_toggle_btn').collidepoint(pos): self.mapper_mode='advanced' if self.mapper_mode=='simple' else 'simple'
            elif self.ui_elements.get('mapper_save_btn').collidepoint(pos): self._save_palette()
            elif self.ui_elements.get('mapper_load_btn').collidepoint(pos): self._load_palette()
            elif self.mapper_mode == 'simple':
                if self.ui_elements.get('mapper_add_btn').collidepoint(pos):self.active_gradient.append([self.mapper_freq_input.get_value(),self.color_wheel.get_color()]);self.active_gradient.sort(key=lambda x:x[0])
                elif self.ui_elements.get('mapper_update_btn').collidepoint(pos) and self.selected_gradient_idx!=-1:self.active_gradient[self.selected_gradient_idx]=[self.mapper_freq_input.get_value(),self.color_wheel.get_color()];self.active_gradient.sort(key=lambda x:x[0])
                elif self.ui_elements.get('mapper_remove_btn').collidepoint(pos) and self.selected_gradient_idx!=-1:self.active_gradient.pop(self.selected_gradient_idx);self.selected_gradient_idx=-1
            elif self.mapper_mode == 'advanced':
                if self.ui_elements.get('adv_add_oct_up_btn').collidepoint(pos):self.add_harmonic_stop(2.0)
                elif self.ui_elements.get('adv_add_oct_down_btn').collidepoint(pos):self.add_harmonic_stop(0.5)
                elif self.ui_elements.get('adv_add_p5_btn').collidepoint(pos):self.add_harmonic_stop(1.5)
                elif self.ui_elements.get('adv_apply_neon_btn').collidepoint(pos):self.apply_neon_effect_to_selected()

    def draw(self, dt):
        self.screen.fill(config.COLOR_BACKGROUND)
        if self.app_mode == AppMode.SIMULATION: self.draw_simulation_view(dt)
        elif self.app_mode == AppMode.COLOR_MAPPER: self.draw_color_mapper_view(dt)

    def draw_simulation_view(self, dt):
        is_data_loaded = self.vis is not None
        if is_data_loaded:
            if self.vis.state != EngineState.IDLE and self.vis.state != EngineState.CLOSED: self.draw_status_overlay()
            self.draw_grid_and_overlays()
        else: self.draw_empty_view("Load an MP4 or HDF5 file to begin.")
        self.draw_top_bar(); self.draw_layers_panel(); self.draw_side_panel(dt); self.draw_bottom_panel()
        if is_data_loaded: self.timeline.draw(self.screen)

    def draw_grid_and_overlays(self):
        if not self.vis or self.grid_screen_rect.width <= 0 or self.grid_screen_rect.height <= 0:
            pygame.draw.rect(self.screen, config.COLOR_BORDER, self.main_view_rect, 1); return
        sliders = self.side_panel_manager.controls_panel.ui_elements
        if isinstance(self.vis, engine.AudioVisualizer):
            pixel_data_raw = self.vis.get_latest_frame()
            if pixel_data_raw is not None:
                pygame.transform.scale(pygame.image.frombuffer(pixel_data_raw,self.vis.grid_shape[::-1],"RGBA"),self.grid_screen_rect.size,self.screen.subsurface(self.grid_screen_rect))
        elif isinstance(self.vis, engine.HDF5Player):
            self.vis.update_frame()
            pixel_data=engine.render_pixels_cpu(self.vis.mag_grid,self.vis.freq_grid,self.gradient_lut.astype(np.float32),float(sliders['brightness_slider'].value),float(sliders['contrast_slider'].value),float(sliders['saturation_slider'].value),float(config.MIN_FREQ_HZ),float(config.LOG_MIN_FREQ),float(config.LOG_MAX_FREQ-config.LOG_MIN_FREQ),1.0)
            pygame.transform.scale(pygame.image.frombuffer(pixel_data.tobytes(),self.vis.grid_shape[::-1],"RGBA"),self.grid_screen_rect.size,self.screen.subsurface(self.grid_screen_rect))
        if self.grid_visible: self.draw_grid_overlay()
        if self.sim_grid_visible: self.draw_sim_grid_overlay()
        pygame.draw.rect(self.screen, config.COLOR_BORDER, self.grid_screen_rect, 1)
        if self.vis:
            for ch, pos in self.vis.speakers.items():
                px, py = self.grid_to_screen_coords(pos); is_selected = ch == self.selected_speaker
                pygame.draw.circle(self.screen, (255, 255, 0) if is_selected else (220, 220, 220), (px, py), 8)
                if is_selected: pygame.draw.circle(self.screen, config.COLOR_BACKGROUND, (px, py), 8, 2)
                self.screen.blit(self.FONT_SMALL.render(ch, True, (255,255,255)), self.FONT_SMALL.render(ch, True, (255,255,255)).get_rect(center=(px, py-15)))
            for tool in self.tool_manager.tools:
                if tool.visible: tool.draw(self.screen, self)

    def draw_grid_overlay(self):
        if not self.vis or self.grid_spacing_ft <= 0: return
        room_x, room_y = self.vis.room_x, self.vis.room_y
        x_coords = np.arange(0, room_x / 2 + self.grid_spacing_ft, self.grid_spacing_ft)
        x_coords = np.concatenate([-x_coords[1:], x_coords])
        for x in x_coords:
            start, end = self.grid_to_screen_coords((x, -room_y/2)), self.grid_to_screen_coords((x, room_y/2))
            pygame.draw.line(self.screen, config.COLOR_GRID, start, end, 1)
        y_coords = np.arange(0, room_y / 2 + self.grid_spacing_ft, self.grid_spacing_ft)
        y_coords = np.concatenate([-y_coords[1:], y_coords])
        for y in y_coords:
            start, end = self.grid_to_screen_coords((-room_x/2, y)), self.grid_to_screen_coords((room_x/2, y))
            pygame.draw.line(self.screen, config.COLOR_GRID, start, end, 1)

    def draw_sim_grid_overlay(self):
        if not self.vis or not self.sim_grid_visible: return
        sim_h, sim_w = self.vis.grid_shape
        screen_w, screen_h = self.grid_screen_rect.size
        cell_w, cell_h = screen_w / sim_w, screen_h / sim_h
        if cell_w < 4 or cell_h < 4: return 
        for i in range(1, sim_w):
            x = self.grid_screen_rect.left + i * cell_w
            pygame.draw.line(self.screen, config.COLOR_SIM_GRID, (x, self.grid_screen_rect.top), (x, self.grid_screen_rect.bottom), 1)
        for i in range(1, sim_h):
            y = self.grid_screen_rect.top + i * cell_h
            pygame.draw.line(self.screen, config.COLOR_SIM_GRID, (self.grid_screen_rect.left, y), (self.grid_screen_rect.right, y), 1)

    def draw_empty_view(self, message):
        self.update_ui_layout(self.screen.get_size())
        pygame.draw.rect(self.screen, config.COLOR_UI_BG_DARK, self.main_view_rect, border_radius=8); self.draw_label(message, self.main_view_rect.centerx, self.main_view_rect.centery, self.FONT, center=True)

    def draw_top_bar(self):
        pygame.draw.rect(self.screen, config.COLOR_UI_BG, self.ui_elements['top_bar'])
        pygame.draw.line(self.screen, config.COLOR_BORDER, self.ui_elements['top_bar'].bottomleft, self.ui_elements['top_bar'].bottomright)
        if self.app_mode == AppMode.SIMULATION:
            self.draw_button(self.ui_elements['load_mp4_button'], "Load MP4", config.COLOR_ACCENT)
            self.draw_button(self.ui_elements['load_hdf5_button'], "Load Record", config.COLOR_ACCENT)
            if self.vis and self.vis.can_export:
                self.draw_button(self.ui_elements['export_button'], "Export Record", config.COLOR_GO)
                self.draw_button(self.ui_elements['export_video_button'], "Export Video", config.COLOR_GO)
            if self.vis:
                self.draw_button(self.ui_elements['res_down_button'], "< Res", config.COLOR_TOOL)
                self.draw_button(self.ui_elements['res_up_button'], "Res >", config.COLOR_TOOL)
                res_text = f"{self.vis.grid_shape[1]}x{self.vis.grid_shape[0]}"
                self.draw_label(res_text, self.ui_elements['res_up_button'].right + 40, self.ui_elements['top_bar'].centery, self.FONT, center=True)

    def draw_layers_panel(self):
        pygame.draw.rect(self.screen, config.COLOR_UI_BG, self.ui_elements['layers_panel'])
        pygame.draw.rect(self.screen, config.COLOR_BORDER, self.ui_elements['layers_panel'], 1)
        self.draw_label("Layers & Tools", self.ui_elements['layers_panel'].centerx, self.ui_elements['layers_panel'].top + 15, self.FONT, center=True)
        y_offset = self.ui_elements['layers_panel'].top + 40
        for tool in self.tool_manager.tools:
            row_rect = pygame.Rect(self.ui_elements['layers_panel'].left + 5, y_offset, self.ui_elements['layers_panel'].width - 10, 25)
            bg_color = config.COLOR_ACCENT if tool.selected else (config.COLOR_UI_BG_DARK if tool.visible else config.COLOR_DISABLED)
            pygame.draw.rect(self.screen, bg_color, row_rect, border_radius=4)
            self.draw_label(tool.name, row_rect.left + 5, row_rect.centery, self.FONT_SMALL, config.COLOR_BACKGROUND if tool.selected else config.COLOR_TEXT, center=True)
            y_offset += 30

    def draw_side_panel(self, dt):
        self.side_panel_manager.draw(self.screen, dt, self.tool_manager.get_selected_tool())

    def draw_bottom_panel(self):
        pygame.draw.rect(self.screen, config.COLOR_UI_BG, self.ui_elements['bottom_bar'])
        pygame.draw.line(self.screen, config.COLOR_BORDER, self.ui_elements['bottom_bar'].topleft, self.ui_elements['bottom_bar'].topright)
        if self.app_mode == AppMode.SIMULATION:
            self.draw_button(self.ui_elements['ruler_button'], "Ruler", config.COLOR_TOOL if self.tool_manager.active_tool_type == 'ruler' else config.COLOR_UI_BG_DARK)
            self.draw_button(self.ui_elements['protractor_button'], "Protractor", config.COLOR_TOOL if self.tool_manager.active_tool_type == 'protractor' else config.COLOR_UI_BG_DARK)
            self.draw_button(self.ui_elements['probe_button'], "Probe", config.COLOR_TOOL if self.tool_manager.active_tool_type == 'probe' else config.COLOR_UI_BG_DARK)
            self.draw_button(self.ui_elements['text_button'], "Text", config.COLOR_TOOL if self.tool_manager.active_tool_type == 'text' else config.COLOR_UI_BG_DARK)
        if pygame.time.get_ticks() - self.last_resource_update > 1000:
            self.cpu_usage = self.process.cpu_percent()
            self.ram_usage_mb = self.process.memory_info().rss / 1024 / 1024
            self.last_resource_update = pygame.time.get_ticks()
        info_text = f"CPU: {self.cpu_usage:.1f}% | RAM: {self.ram_usage_mb:.0f} MB"
        if self.vis and self.app_mode == AppMode.SIMULATION:
            info_text += f" | Grid: {self.vis.grid_shape[1]}x{self.vis.grid_shape[0]} | Time: {self.vis.manual_time:.2f}s"
        info_rect = self.FONT_MONO.render(info_text, True, config.COLOR_TEXT).get_rect(centery=self.ui_elements['bottom_bar'].centery, right=self.screen.get_width() - 20)
        self.screen.blit(self.FONT_MONO.render(info_text, True, config.COLOR_TEXT), info_rect)

    def draw_status_overlay(self):
        if not self.vis: return
        status_text = ""
        if self.vis.state == EngineState.EXPORTING_HDF5:
            status = self.vis.export_status
            status_text = f"EXPORTING: {status['stage']} ({status['progress']*100:.1f}%)"
        elif self.vis.state == EngineState.EXPORTING_VIDEO:
            status = self.vis.video_export_status
            status_text = f"RENDERING VIDEO: {status['stage']} ({status['progress']*100:.1f}%)"
        elif self.vis.state == EngineState.GENERATING_WAVETABLE:
            status_text = f"GENERATING WAVETABLE: {self.vis.wavetable_progress*100:.1f}%"
        if status_text:
            overlay_rect = pygame.Rect(0, 0, 400, 50)
            overlay_rect.center = self.main_view_rect.center
            pygame.draw.rect(self.screen, (0, 0, 0, 200), overlay_rect, border_radius=10)
            self.draw_label(status_text, overlay_rect.centerx, overlay_rect.centery, self.FONT, config.COLOR_ACCENT, center=True)

    def draw_color_mapper_view(self, dt):
        self.draw_top_bar(); self.draw_bottom_panel()
        view_rect = pygame.Rect(0, 40, self.screen.get_width(), self.screen.get_height() - 80)
        pygame.draw.rect(self.screen, config.COLOR_UI_BG_DARK, view_rect)
        self.ui_elements['mapper_back_button'] = pygame.Rect(view_rect.left + 20, view_rect.top + 20, 100, 30)
        self.draw_button(self.ui_elements['mapper_back_button'], "< Back", config.COLOR_WARN)
        self.draw_label("Frequency-Color Mapper", view_rect.centerx, view_rect.top + 30, self.FONT, center=True)
        dropdown_rect = pygame.Rect(view_rect.right - 220, view_rect.top + 20, 200, 30)
        self.ui_elements['mapper_preset_dropdown'] = dropdown_rect
        pygame.draw.rect(self.screen, config.COLOR_UI_BG, dropdown_rect, border_radius=5)
        self.draw_label(self.selected_preset_name, dropdown_rect.centerx, dropdown_rect.centery, self.FONT_SMALL, center=True)
        if self.preset_dropdown_open:
            for i, name in enumerate(config.PALETTE_PRESETS.keys()):
                rect = pygame.Rect(dropdown_rect.x, dropdown_rect.bottom + i*35, dropdown_rect.width, 35)
                pygame.draw.rect(self.screen, config.COLOR_UI_BG_DARK, rect); pygame.draw.rect(self.screen, config.COLOR_BORDER, rect, 1)
                self.draw_label(name, rect.centerx, rect.centery, self.FONT_SMALL, center=True)
        list_rect = pygame.Rect(view_rect.x + 20, view_rect.y + 80, 300, view_rect.height - 120)
        pygame.draw.rect(self.screen, config.COLOR_UI_BG, list_rect, border_radius=5)
        clip_rect = list_rect.inflate(-10, -10); self.screen.set_clip(clip_rect)
        for i, (freq, color) in enumerate(self.active_gradient):
            y = list_rect.y + 10 + i * 35 - self.scroll_offset
            row_rect = pygame.Rect(list_rect.x + 10, y, list_rect.width - 20, 30)
            if row_rect.bottom < list_rect.top or row_rect.top > list_rect.bottom: continue
            bg_col = config.COLOR_ACCENT if i == self.selected_gradient_idx else config.COLOR_UI_BG_DARK
            pygame.draw.rect(self.screen, bg_col, row_rect, border_radius=3)
            pygame.draw.rect(self.screen, color, (row_rect.left + 5, row_rect.top + 5, 20, 20), border_radius=2)
            self.draw_label(f"{freq:.1f} Hz", row_rect.left + 35, row_rect.centery, self.FONT_SMALL, center=True)
        self.screen.set_clip(None)
        editor_x = list_rect.right + 40
        self.color_wheel.x, self.color_wheel.y = editor_x + 100, view_rect.centery - 50
        self.color_wheel.rect.center = (self.color_wheel.x, self.color_wheel.y)
        self.color_wheel.value_slider_rect.topleft = (self.color_wheel.x + self.color_wheel.radius + 10, self.color_wheel.y - self.color_wheel.radius)
        self.color_wheel.draw(self.screen)
        self.mapper_freq_input.rect.topleft = (editor_x, self.color_wheel.rect.bottom + 20)
        self.mapper_freq_input.draw(self.screen, dt)
        self.draw_label("Hz", self.mapper_freq_input.rect.right + 10, self.mapper_freq_input.rect.centery, self.FONT, center=True)
        btn_y = self.mapper_freq_input.rect.bottom + 30
        self.ui_elements['mapper_mode_toggle_btn'] = pygame.Rect(editor_x, view_rect.top + 70, 150, 30)
        self.draw_button(self.ui_elements['mapper_mode_toggle_btn'], f"Mode: {self.mapper_mode.title()}", config.COLOR_TOOL)
        if self.mapper_mode == 'simple':
            self.ui_elements['mapper_add_btn'] = pygame.Rect(editor_x, btn_y, 100, 30)
            self.ui_elements['mapper_update_btn'] = pygame.Rect(editor_x + 110, btn_y, 100, 30)
            self.ui_elements['mapper_remove_btn'] = pygame.Rect(editor_x + 220, btn_y, 100, 30)
            self.draw_button(self.ui_elements['mapper_add_btn'], "Add", config.COLOR_GO)
            self.draw_button(self.ui_elements['mapper_update_btn'], "Update", config.COLOR_ACCENT)
            self.draw_button(self.ui_elements['mapper_remove_btn'], "Remove", config.COLOR_WARN)
        else:
            self.ui_elements['adv_add_oct_up_btn'] = pygame.Rect(editor_x, btn_y, 120, 30)
            self.ui_elements['adv_add_oct_down_btn'] = pygame.Rect(editor_x + 130, btn_y, 120, 30)
            self.ui_elements['adv_add_p5_btn'] = pygame.Rect(editor_x, btn_y + 40, 120, 30)
            self.ui_elements['adv_apply_neon_btn'] = pygame.Rect(editor_x + 130, btn_y + 40, 120, 30)
            self.draw_button(self.ui_elements['adv_add_oct_up_btn'], "+ Octave", config.COLOR_TOOL)
            self.draw_button(self.ui_elements['adv_add_oct_down_btn'], "- Octave", config.COLOR_TOOL)
            self.draw_button(self.ui_elements['adv_add_p5_btn'], "+ Perf 5th", config.COLOR_TOOL)
            self.draw_button(self.ui_elements['adv_apply_neon_btn'], "Neon Effect", config.COLOR_ACCENT)
        self.ui_elements['mapper_save_btn'] = pygame.Rect(view_rect.right - 110, view_rect.bottom - 40, 100, 30)
        self.ui_elements['mapper_load_btn'] = pygame.Rect(view_rect.right - 220, view_rect.bottom - 40, 100, 30)
        self.draw_button(self.ui_elements['mapper_save_btn'], "Save", config.COLOR_ACCENT)
        self.draw_button(self.ui_elements['mapper_load_btn'], "Load", config.COLOR_ACCENT)

    def draw_button(self, rect, text, color):
        mouse_pos = pygame.mouse.get_pos()
        is_hovered = rect.collidepoint(mouse_pos)
        draw_color = tuple(min(c + 30, 255) for c in color) if is_hovered else color
        pygame.draw.rect(self.screen, draw_color, rect, border_radius=5)
        self.draw_label(text, rect.centerx, rect.centery, self.FONT_SMALL, config.COLOR_BACKGROUND, center=True)

    def grid_to_screen_coords(self, grid_pos):
        if not self.vis: return (0, 0)
        gx, gy = grid_pos
        rel_x = (gx + self.vis.room_x / 2) / self.vis.room_x
        rel_y = (-gy + self.vis.room_y / 2) / self.vis.room_y
        sx = self.grid_screen_rect.left + rel_x * self.grid_screen_rect.width
        sy = self.grid_screen_rect.top + rel_y * self.grid_screen_rect.height
        return int(sx), int(sy)

    def change_resolution(self, direction):
        if self.vis:
            self.vis.change_grid_resolution(direction)
            self.update_ui_layout(self.screen.get_size())

    def handle_speaker_move(self, key):
        if not self.vis or not self.selected_speaker: return
        pos = self.vis.speakers[self.selected_speaker]
        if key == pygame.K_LEFT: pos[0] -= self.move_increment_ft
        elif key == pygame.K_RIGHT: pos[0] += self.move_increment_ft
        elif key == pygame.K_UP: pos[1] += self.move_increment_ft
        elif key == pygame.K_DOWN: pos[1] -= self.move_increment_ft
        self.vis.speakers[self.selected_speaker] = pos
        self.vis.reset_fdtd_state()
        self.vis.force_render_flag = True

    def run_export_dialog(self):
        if not self.vis: return
        root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
        try:
            dialog = ExportDialog(root)
            if dialog.result: self.vis.start_export_in_thread(os.getcwd(), dialog.result['resolutions'], dialog.result['metadata'])
        finally: root.destroy()

    def run_video_export_dialog(self):
        if not self.vis: return
        root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
        filepath = None
        try:
            dialog = VideoExportDialog(root)
            if dialog.result: filepath = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4 Video", "*.mp4")])
        finally: root.destroy()
        if filepath:
            config_data = dialog.result; config_data['filepath'] = filepath
            self.vis.start_video_export_in_thread(config_data)

    def handle_layers_panel_click(self, pos):
        y_offset = self.ui_elements['layers_panel'].top + 40
        for tool in self.tool_manager.tools:
            row_rect = pygame.Rect(self.ui_elements['layers_panel'].left + 5, y_offset, self.ui_elements['layers_panel'].width - 10, 25)
            if row_rect.collidepoint(pos):
                if tool.selected: tool.visible = not tool.visible
                else: self.tool_manager.select_tool(tool.id)
                return
            y_offset += 30

    def handle_grid_click(self, pos):
        if not self.vis: return
        rel_x = (pos[0] - self.grid_screen_rect.left) / self.grid_screen_rect.width
        rel_y = (pos[1] - self.grid_screen_rect.top) / self.grid_screen_rect.height
        gx = (rel_x * self.vis.room_x) - (self.vis.room_x / 2)
        gy = -((rel_y * self.vis.room_y) - (self.vis.room_y / 2))
        self.tool_manager.add_point((gx, gy))

    def add_gradient_keyframe(self):
        if self.vis: self.timeline.add_keyframe(self.vis.manual_time, [list(x) for x in self.active_gradient])

    def add_harmonic_stop(self, multiplier):
        if self.selected_gradient_idx != -1:
            base_freq, base_color = self.active_gradient[self.selected_gradient_idx]
            new_freq = base_freq * multiplier
            if new_freq <= config.MAX_FREQ_HZ:
                self.active_gradient.append([new_freq, base_color])
                self.active_gradient.sort(key=lambda x: x[0])

    def apply_neon_effect_to_selected(self):
        if self.selected_gradient_idx != -1:
            freq, color = self.active_gradient[self.selected_gradient_idx]
            r, g, b = [c/255.0 for c in color]
            h, s, v = colorsys.rgb_to_hsv(r, g, b)
            new_rgb = [int(c*255) for c in colorsys.hsv_to_rgb(h, 1.0, 1.0)]
            self.active_gradient[self.selected_gradient_idx][1] = new_rgb

def main():
    atexit.register(engine.cleanup_temp_files)
    gui = None
    try:
        gui = MothraGUI()
        gui.run()
    except Exception:
        logging.critical("A critical error occurred in the main application loop.", exc_info=True)
    finally:
        if gui and gui.vis: gui.vis.close()
        pygame.quit()
        logging.info("Mothra application shut down.")

if __name__ == "__main__":
    main()