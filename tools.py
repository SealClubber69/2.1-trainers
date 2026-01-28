import pygame
import numpy as np
import tkinter as tk
from tkinter import simpledialog
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple

import config
from ui_components import TextInputBox

class Tool(ABC):
    def __init__(self, tool_id: int, name: str, tool_type: str):
        self.id = tool_id
        self.name = name
        self.tool_type = tool_type
        self.points: List[List[float]] = []
        self.visible = True
        self.selected = False

    @abstractmethod
    def draw(self, screen: pygame.Surface, gui: Any):
        """Draw the tool on the screen. 'gui' is passed for coordinate conversion."""
        pass

    def is_complete(self) -> bool:
        return False

    def get_property_editors(self, rect: pygame.Rect, font: pygame.font.Font) -> Dict[str, TextInputBox]:
        """Returns a dictionary of TextInputBoxes for editing tool points."""
        editors = {}
        for i, p in enumerate(self.points):
            y_offset = rect.top + 40 + i * 60
            # x coordinate editor
            editors[f'p{i}_x'] = TextInputBox(rect.left + 5, y_offset, 80, 25, font, f"{p[0]:.2f}")
            # y coordinate editor
            editors[f'p{i}_y'] = TextInputBox(rect.left + 95, y_offset, 80, 25, font, f"{p[1]:.2f}")
        return editors

class Ruler(Tool):
    max_points = 2

    def __init__(self, tool_id: int, name: str, tool_type: str):
        super().__init__(tool_id, name, tool_type)

    def is_complete(self) -> bool:
        return len(self.points) == self.max_points

    def draw(self, screen: pygame.Surface, gui: Any):
        screen_points = [gui.grid_to_screen_coords(p) for p in self.points]
        color = config.COLOR_ACCENT if self.selected else config.COLOR_TOOL
        
        if len(screen_points) >= 2:
            pygame.draw.line(screen, color, screen_points[0], screen_points[1], 2)
            
            # Calculate distance in feet
            p1 = np.array(self.points[0])
            p2 = np.array(self.points[1])
            dist = np.linalg.norm(p1 - p2)
            
            # Draw label at midpoint
            mid_x = (screen_points[0][0] + screen_points[1][0]) // 2
            mid_y = (screen_points[0][1] + screen_points[1][1]) // 2 - 15
            gui.draw_label(f"{dist:.2f} ft", mid_x, mid_y, gui.FONT_SMALL, color)
            
        for p in screen_points:
            pygame.draw.circle(screen, color, p, 5)

class Protractor(Tool):
    max_points = 3

    def __init__(self, tool_id: int, name: str, tool_type: str):
        super().__init__(tool_id, name, tool_type)

    def is_complete(self) -> bool:
        return len(self.points) == self.max_points

    def draw(self, screen: pygame.Surface, gui: Any):
        screen_points = [gui.grid_to_screen_coords(p) for p in self.points]
        color = config.COLOR_ACCENT if self.selected else config.COLOR_TOOL
        
        if len(screen_points) >= 2:
            # Draw line from Vertex (p1) to Start (p0)
            pygame.draw.line(screen, color, screen_points[1], screen_points[0], 2)
            
            if len(screen_points) == 3:
                # Draw line from Vertex (p1) to End (p2)
                pygame.draw.line(screen, color, screen_points[1], screen_points[2], 2)
                
                # Calculate Angle
                v1 = np.array(self.points[0]) - np.array(self.points[1])
                v2 = np.array(self.points[2]) - np.array(self.points[1])
                norm1 = np.linalg.norm(v1)
                norm2 = np.linalg.norm(v2)
                
                if norm1 > 0 and norm2 > 0:
                    dot_product = np.dot(v1, v2)
                    angle_rad = np.arccos(np.clip(dot_product / (norm1 * norm2), -1.0, 1.0))
                    angle_deg = np.degrees(angle_rad)
                    gui.draw_label(f"{angle_deg:.1f}°", screen_points[1][0], screen_points[1][1] + 20, gui.FONT_SMALL, color)
        
        for p in screen_points:
            pygame.draw.circle(screen, color, p, 5)

class Probe(Tool):
    max_points = float('inf')

    def __init__(self, tool_id: int, name: str, tool_type: str):
        super().__init__(tool_id, name, tool_type)

    def draw(self, screen: pygame.Surface, gui: Any):
        color = config.COLOR_ACCENT if self.selected else config.COLOR_PROBE
        for p in self.points:
            pygame.draw.circle(screen, color, gui.grid_to_screen_coords(p), 5)

class TextAnnotation(Tool):
    max_points = 1

    def __init__(self, tool_id: int, name: str, tool_type: str, text: str = "Annotation"):
        super().__init__(tool_id, name, tool_type)
        self.text = text

    def is_complete(self) -> bool:
        return len(self.points) == self.max_points

    def draw(self, screen: pygame.Surface, gui: Any):
        if self.points:
            color = config.COLOR_ACCENT if self.selected else config.COLOR_TEXT
            pos = gui.grid_to_screen_coords(self.points[0])
            gui.draw_label(self.text, pos[0] + 5, pos[1] - 20, gui.FONT_SMALL, color)
            pygame.draw.circle(screen, color, pos, 3)

class ToolManager:
    def __init__(self):
        self.tools: List[Tool] = []
        self.next_tool_id: int = 0
        self.active_tool_type: Optional[str] = None
        self.selected_tool_id: Optional[int] = None

    def get_selected_tool(self) -> Optional[Tool]:
        return next((t for t in self.tools if t.id == self.selected_tool_id), None)

    def set_active_tool_type(self, tool_type: str):
        # Toggle: if clicking the same tool type, deselect it
        if self.active_tool_type == tool_type:
            self.active_tool_type = None
        else:
            self.active_tool_type = tool_type

    def add_point(self, grid_pos: Tuple[float, float]):
        if not self.active_tool_type:
            return

        # Check if there is an incomplete tool of the active type
        tool = next((t for t in self.tools if t.tool_type == self.active_tool_type and not t.is_complete()), None)

        if tool is None:
            # Create new tool
            self.next_tool_id += 1
            name = f"{self.active_tool_type.capitalize()} {self.next_tool_id}"
            
            tool_map = {
                'ruler': Ruler,
                'protractor': Protractor,
                'probe': Probe
            }
            
            if self.active_tool_type in tool_map:
                tool = tool_map[self.active_tool_type](self.next_tool_id, name, self.active_tool_type)
            elif self.active_tool_type == 'text':
                root = tk.Tk()
                root.withdraw()
                text = simpledialog.askstring("Input", "Enter annotation text:", parent=root)
                root.destroy()
                if not text:
                    return
                tool = TextAnnotation(self.next_tool_id, name, 'text', text)
            else:
                return

            self.tools.append(tool)
            self.select_tool(tool.id)

        # Add point to the tool
        tool.points.append(list(grid_pos))

        # If tool is now complete, reset active tool type (except for multi-point tools like Probe)
        if tool.is_complete():
            self.active_tool_type = None

    def select_tool(self, tool_id: int):
        self.selected_tool_id = tool_id
        for t in self.tools:
            t.selected = (t.id == tool_id)

    def deselect_all(self):
        self.selected_tool_id = None
        for t in self.tools:
            t.selected = False

    def delete_selected(self):
        if self.selected_tool_id is not None:
            self.tools = [t for t in self.tools if t.id != self.selected_tool_id]
            self.selected_tool_id = None

    def update_selected_tool_point(self, point_index: int, axis: str, value: float):
        tool = self.get_selected_tool()
        if tool and 0 <= point_index < len(tool.points):
            tool.points[point_index][0 if axis == 'x' else 1] = value