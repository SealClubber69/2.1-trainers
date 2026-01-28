# logging_setup.py

import logging
import os
import sys
import time
import traceback
from tkinter import messagebox
import tkinter as tk

LOGS_DIR = "LOGS"
os.makedirs(LOGS_DIR, exist_ok=True)

# 1. Setup for the main, verbose log file
log_filename = os.path.join(LOGS_DIR, f"mothra_log_{time.strftime('%Y%m%d-%H%M%S')}.txt")
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] (%(threadName)-10s) %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(log_filename, mode='w', encoding='utf-8')
    ]
)

# 2. Setup for a cleaner console output
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
console_handler.setFormatter(console_formatter)
logging.getLogger().addHandler(console_handler)

# 3. Silence overly verbose third-party loggers
# // FIX: Prevent third-party libraries from flooding debug logs.
logging.getLogger('librosa').setLevel(logging.WARNING)
logging.getLogger('numba').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)


# 4. Global Unhandled Exception Catcher (sys.excepthook)
def handle_exception(exc_type, exc_value, exc_traceback):
    """
    This function is called for any unhandled exception.
    It logs the full traceback to a dedicated crash file and shows a user-friendly message.
    """
    # Log the exception to the main log file first
    logging.critical("Unhandled exception caught by sys.excepthook:", exc_info=(exc_type, exc_value, exc_traceback))

    # Create a dedicated crash log file
    crash_log_filename = os.path.join(LOGS_DIR, f"crash_{time.strftime('%Y%m%d-%H%M%S')}.txt")
    try:
        with open(crash_log_filename, 'w', encoding='utf-8') as f:
            f.write("--- MOTHRA CRITICAL ERROR ---\n\n")
            traceback.print_exception(exc_type, exc_value, exc_traceback, file=f)
    except Exception as e:
        print(f"Failed to write crash log: {e}")


    # Show a user-friendly error message
    error_message = (
        "A critical error occurred and the application must close.\n\n"
        f"A detailed crash report has been saved to:\n{os.path.abspath(crash_log_filename)}"
    )
    
    # We need a Tk root to show a message box, but we don't want the window to appear.
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror("Fatal Error", error_message)
    
    # Ensure the application exits
    sys.exit(1)

# Set the global exception hook
sys.excepthook = handle_exception

# Initial log message
logging.info("Logging initialized. All output will be saved to %s", log_filename)
logging.debug("Verbose DEBUG logging is enabled for the file log.")