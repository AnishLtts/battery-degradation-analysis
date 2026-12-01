"""
Entry point for the packaged Windows app (BatteryIntelligence.exe).

Normal start: opens the desktop GUI.
With --run-pipeline: runs the analysis pipeline (core/a_capability_engine.py),
reading the dataset path from standard input. The GUI uses this form to run
each analysis in its own process.
"""

import runpy
import sys
from pathlib import Path


def main():
    if "--run-pipeline" in sys.argv:
        # The pipeline prints check marks; make sure its output is UTF-8 even
        # when redirected (the packaged app ignores PYTHONIOENCODING).
        for stream in (sys.stdout, sys.stderr):
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        core = base / "core"
        sys.path[:0] = [str(core), str(base)]
        runpy.run_path(str(core / "a_capability_engine.py"), run_name="__main__")
        return

    import gui_app

    gui_app.BatteryApp().mainloop()


if __name__ == "__main__":
    main()
