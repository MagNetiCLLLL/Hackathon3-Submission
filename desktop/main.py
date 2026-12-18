"""Launch the Titan 300 desktop from the project root."""

from titan_app.gui.window import ColumnPanel, Window, column_icon, create_app, main

__all__ = ["ColumnPanel", "Window", "column_icon", "create_app", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
