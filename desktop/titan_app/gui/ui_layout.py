"""Size top-level Qt windows in the current screen's logical pixels."""


def fit_dialog(dialog, preferred_width, preferred_height):
    parent = dialog.parentWidget()
    screen = (parent or dialog).screen().availableGeometry()
    dialog.resize(min(preferred_width, int(screen.width() * 0.96)),
                  min(preferred_height, int(screen.height() * 0.90)))
