# Define multiple named action spaces as presets:

ACTION_SPACES = {
    "jump_only": {
        0: ("key", "space"),          # Jump 
        1: ("noop", None),            # No operation
    },
    "runner": {
        0: ("noop", None),
        1: ("key", "space"),          # Jump
        2: ("key", "down"),           # Duck
    },
    "platformer": {
        0: ("noop", None),
        1: ("key", "left"),
        2: ("key", "right"),
        3: ("key", "space"),          # Jump
        4: ("key", "up"),
    },
    "mouse_click": {
        0: ("noop", None),
        1: ("click", "left"),
        2: ("click", "right"),
        3: ("move", "up"),
        4: ("move", "down"),
        5: ("move", "left"),
        6: ("move", "right"),
    },
    "custom": {}                      # User-defined via config
}
