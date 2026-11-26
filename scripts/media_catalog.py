"""Read-only tools and answer keys for a small, reproducible local media library."""
import sqlite3


def open_library():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE clips (title TEXT PRIMARY KEY, project TEXT, speaker TEXT, camera TEXT,
                            kind TEXT, seconds INTEGER, fps INTEGER, loudness INTEGER, rating INTEGER);
        INSERT INTO clips VALUES
        ('Dock arrival', 'Harbor', 'Maya', 'A', 'interview', 87, 24, -20, 4),
        ('Ferry horn', 'Harbor', 'Eli', 'B', 'field', 42, 60, -12, 3),
        ('Night crossing', 'Harbor', 'Maya', 'B', 'field', 135, 30, -26, 5),
        ('Harbor credits', 'Harbor', NULL, 'A', 'title', 16, 24, -32, 2),
        ('Opening bell', 'Market', 'Eli', 'A', 'interview', 94, 30, -15, 4),
        ('Spice stalls', 'Market', 'Nora', 'B', 'field', 78, 60, -22, 5),
        ('Vendor portrait', 'Market', 'Maya', 'A', 'interview', 115, 24, -18, 3),
        ('Market credits', 'Market', NULL, 'B', 'title', 12, 24, -31, 2),
        ('First light', 'Ridge', 'Nora', 'C', 'field', 125, 60, -27, 4),
        ('Summit notes', 'Ridge', 'Eli', 'C', 'interview', 102, 30, -16, 5),
        ('Trail slate', 'Ridge', NULL, 'A', 'title', 9, 24, -33, 2);
        PRAGMA query_only = ON;
    """)
    return db


# Each schema names one bound text argument. Queries return rows in a stable order.
TOOLS = {}
for field, label in [
    ("project", "editing project"), ("speaker", "credited speaker"), ("camera", "camera identifier"),
]:
    for metric, description, select, suffix in [
        ("titles", "List all clip titles alphabetically", "title", "ORDER BY title"),
        ("count", "Count the clips", "count(*)", ""),
        ("runtime", "Add the running times of all clips in seconds", "sum(seconds)", ""),
        ("longest", "Find the title of the longest clip", "title", "ORDER BY seconds DESC, title LIMIT 1"),
        ("shortest", "Find the title of the shortest clip", "title", "ORDER BY seconds, title LIMIT 1"),
        ("loudest", "Find the title of the clip with the highest audio loudness", "title",
         "ORDER BY loudness DESC, title LIMIT 1"),
        ("quietest", "Find the title of the clip with the lowest audio loudness", "title",
         "ORDER BY loudness, title LIMIT 1"),
        ("best_rated", "Find the title with the highest editorial star rating", "title",
         "ORDER BY rating DESC, title LIMIT 1"),
    ]:
        TOOLS[f"{field}_{metric}"] = (
            field, f"{description} for the specified {label}.",
            f"SELECT {select} FROM clips WHERE {field} = ? COLLATE NOCASE {suffix}",
        )

for field, description in [
    ("project", "editing project it belongs to"), ("speaker", "name of its credited speaker"),
    ("camera", "camera identifier used to film it"), ("kind", "type of material, such as interview or field"),
    ("seconds", "running time in seconds"), ("fps", "frame rate in frames per second"),
    ("loudness", "audio loudness in LUFS"), ("rating", "editorial rating in stars"),
]:
    TOOLS[f"clip_{field}"] = (
        "title", f"Look up one clip by its exact title and return its {description}.",
        f"SELECT {field} FROM clips WHERE title = ? COLLATE NOCASE",
    )


def schema(name):
    argument, description, _ = TOOLS[name]
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {argument: {"type": "string"}},
                       "required": [argument], "additionalProperties": False},
    }}


def execute(db, name, arguments):
    argument, _, sql = TOOLS[name]
    if not isinstance(arguments, dict) or set(arguments) != {argument} or not isinstance(arguments[argument], str):
        raise ValueError(f"Expected one string argument named {argument}")
    return [row[0] for row in db.execute(sql, (arguments[argument],))]


# Each task has one intended operation. Expected answers are hand-written independently of the SQL.
# The warm-up uses a separate instruction and is excluded from every metric.
WARMUP = ("warmup", "Which camera recorded Dock arrival?", "clip_camera", "Dock arrival", ["A"])
TASKS = [
    ("p01", "How many seconds of material do we have altogether in Harbor?", "project_runtime", "Harbor", [280]),
    ("p02", "Give me the name of the shortest take in the Market project.", "project_shortest", "Market", ["Market credits"]),
    ("p03", "Which clip in Ridge has the strongest audio level?", "project_loudest", "Ridge", ["Summit notes"]),
    ("p04", "Which Harbor shot got the most stars from our editor?", "project_best_rated", "Harbor", ["Night crossing"]),
    ("s01", "How many clips credit Maya as the speaker?", "speaker_count", "Maya", [3]),
    ("s02", "Of the takes featuring Eli, which has the lowest sound level?", "speaker_quietest", "Eli", ["Summit notes"]),
    ("s03", "What is Nora's longest appearance called?", "speaker_longest", "Nora", ["First light"]),
    ("s04", "List every clip Maya speaks in, sorted by title.", "speaker_titles", "Maya", ["Dock arrival", "Night crossing", "Vendor portrait"]),
    ("c01", "How much footage in seconds did camera B record in total?", "camera_runtime", "B", [267]),
    ("c02", "Name the briefest clip filmed with camera C.", "camera_shortest", "C", ["Summit notes"]),
    ("c03", "How many takes came from camera A?", "camera_count", "A", [5]),
    ("c04", "Which shot from camera B has the hottest audio?", "camera_loudest", "B", ["Ferry horn"]),
    ("t01", "At how many frames per second was Spice stalls recorded?", "clip_fps", "Spice stalls", [60]),
    ("t02", "Who is talking in Vendor portrait?", "clip_speaker", "Vendor portrait", ["Maya"]),
    ("t03", "Which project does First light belong to?", "clip_project", "First light", ["Ridge"]),
    ("t04", "Give me the loudness in LUFS of Night crossing.", "clip_loudness", "Night crossing", [-26]),
]
