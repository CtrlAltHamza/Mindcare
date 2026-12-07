"""Generate report diagrams and clearly labeled UI/logo placeholders."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon, Rectangle


OUT = Path(__file__).resolve().parent
NAVY = "#17324D"
BLUE = "#DCEBFA"
TEAL = "#DDF2EC"
GOLD = "#FFF0CE"
GREY = "#F2F4F7"
INK = "#263746"


def setup(size=(12, 7)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def node(ax, x, y, w, h, title, body="", color=BLUE, fs=9):
    ax.add_patch(
        Rectangle((x, y), w, h, linewidth=1.4, edgecolor=NAVY, facecolor=color)
    )
    ax.text(
        x + w / 2,
        y + h - 0.15,
        title,
        ha="center",
        va="top",
        fontsize=fs,
        weight="bold",
        color=NAVY,
    )
    if body:
        ax.text(
            x + 0.12,
            y + h - 0.47,
            body,
            ha="left",
            va="top",
            fontsize=max(fs - 1, 7),
            color=INK,
            linespacing=1.25,
        )


def arrow(ax, start, end, label=None, dashed=False, rad=0.0, fs=8):
    style = "--" if dashed else "-"
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.15,
        color=INK,
        linestyle=style,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(patch)
    if label:
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(mid[0], mid[1] + 0.1, label, fontsize=fs, ha="center", color=INK)


def architecture():
    fig, ax = setup((13, 7))
    ax.set_title("MindCare layered architecture", color=NAVY, fontsize=16, weight="bold")
    layers = [
        (6.4, "Presentation", "React student and counsellor portal\nExpress frontend API"),
        (4.9, "HTTP and access", "Flask routes, validation, API-key gate\nWorkspace bearer-token RBAC"),
        (3.4, "Application services", "TriageOrchestrator facade\nScreening, longitudinal and counsellor services"),
        (1.9, "Domain and inference", "Text, audio and vision analyzers\nCrisisGuard, fusion, cited RAG"),
        (0.4, "Persistence and artifacts", "SQLite stores, local uploads\nModelPaths and local model/corpus files"),
    ]
    for y, title, body in layers:
        node(ax, 1.0, y, 10.0, 1.1, title, body, color=TEAL if y in (3.4, 1.9) else BLUE)
    for y in (6.4, 4.9, 3.4, 1.9):
        arrow(ax, (6.0, y), (6.0, y - 0.38))
    ax.text(
        6,
        0.05,
        "Analysis results are descriptive behavioral indicators for counsellor triage; not diagnoses.",
        ha="center",
        fontsize=9,
        color=NAVY,
    )
    save(fig, "architecture_layered.png")


def component_diagram():
    fig, ax = setup((14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.set_title("MindCare software components and dependencies", color=NAVY, fontsize=15, weight="bold")
    node(ax, 0.3, 5.8, 2.2, 1.0, "React portal", "Student and counsellor UI", BLUE, 9)
    node(ax, 3.1, 5.8, 2.3, 1.0, "Express API", "Auth, workspace, proxy", BLUE, 9)
    node(ax, 6.0, 5.8, 2.2, 1.0, "Flask API", "HTTP, RBAC gates, response", BLUE, 9)
    node(ax, 9.0, 5.8, 2.4, 1.0, "TriageOrchestrator", "Application facade", GOLD, 9)
    arrow(ax, (2.5, 6.3), (3.1, 6.3), "API")
    arrow(ax, (5.4, 6.3), (6.0, 6.3), "proxy")
    arrow(ax, (8.2, 6.3), (9.0, 6.3), "delegate")
    node(ax, 0.4, 3.4, 2.3, 1.05, "Text / audio / vision", "Modality analyzers", TEAL, 8)
    node(ax, 3.1, 3.4, 2.3, 1.05, "CrisisGuard", "English / Urdu / Roman Urdu", TEAL, 8)
    node(ax, 5.8, 3.4, 2.3, 1.05, "MultimodalFusionEngine", "Reliability-aware signals", TEAL, 7.4)
    node(ax, 8.5, 3.4, 2.3, 1.05, "ClinicalRAGRetriever", "Cited local passages", TEAL, 8)
    for x in (1.55, 4.25, 6.95, 9.65):
        arrow(ax, (10.0, 5.78), (x, 4.48), rad=0.0)
    node(ax, 0.7, 0.9, 2.4, 1.05, "ModelPaths", "Local model and corpus paths", GREY, 8)
    node(ax, 4.0, 0.9, 2.4, 1.05, "Legacy inference modules", "Existing ONNX / Python pipelines", GREY, 8)
    node(ax, 7.3, 0.9, 2.4, 1.05, "SQLite stores", "Separate consent, portal, frontend DBs", GREY, 8)
    node(ax, 10.6, 0.9, 2.4, 1.05, "RAGEngine / corpus", "Local ranking and source metadata", GREY, 8)
    arrow(ax, (1.55, 3.38), (1.9, 1.98), "resolve")
    arrow(ax, (2.7, 3.65), (4.0, 1.98), "delegate")
    arrow(ax, (9.65, 3.38), (11.8, 1.98), "retrieve")
    ax.plot([5.4, 5.55, 5.55, 7.8], [6.3, 6.3, 2.5, 2.5], color=INK, linewidth=1.1)
    arrow(ax, (7.8, 2.5), (7.8, 1.98), "persist")
    ax.plot([8.2, 8.4, 8.4], [6.3, 6.3, 2.5], color=INK, linewidth=1.1)
    arrow(ax, (8.4, 2.5), (8.9, 1.98), "store")
    ax.text(7.0, 0.25, "All user-facing analysis remains descriptive and non-diagnostic.",
            ha="center", color=NAVY, fontsize=9)
    save(fig, "component_diagram.png")


def class_diagram():
    fig, ax = setup((15, 9))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10)
    ax.set_title("Core backend class relationships", color=NAVY, fontsize=16, weight="bold")
    node(ax, 1.5, 8.2, 5.4, 1.15, "BaseModalityAnalyzer (abstract)",
         "is_ready | validate_input | predict | fallback_result", GREY, 9)
    node(ax, 8.3, 8.2, 4.7, 1.15, "BaseRetriever (abstract)",
         "is_ready | retrieve(query, top_k)", GREY, 9)
    child_x = [0.15, 2.5, 4.85, 7.2, 9.55, 11.9]
    children = [
        ("VisionEmotionAnalyzer", "image / video adapter"),
        ("AudioEmotionAnalyzer", "audio / speech adapter"),
        ("TextSentimentAnalyzer", "text adapter"),
        ("CrisisGuard", "multilingual safety check"),
        ("MultimodalFusionEngine", "reliability-aware fusion"),
        ("ClinicalRAGRetriever", "cited local retrieval"),
    ]
    for x, (title, body) in zip(child_x, children):
        node(ax, x, 5.0, 2.0, 1.1, title, body, TEAL, 7.2)
    for x in child_x[:3]:
        arrow(ax, (x + 1.0, 6.12), (4.2, 8.18), dashed=True, rad=0.0)
    arrow(ax, (12.9, 6.12), (10.65, 8.18), dashed=True)
    node(ax, 3.8, 2.8, 6.5, 1.35, "TriageOrchestrator",
         "Composes analyzers, CrisisGuard, fusion and optional RAG.\nCoordinates analysis while preserving legacy function entrypoints.",
         GOLD, 10)
    for x in child_x:
        arrow(ax, (x + 1.0, 4.98), (6.6, 4.18), rad=0.0)
    node(ax, 0.4, 0.65, 3.0, 1.1, "ModelPaths",
         "Resolves model and corpus artifacts\nvia MINDCARE_MODEL_ROOT", BLUE, 9)
    node(ax, 4.5, 0.65, 3.0, 1.1, "Legacy inference modules",
         "ONNX / Python pipelines retained\nbehind adapter entrypoints", BLUE, 9)
    node(ax, 10.8, 0.65, 3.5, 1.1, "RAGEngine",
         "Ranks local passages and formats citations", BLUE, 9)
    arrow(ax, (1.9, 1.78), (1.15, 5.0), dashed=True, rad=0.08)
    arrow(ax, (12.9, 4.98), (12.55, 1.8), rad=0.0)
    save(fig, "class_diagram.png")


def sequence_diagram(name, title, messages):
    fig, ax = setup((13, 8))
    ax.set_ylim(0, 10)
    ax.set_title(title, color=NAVY, fontsize=15, weight="bold")
    labels = ["Client", "React / Express", "Flask API", "Triage\nOrchestrator", "Domain / store"]
    xs = [0.9, 3.3, 5.7, 8.1, 10.5]
    for x, label in zip(xs, labels):
        node(ax, x - 0.8, 8.9, 1.6, 0.55, label, color=BLUE, fs=7.5)
        ax.plot([x, x], [1.0, 8.9], color="#9AA9B6", linestyle="--", linewidth=0.8)
    y = 8.1
    for a, b, text in messages:
        arrow(ax, (xs[a], y), (xs[b], y), label=text, fs=7)
        y -= 0.72
    ax.text(
        6,
        0.3,
        "Responses preserve API contracts and non-diagnostic framing (is_diagnosis: false).",
        ha="center",
        color=NAVY,
        fontsize=9,
    )
    save(fig, name)


def use_case():
    fig, ax = setup((14, 8))
    ax.set_title("MindCare use-case overview", color=NAVY, fontsize=16, weight="bold")
    ax.add_patch(Rectangle((2.3, 0.55), 8.7, 6.7, fill=False, edgecolor=NAVY, linewidth=1.5))
    ax.text(6.65, 7.0, "MindCare platform", ha="center", color=NAVY, weight="bold")
    actors = [("Student", 1.0, 5.7), ("Counsellor", 1.0, 3.8), ("Admin", 1.0, 1.8)]
    for label, x, y in actors:
        ax.add_patch(Ellipse((x, y + 0.48), 0.35, 0.35, fill=False, edgecolor=INK, lw=1.3))
        ax.plot([x, x], [y + 0.3, y - 0.35], color=INK, lw=1.3)
        ax.plot([x - 0.28, x + 0.28], [y + 0.05, y + 0.05], color=INK, lw=1.3)
        ax.plot([x, x - 0.25], [y - 0.35, y - 0.72], color=INK, lw=1.3)
        ax.plot([x, x + 0.25], [y - 0.35, y - 0.72], color=INK, lw=1.3)
        ax.text(x, y - 0.92, label, ha="center", fontsize=9, weight="bold")
    cases = [
        ("Create account / sign in", 3.3, 6.1),
        ("Submit bilingual check-in", 6.0, 6.1),
        ("Review proxy indicators", 8.7, 6.1),
        ("Read cited guidance", 3.3, 4.55),
        ("Manage appointments", 6.0, 4.55),
        ("Review assigned caseload", 8.7, 4.55),
        ("Manage role assignments", 6.0, 2.9),
        ("View aggregate operations", 8.7, 2.9),
        ("Request follow-up", 3.3, 2.9),
        ("Manage consent and history", 6.0, 1.35),
    ]
    for label, x, y in cases:
        ax.add_patch(Ellipse((x, y), 2.25, 0.78, facecolor=TEAL, edgecolor=NAVY, lw=1.1))
        ax.text(x, y, label, ha="center", va="center", fontsize=7.8, color=INK, wrap=True)
    for y0, targets in [(5.7, [3.3, 6.0, 3.3, 6.0]), (3.8, [8.7, 6.0, 8.7, 6.0]), (1.8, [6.0, 8.7])]:
        actor_y = y0 + 0.05
        target_ys = [6.1, 6.1, 4.55, 1.35] if y0 == 5.7 else ([4.55, 4.55, 2.9, 1.35] if y0 == 3.8 else [2.9, 2.9])
        for tx, ty in zip(targets, target_ys):
            ax.plot([1.3, tx - 1.05], [actor_y, ty], color="#8393A1", lw=0.7)
    save(fig, "use_case.png")


def activity():
    fig, ax = setup((10, 11))
    ax.set_ylim(0, 12)
    ax.set_title("Activity: consented multimodal screening", color=NAVY, fontsize=15, weight="bold")
    node(ax, 4.1, 10.3, 3.8, 0.75, "Start: authenticate and consent", color=BLUE)
    node(ax, 4.1, 8.95, 3.8, 0.75, "Validate text and available media", color=BLUE)
    diamond = Polygon([[6, 8.25], [7, 7.55], [6, 6.85], [5, 7.55]], closed=True,
                      facecolor=GOLD, edgecolor=NAVY, linewidth=1.2)
    ax.add_patch(diamond)
    ax.text(6, 7.55, "Any valid\ninput?", ha="center", va="center", fontsize=8)
    node(ax, 0.4, 6.0, 3.5, 0.8, "Return validation error", color=GREY)
    node(ax, 4.1, 5.2, 3.8, 0.8, "Run available modality analyzers", color=TEAL)
    node(ax, 4.1, 3.85, 3.8, 0.8, "Apply crisis guard and reliability checks", color=TEAL)
    node(ax, 4.1, 2.5, 3.8, 0.8, "Fuse usable signals; preserve uncertainty", color=TEAL)
    node(ax, 4.1, 1.15, 3.8, 0.8, "Format non-diagnostic report and citations", color=BLUE)
    node(ax, 4.1, 0.0, 3.8, 0.65, "Persist only under configured consent", color=GOLD)
    arrow(ax, (6, 10.28), (6, 9.72))
    arrow(ax, (6, 8.93), (6, 8.25))
    arrow(ax, (5, 7.55), (3.9, 6.4), label="No")
    arrow(ax, (6, 6.85), (6, 6.0), label="Yes")
    arrow(ax, (6, 5.18), (6, 4.67))
    arrow(ax, (6, 3.83), (6, 3.32))
    arrow(ax, (6, 2.48), (6, 1.97))
    arrow(ax, (6, 1.13), (6, 0.67))
    save(fig, "activity.png")


def erd():
    fig, ax = setup((16, 11))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 11)
    ax.set_title("Entity relationships across independent SQLite stores", color=NAVY, fontsize=15, weight="bold")
    groups = [
        (0.2, 5.7, 5.0, 4.7, "Consent-aware care repository"),
        (5.5, 5.7, 5.0, 4.7, "Flask portal / workspace"),
        (10.8, 5.7, 5.0, 4.7, "Express frontend"),
    ]
    for x, y, w, h, title in groups:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#74899A", linestyle="--", lw=1.0))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10, weight="bold", color=NAVY)
    # Care repository entities
    node(ax, 0.45, 8.4, 1.7, 1.25, "patients", "patient_id PK\nconsent flags", TEAL, 8)
    node(ax, 2.95, 8.4, 1.9, 1.25, "counselors", "counselor_id PK\nprofile", TEAL, 8)
    node(ax, 0.45, 6.1, 1.9, 1.35, "screening_records", "screening_id PK\npatient_id FK\ninstrument / score", BLUE, 7)
    node(ax, 2.9, 6.1, 1.95, 1.35, "counselor_reviews", "review_id PK\npatient_id FK\ncounselor_id FK", BLUE, 7)
    arrow(ax, (1.3, 8.38), (1.3, 7.48), "1 : many", fs=7)
    arrow(ax, (3.9, 8.38), (3.9, 7.5), "reviews", fs=7)
    arrow(ax, (2.0, 6.8), (2.9, 6.8), "review", fs=7)
    # Portal entities
    node(ax, 5.75, 8.4, 1.8, 1.25, "users", "id PK\nstudent/counsellor/admin", TEAL, 7)
    node(ax, 8.2, 8.4, 2.0, 1.25, "assignments", "student_id FK\ncounsellor_id FK", BLUE, 7)
    node(ax, 5.75, 6.1, 1.8, 1.35, "clinical_reports", "student_id FK\nrisk proxy\nreport JSON", BLUE, 7)
    node(ax, 8.2, 6.1, 2.0, 1.35, "appointments", "student/counsellor FK\nschedule and status", BLUE, 7)
    arrow(ax, (7.55, 8.95), (8.2, 8.95), "scope", fs=7)
    arrow(ax, (6.65, 8.38), (6.65, 7.48), "owns", fs=7)
    arrow(ax, (7.45, 8.55), (8.4, 7.48), "assigned care", fs=7)
    # Frontend entities
    node(ax, 11.05, 8.4, 1.8, 1.25, "users", "id PK\npatient/counsellor", TEAL, 7)
    node(ax, 13.55, 8.4, 1.95, 1.25, "screenings", "id PK\npatient_id FK\nproxy signals", BLUE, 7)
    node(ax, 11.05, 6.1, 1.8, 1.35, "assessments", "patient_id FK\nresponses / score", BLUE, 7)
    node(ax, 13.55, 6.1, 1.95, 1.35, "appointments", "patient/counsellor FK\nslot / status", BLUE, 7)
    arrow(ax, (12.85, 8.95), (13.55, 8.95), "owns", fs=7)
    arrow(ax, (11.95, 8.38), (11.95, 7.48), "submits", fs=7)
    arrow(ax, (12.8, 8.5), (13.7, 7.48), "books", fs=7)
    ax.text(8, 5.48, "Other tables include check-ins, triage queue, mood history, telemetry, chat, alerts, therapy plans, and wellness logs.",
            ha="center", fontsize=8, color=INK)
    ax.text(8, 5.0, "These databases have separate paths and schemas; they are not one shared relational database.",
            ha="center", fontsize=9, color=NAVY, weight="bold")
    save(fig, "erd.png")


def ui_placeholder(name, title, subtitle):
    fig, ax = setup((12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.add_patch(Rectangle((0.3, 0.3), 11.4, 6.4, facecolor="#F7F9FC", edgecolor="#A5B5C2", lw=1.2))
    ax.add_patch(Rectangle((0.3, 5.85), 11.4, 0.85, facecolor=NAVY, edgecolor=NAVY))
    ax.text(0.7, 6.25, "MindCare", color="white", fontsize=15, weight="bold", va="center")
    ax.text(11.25, 6.25, "UI SCREENSHOT PLACEHOLDER", color="white", fontsize=8, ha="right", va="center")
    ax.text(6, 5.25, title, color=NAVY, fontsize=16, weight="bold", ha="center")
    ax.text(6, 4.8, subtitle, color=INK, fontsize=10, ha="center")
    for x, label in [(1.0, "Navigation"), (4.0, "Primary workspace"), (8.2, "Support panel")]:
        node(ax, x, 1.1, 2.8, 3.0, label, "Labeled placeholder only.\nReplace with an approved\napplication screenshot.", GREY, 9)
    ax.text(6, 0.55, "Illustrative layout; not a captured production screen.", ha="center", color="#647789", fontsize=8)
    save(fig, name)


def logo_placeholder():
    fig, ax = setup((4, 2))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    ax.add_patch(Rectangle((0.1, 0.1), 3.8, 1.8, fill=False, edgecolor=NAVY, linewidth=1.5))
    ax.text(2, 1.12, "FAST-NUCES", ha="center", va="center", fontsize=14, weight="bold", color=NAVY)
    ax.text(2, 0.65, "LOGO PLACEHOLDER", ha="center", va="center", fontsize=9, color=INK)
    save(fig, "fast_logo_placeholder.png")


if __name__ == "__main__":
    architecture()
    component_diagram()
    class_diagram()
    sequence_diagram(
        "sequence_screening.png",
        "Sequence: authenticated multimodal screening",
        [
            (0, 1, "Submit check-in and consent"),
            (1, 2, "Validate request and media"),
            (2, 3, "Coordinate selected modalities"),
            (3, 4, "Analyze; guard; fuse"),
            (4, 3, "Indicators and evidence"),
            (3, 2, "Structured result"),
            (2, 1, "Persist in scoped store"),
            (1, 0, "Report and citations"),
        ],
    )
    sequence_diagram(
        "sequence_counsellor_review.png",
        "Sequence: counsellor review and follow-up",
        [
            (0, 1, "Open assigned caseload"),
            (1, 2, "Request scoped workspace"),
            (2, 3, "Authorize role and assignment"),
            (3, 4, "Load report and history"),
            (4, 3, "Return scoped records"),
            (3, 2, "Workspace response"),
            (2, 1, "Display proxy indicators"),
            (1, 2, "Submit review / follow-up"),
            (2, 3, "Validate and persist review"),
            (3, 4, "Record review and queue state"),
        ],
    )
    use_case()
    activity()
    erd()
    ui_placeholder("ui_student_checkin.png", "Student check-in view", "Consent, narrative, voice, vision and self-report entry points")
    ui_placeholder("ui_counsellor_portal.png", "Counsellor portal view", "Assigned caseload, review notes and follow-up planning")
    ui_placeholder("ui_admin_portal.png", "Administrative portal view", "Role and service overview; not an individual diagnosis view")
    logo_placeholder()
