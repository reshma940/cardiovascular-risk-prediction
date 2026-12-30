from pathlib import Path


ANATOMY_IMAGE_DIR = (
    Path(__file__).resolve().parents[1] / "assets" / "anatomy_gallery"
)

ANATOMY_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
CORONARY_NARROWING_IMAGE = ANATOMY_IMAGE_DIR / "coronary_narrowing.jpg"

ANATOMY_SOURCE_SECTIONS = (
    (
        "§1.2 Structural Organization",
        "https://openstax.org/books/anatomy-and-physiology-2e/"
        "pages/1-2-structural-organization-of-the-human-body",
    ),
    (
        "§19.1 Heart Anatomy",
        "https://openstax.org/books/anatomy-and-physiology-2e/"
        "pages/19-1-heart-anatomy",
    ),
    (
        "§19.2 Cardiac Muscle and Electrical Activity",
        "https://openstax.org/books/anatomy-and-physiology-2e/"
        "pages/19-2-cardiac-muscle-and-electrical-activity",
    ),
    (
        "§19.3 Cardiac Cycle",
        "https://openstax.org/books/anatomy-and-physiology-2e/"
        "pages/19-3-cardiac-cycle",
    ),
    (
        "§20.1 Blood Vessels",
        "https://openstax.org/books/anatomy-and-physiology-2e/"
        "pages/20-1-structure-and-function-of-blood-vessels",
    ),
    (
        "§20.2 Blood Flow, Blood Pressure, and Resistance",
        "https://openstax.org/books/anatomy-and-physiology-2e/"
        "pages/20-2-blood-flow-blood-pressure-and-resistance",
    ),
)

ANATOMY_GALLERY_ITEMS = (
    (
        "Cardiovascular System Overview",
        "cardiovascular.jpg",
        "A labeled view of the heart and blood vessels throughout the body.",
        "§1.2 Structural Organization",
    ),
    (
        "External Heart Anatomy",
        "external_heart.jpg",
        "Anterior and posterior views of the heart's surface anatomy and major vessels.",
        "§19.1 Heart Anatomy",
    ),
    (
        "Internal Heart Anatomy",
        "internal_heart.jpg",
        "A frontal section showing the heart chambers and internal structures.",
        "§19.2 Cardiac Muscle and Electrical Activity",
    ),
    (
        "Heart Valves",
        "heart_valves.jpg",
        "A labeled view of the valves that direct blood through the heart.",
        "§19.1 Heart Anatomy",
    ),
    (
        "Coronary and Major Heart Vessels",
        "coronary_circulation.jpg",
        "Labeled anterior and posterior views of vessels on the heart.",
        "§19.1 Heart Anatomy",
    ),
    (
        "Cardiac Conduction System",
        "conduction_system.jpg",
        "A diagram of the electrical activation sequence through the heart.",
        "§19.2 Cardiac Muscle and Electrical Activity",
    ),
    (
        "ECG Lead Placement",
        "ecg_lead_placement.jpg",
        "An educational diagram showing common ECG electrode locations.",
        "§19.2 Cardiac Muscle and Electrical Activity",
    ),
    (
        "ECG Waveform",
        "ecg_waveform.jpg",
        "A labeled waveform showing common ECG components and intervals.",
        "§19.2 Cardiac Muscle and Electrical Activity",
    ),
    (
        "Cardiac Cycle",
        "cardiac_cycle.jpg",
        "A diagram of atrial and ventricular contraction and relaxation phases.",
        "§19.3 Cardiac Cycle",
    ),
    (
        "ECG and Cardiac Cycle",
        "ecg_cardiac_cycle.jpg",
        "A visual comparison of ECG activity and phases of one cardiac cycle.",
        "§19.3 Cardiac Cycle",
    ),
    (
        "Artery and Vein Structure",
        "artery_vein_structure.jpg",
        "A comparison of artery and vein wall layers and cross-sections.",
        "§20.1 Blood Vessels",
    ),
    (
        "Capillary Bed",
        "capillary_bed.jpg",
        "A labeled view of blood flow through an arteriole, capillaries, and a venule.",
        "§20.1 Blood Vessels",
    ),
)
