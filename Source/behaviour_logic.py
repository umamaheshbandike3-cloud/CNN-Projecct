import json
import os
import shutil


def load_json(path):
    """Safely load JSON file"""
    if not os.path.exists(path):
        print(f'Missing file :{path}')
        return []
    with open(path, "r") as f:
        return json.load(f)


def analyze_behavior(annotations_dir,frames_folder=None, flagged_folder=None):
    """
    Final behavior analysis wrapper for FastAPI
    """
    face_events = load_json(os.path.join(annotations_dir, "face_suspicious_events.json"))
    person_events = load_json(os.path.join(annotations_dir, "person_violations.json"))
    forbidden_events = load_json(os.path.join(annotations_dir, "forbidden_objects.json"))

    total_score = (
        2 * len(face_events) +
        5 * len(person_events) +
        3 * len(forbidden_events)
    )

    if total_score <= 5:
        risk = "LOW"
    elif total_score <= 10:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    result = {
        "total_score": total_score,
        "risk_level": risk,
        "event_breakdown": {
            "face_missing_events": len(face_events),
            "multiple_persons_events": len(person_events),
            "forbidden_frames": len(forbidden_events)
        }
    }

    # Save summary if path given
    summary_path = os.path.join(annotations_dir, "behavior_summary.json")
    with open(summary_path, "w") as f:
        json.dump(result, f, indent=4)

    print("Behaviour summary saved:", summary_path)

    # Copy evidence frames if folders provided
    if frames_folder and flagged_folder:
        save_flagged_frames(
            face_events,
            person_events,
            forbidden_events,
            frames_folder,
            flagged_folder
        )

    return result


def save_flagged_frames(face_events, 
                        person_events, 
                        forbidden_events,
                        frames_folder, 
                        flagged_folder
):

    os.makedirs(flagged_folder, exist_ok=True)

    flagged_set = set()

    for ev in face_events + person_events + forbidden_events:
        if "frame" in ev:
            flagged_set.add(ev["frame"])

    for frame in flagged_set:
        src = os.path.join(frames_folder, frame)
        dst = os.path.join(flagged_folder, frame)
        if os.path.exists(src):
            shutil.copy(src, dst)

if __name__ == "__main__":

    annotations_dir = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Annotations"
    frames_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Data_Set\Extracted_frames"
    flagged_folder = r"C:\Users\ASUS\OneDrive\Desktop\Smart exam Proctoring\Outputs\flagged_frames"

    analyze_behavior(
        annotations_dir=annotations_dir,
        frames_folder=frames_folder,
        flagged_folder=flagged_folder
    )

# in behaviour_logic logs there was face_missing  = 0 but in face Detection we had seen Face missing frames Are 3 to 8 then why in behaviour log face missing  = 0 means.
# in our code we strightlly mention absence_threshold = 5 it means if face missing is more then 5 then it is considired as face missing 
# Actully We have taken in FPS = 0.5  so frame_dration = 1/ 0.5 so final duraton is 3 seconds per frame .