#Cric-analytics\Backend\_incoming\analysis_engine.py

"""Rule-based cricket analysis of a single photo.

The thresholds are coaching heuristics chosen for this project, not validated
biomechanical standards. The selected player type is never changed here.
"""

DISCLAIMER = ("Based on one still photo, so treat these as prompts to check, "
              "not as a technical verdict.")
_ELBOW_EXTENDED = 150   # arm close to straight
_HANDS_TOGETHER = 0.45  # wrist gap as a fraction of torso length


def detect_posture(features: dict) -> str:
    """'batting_like', 'bowling_like' or 'unclear'. Shoulder/hip angles are not used."""
    pts, ang = features["keypoints_px"], features["joint_angles_deg"]
    gap = features.get("wrist_separation_torso")
    if gap is None:
        return "unclear"

    # Bowling: hands apart, one nearly straight arm raised above the head.
    if "nose" in pts and gap > _HANDS_TOGETHER:
        for s in ("left", "right"):
            elbow = ang.get(f"{s}_elbow")
            if (elbow is not None and elbow >= _ELBOW_EXTENDED
                    and pts[f"{s}_wrist"][1] < pts["nose"][1]):
                return "bowling_like"

    # Batting: hands together (on a handle) and below both shoulders.
    shoulders_y = max(pts["left_shoulder"][1], pts["right_shoulder"][1])
    if (gap <= _HANDS_TOGETHER
            and all(pts[f"{s}_wrist"][1] > shoulders_y for s in ("left", "right"))):
        return "batting_like"
    return "unclear"


def mismatch_warning(selected: str, posture: str):
    opposite = {"batsman": ("bowling_like", "bowling"), "bowler": ("batting_like", "batting")}
    bad, word = opposite[selected]
    if posture != bad:
        return None
    return (f"The detected posture appears more consistent with {word}. "
            "Please verify your selected player type.")


class _Report:
    def __init__(self):
        self.observations, self.strengths = [], []
        self.weaknesses, self.recommendations = [], []

    def check(self, observation, good, praise, concern, advice):
        self.observations.append(observation)
        if good:
            self.strengths.append(praise)
        else:
            self.weaknesses.append(concern)
            self.recommendations.append(advice)


def observe(features: dict) -> list:
    """Neutral measurements, shared by both player types."""
    m = features["body_metrics"]
    labels = [("shoulder_alignment_angle_deg", "Shoulder line tilt"),
              ("hip_alignment_angle_deg", "Hip line tilt"),
              ("torso_lean_deg", "Torso lean from vertical"),
              ("torso_rotation_estimate_deg", "Estimated shoulder-hip rotation")]
    return [f"{label}: {m[key]} degrees." for key, label in labels if m.get(key) is not None]


def analyze_batting(features: dict) -> _Report:
    r, ang, m = _Report(), features["joint_angles_deg"], features["body_metrics"]
    ratio = m.get("stance_to_shoulder_ratio")
    if ratio is not None:
        r.check(f"Stance is {ratio:.2f} times shoulder width.", 0.9 <= ratio <= 1.8,
                "Stance width looks like a stable base.",
                "Stance looks narrow." if ratio < 0.9 else "Stance looks wide.",
                "Try feet about shoulder width or a little wider and compare your balance.")
    head = m.get("head_offset_torso_ratio")
    if head is not None:
        r.check(f"Head is {abs(head):.2f} torso lengths sideways from the hip centre.",
                abs(head) <= 0.35, "Head is fairly well balanced over the hips.",
                "Head may be falling away from your base.",
                "Practise keeping your head still and level as the ball arrives.")
    knees = [v for k, v in ang.items() if k.endswith("knee") and v is not None]
    if knees:
        low = min(knees)
        r.check(f"Most bent visible knee: {low} degrees.", low <= 170,
                "Knees are flexed and ready to move.", "Legs look almost straight.",
                "In your set-up, soften the knees slightly so you can move either way.")
    return r


def analyze_bowling(features: dict) -> _Report:
    r, ang, pts = _Report(), features["joint_angles_deg"], features["keypoints_px"]
    raised = [s for s in ("left", "right") if f"{s}_wrist" in pts]
    if raised:
        side = min(raised, key=lambda s: pts[f"{s}_wrist"][1])
        elbow = ang.get(f"{side}_elbow")
        if elbow is not None and pts[f"{side}_wrist"][1] < pts[f"{side}_shoulder"][1]:
            r.check(f"Raised ({side}) arm elbow: {elbow} degrees.", elbow >= _ELBOW_EXTENDED,
                    "Raised arm is close to straight in this frame.",
                    "Raised arm is noticeably bent in this frame.",
                    "Review slow-motion video with a coach. A photo cannot judge a legal action.")
    lean = features["body_metrics"].get("torso_lean_deg")
    if lean is not None:
        r.check(f"Torso leans {abs(lean)} degrees from vertical.", abs(lean) <= 45,
                "Torso position looks controlled.", "Torso is leaning heavily.",
                "Check on video that side bend is not costing balance or straining your back.")
    return r


def analyze(features: dict, player_type: str) -> dict:
    report = {"batsman": analyze_batting, "bowler": analyze_bowling}[player_type](features)
    word = "batting" if player_type == "batsman" else "bowling"
    return {
        "player_type": player_type,
        "summary": (f"{word.capitalize()} review: {len(report.strengths)} strength(s) and "
                    f"{len(report.weaknesses)} point(s) to check."),
        "observations": observe(features) + report.observations,
        "strengths": report.strengths,
        "weaknesses": report.weaknesses,
        "recommendations": report.recommendations,
        "disclaimer": DISCLAIMER,
    }
