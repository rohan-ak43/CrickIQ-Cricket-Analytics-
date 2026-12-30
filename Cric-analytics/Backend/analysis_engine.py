#Cric-analytics/Backend/analysis_engine.py

"""Rule-based cricket analysis of a single photo.

The thresholds are coaching heuristics chosen for this project, not validated
biomechanical standards. The selected player type is never changed here.
"""
from typing import Optional

DISCLAIMER = (
    "Based on one still photo, so treat these as prompts to check, "
    "not as a technical verdict."
)
MODEL_NAME = "rule-based-v1"
PRO_COMPARISON_UNAVAILABLE = "Not available yet"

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
            if (
                elbow is not None
                and elbow >= _ELBOW_EXTENDED
                and pts[f"{s}_wrist"][1] < pts["nose"][1]
            ):
                return "bowling_like"

    # Batting: hands together (on a handle) and below both shoulders.
    shoulders_y = max(pts["left_shoulder"][1], pts["right_shoulder"][1])
    if gap <= _HANDS_TOGETHER and all(
        pts[f"{s}_wrist"][1] > shoulders_y for s in ("left", "right")
    ):
        return "batting_like"
    return "unclear"

def has_bowling_arm(features: dict) -> bool:
    """True if a wrist is above its shoulder and the hands aren't together."""
    pts = features["keypoints_px"]
    gap = features.get("wrist_separation_torso")
    if gap is not None and gap <= _HANDS_TOGETHER:
        return False
    return any(
        f"{s}_wrist" in pts and pts[f"{s}_wrist"][1] < pts[f"{s}_shoulder"][1]
        for s in ("left", "right")
    )


def mismatch_warning(selected: str, posture: str) -> Optional[str]:
    opposite = {
        "batsman": ("bowling_like", "bowling"),
        "bowler": ("batting_like", "batting"),
    }
    bad, word = opposite[selected]
    if posture != bad:
        return None
    return (
        f"The detected posture appears more consistent with {word}. "
        "Please verify your selected player type."
    )


class _Report:
    def __init__(self):
        self.observations: list[str] = []
        self.strengths: list[str] = []
        self.weaknesses: list[dict] = []
        self.vulnerable_zones: list[dict] = []
        self.drills: list[dict] = []
        self.recommendations: list[str] = []
        self.scores: dict[str, int] = {}
        self.passed = 0
        self.total = 0

    def check(
        self,
        *,
        category: str,
        observation: str,
        good: bool,
        praise: str,
        title: str,
        detail: str,
        severity: str,
        joint: str,
        drill: dict,
        zone: Optional[dict] = None,
    ) -> None:
        self.observations.append(observation)
        self.total += 1
        if good:
            self.passed += 1
            self.scores[category] = 100
            self.strengths.append(praise)
        else:
            self.scores[category] = 0
            self.weaknesses.append({
                "title": title,
                "detail": detail,
                "severity": severity,
                "joint": joint,
            })
            self.drills.append(drill)
            self.recommendations.append(drill["description"])
            if zone is not None:
                self.vulnerable_zones.append(zone)

    @property
    def overall_score(self) -> Optional[int]:
        if self.total < 2:
            return None
        return round(100 * self.passed / self.total)


def observe(features: dict) -> list[str]:
    """Neutral measurements, shared by both player types."""
    m = features["body_metrics"]
    labels = [
        ("shoulder_alignment_angle_deg", "Shoulder line tilt"),
        ("hip_alignment_angle_deg", "Hip line tilt"),
        ("torso_lean_deg", "Torso lean from vertical"),
        ("torso_rotation_estimate_deg", "Estimated shoulder-hip rotation"),
    ]
    return [f"{label}: {m[key]} degrees." for key, label in labels if m.get(key) is not None]


def analyze_batting(features: dict) -> _Report:
    r, ang, m = _Report(), features["joint_angles_deg"], features["body_metrics"]

    ratio = m.get("stance_to_shoulder_ratio")
    if ratio is not None:
        narrow = ratio < 0.9
        r.check(
            category="stance",
            observation=f"Stance is {ratio:.2f} times shoulder width.",
            good=0.9 <= ratio <= 1.8,
            praise=f"Stance width ratio ({ratio:.2f}) looks like a stable base.",
            title="Stance looks narrow" if narrow else "Stance looks wide",
            detail=(
                f"Stance is {ratio:.2f}x shoulder width (heuristic range 0.90-1.80). "
                + (
                    "A narrow base may limit balance and weight transfer."
                    if narrow
                    else "A very wide base may restrict front- or back-foot movement."
                )
            ),
            severity="Med",
            joint="feet/ankles",
            drill={
                "name": "Footwork ladder drill" if not narrow else "Athletic stance drill",
                "description": (
                    "Try feet about shoulder width or a little wider and compare your balance."
                ),
                "duration": "10 min x 3 sessions/week",
                "targets": "footwork, stance_width",
            },
            zone={
                "delivery": "Yorker on middle stump" if narrow else "Good length on off stump",
                "reason": (
                    "A narrow base can make it harder to get low quickly."
                    if narrow
                    else "A wide base can limit stride adjustment to pitch of the ball."
                ),
                "risk": "Med",
            },
        )

    head = m.get("head_offset_torso_ratio")
    if head is not None:
        direction = "right" if head > 0 else "left"
        r.check(
            category="balance",
            observation=f"Head is {abs(head):.2f} torso lengths sideways from the hip centre.",
            good=abs(head) <= 0.35,
            praise="Head is fairly well balanced over the hips.",
            title=f"Head offset to the {direction}",
            detail=(
                f"Head is {abs(head):.2f} torso lengths sideways from the hip centre "
                "(heuristic limit 0.35). Note: side-on stances naturally show a larger offset."
            ),
            severity="Med",
            joint="head/neck",
            drill={
                "name": "Head position mirror drill",
                "description": "Practise keeping your head still and level as the ball arrives.",
                "duration": "10-15 min",
                "targets": "head_stability, balance",
            },
            zone={
                "delivery": "Moving ball outside off stump",
                "reason": "Lateral head offset may pull the eye line off the ball path.",
                "risk": "Med",
            },
        )

    knees = [(k, v) for k, v in ang.items() if k.endswith("knee") and v is not None]
    if knees:
        knee_name, low = min(knees, key=lambda kv: kv[1])
        crouched = low < 118
        upright = low > 170
        r.check(
            category="knee_flex",
            observation=f"Most bent visible knee ({knee_name.replace('_', ' ')}): {low} degrees.",
            good=not crouched and not upright,
            praise=f"Visible knee flexion ({low}°) suggests a ready stance.",
            title=(
                "Knee bend looks deep" if crouched else "Legs look almost straight"
            ),
            detail=(
                f"Most bent visible knee ({knee_name.replace('_', ' ')}) is {low}° "
                "(heuristic range 118°-170°)."
            ),
            severity="Med",
            joint=knee_name,
            drill={
                "name": "Stance height correction drill" if crouched else "Athletic stance drill",
                "description": (
                    "In your set-up, adjust knee bend slightly and check balance from side-on video."
                ),
                "duration": "10 min x 3 sessions/week",
                "targets": "knee_bend, balance",
            },
            zone={
                "delivery": (
                    "Full delivery on off stump" if crouched else "Short pitched delivery into the body"
                ),
                "reason": (
                    "A very low crouch can slow front-foot weight transfer."
                    if crouched
                    else "Straighter legs can reduce mobility and quick sway adjustments."
                ),
                "risk": "Med",
            },
        )

    return r


def analyze_bowling(features: dict, handedness: str = "right") -> _Report:
    r, ang, pts = _Report(), features["joint_angles_deg"], features["keypoints_px"]

    front = "left" if handedness == "right" else "right"
    knee = ang.get(f"{front}_knee")
    if knee is not None:
        r.check(
            category="front_knee",
            observation=f"Front ({front}) knee: {knee} degrees.",
            good=knee >= 150,
            praise=f"Front knee looks fairly braced ({knee}°) in this frame.",
            title="Front knee appears bent",
            detail=f"Front ({front}) knee is {knee}° (heuristic 150°). Only meaningful around release.",
            severity="Med",
            joint=f"{front}_knee",
            drill={"name": "Front leg video check",
                   "description": "Review the front leg at release on video with a coach.",
                   "duration": "Coach review session", "targets": "front_leg"},
        )

    side = handedness
    elbow = ang.get(f"{side}_elbow")
    if elbow is not None and f"{side}_wrist" in pts and pts[f"{side}_wrist"][1] < pts[f"{side}_shoulder"][1]:
        r.check(
            category="arm_extension",
            observation=f"Raised ({side}) arm elbow: {elbow} degrees.",
            good=elbow >= _ELBOW_EXTENDED,
            praise=f"Raised ({side}) arm is close to straight ({elbow}°) in this frame.",
            title=f"Raised ({side}) arm appears bent",
            detail=(f"Raised ({side}) elbow measured {elbow}° (heuristic threshold {_ELBOW_EXTENDED}°). "
                    "A single photo cannot judge ICC elbow-extension legality."),
            severity="Med",
            joint=f"{side}_elbow",
            drill={"name": "High arm video check",
                   "description": "Review slow-motion video with a coach. A photo cannot judge a legal action.",
                   "duration": "Coach review session", "targets": "arm_height, release_point"},
        )

    lean = features["body_metrics"].get("torso_lean_deg")
    if lean is not None:
        r.check(
            category="torso_lean",
            observation=f"Torso leans {abs(lean)} degrees from vertical.",
            good=abs(lean) <= 45,
            praise=f"Torso lean ({abs(lean)}°) looks controlled in this frame.",
            title="Heavy torso lean observed",
            detail=(f"Torso leans {abs(lean)}° from vertical (heuristic threshold 45°). "
                    "This is a posture observation, not a medical assessment."),
            severity="Med",
            joint="torso",
            drill={"name": "Alignment video review",
                   "description": "Check on video with a coach whether side bend is affecting balance or control.",
                   "duration": "15 min review", "targets": "alignment, balance"},
        )
    return r


def analyze(features: dict, player_type: str, handedness: str = "right") -> dict:
    posture = detect_posture(features)
    warning = mismatch_warning(player_type, posture)
    report = (analyze_batting(features) if player_type == "batsman"
              else analyze_bowling(features, handedness))
    word = "batting" if player_type == "batsman" else "bowling"
    return {
        "player_type": player_type,
        "handedness": handedness,
        "summary": (f"{word.capitalize()} review: {len(report.strengths)} strength(s) and "
                    f"{len(report.weaknesses)} point(s) to check."),
        "overall_score": report.overall_score,
        "scores": report.scores,
        "observations": observe(features) + report.observations,
        "strengths": report.strengths,
        "weaknesses": report.weaknesses,
        "vulnerable_zones": report.vulnerable_zones,
        "drills": report.drills,
        "recommendations": report.recommendations,
        "pro_comparison": PRO_COMPARISON_UNAVAILABLE,
        "model": MODEL_NAME,
        "disclaimer": DISCLAIMER,
        "player_mismatch": warning is not None,
        "detected_as": posture,
        "mismatch_confidence": None,
        "mismatch_warning": warning,
    }
