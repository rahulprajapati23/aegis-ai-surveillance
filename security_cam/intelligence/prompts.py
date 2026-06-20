from typing import Any

def build_scene_prompt(
    track_id: str,
    identity: str,
    threat_level: str,
    objects: list[str],
    zone_duration: float,
    zone_visits: int,
    behavior_flags: list[str],
    vehicle_plate: str | None = None
) -> str:
    """Builds the prompt injected with memory and state context."""
    
    prompt = f"""
You are the Security Supervisor AI. Analyze the provided frame and the security context data.

=== SECURITY CONTEXT DATA ===
Track ID: {track_id}
Identity: {identity}
Threat Level Assigned by Local System: {threat_level}
Carried Objects Detected: {', '.join(objects) if objects else 'None'}
Time Spent in Restricted Zone: {zone_duration:.1f} Seconds
Total Zone Visits: {zone_visits}
Behavior History: {', '.join(behavior_flags) if behavior_flags else 'Normal'}
"""
    if vehicle_plate:
        prompt += f"Vehicle License Plate: {vehicle_plate}\n"

    prompt += """
=== INSTRUCTIONS ===
1. Describe what you see happening in the scene.
2. Identify any suspicious elements or behaviors, keeping the context data in mind.
3. Provide a threat analysis explaining why this might be a security concern.
4. Give a concrete recommendation for security personnel.
5. Create a short, concise voice announcement that the AI guard should speak aloud (e.g., "Warning, unknown person loitering in restricted area for 5 minutes").

Keep your analysis strictly factual based on the image and data.
"""
    return prompt
