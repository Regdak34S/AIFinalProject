"""
Prompt-to-Video Prototype
A small, Colab-friendly prototype for turning a written idea into a short
storyboard-style MP4. It can optionally use the OpenAI API to create scenes.
Without an API key, it uses a simple local fallback so the project still runs.
"""

import os
import re
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio


def local_scene_plan(prompt, max_scenes=4):
    """Create a simple scene plan locally when no AI API key is provided."""
    cleaned = re.sub(r"\s+", " ", prompt).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    parts = [p for p in parts if p]
    if len(parts) < 2:
        words = cleaned.split()
        midpoint = max(1, len(words) // 2)
        parts = [" ".join(words[:midpoint]), " ".join(words[midpoint:])]
    parts = [p for p in parts if p]
    if not parts:
        parts = ["A new idea begins."]
    labels = ["Opening", "Main idea", "A closer look", "Conclusion"]
    scenes = []
    for i, part in enumerate(parts[:max_scenes]):
        scenes.append({
            "title": labels[min(i, len(labels)-1)],
            "visual": part,
            "caption": part[:150]
        })
    return scenes


def ai_scene_plan(prompt, api_key, max_scenes=4):
    """Use OpenAI to expand a prompt into a structured scene plan."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Create a concise storyboard for a short educational or "
                    "creative video. Return ONLY valid JSON with a 'scenes' "
                    "array. Each scene must have 'title', 'visual', and "
                    "'caption' string fields. Use 2 to 4 scenes."
                )
            },
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},
        temperature=0.7
    )
    data = json.loads(response.choices[0].message.content)
    scenes = data.get("scenes", [])
    if not scenes:
        raise ValueError("The AI response did not contain a scenes list.")
    return scenes[:max_scenes]


def load_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        test = (current + " " + word).strip()
        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def render_scene(scene, scene_index, total_scenes, width=960, height=540):
    """Render one attractive title-card scene as an RGB image."""
    y = np.linspace(0, 1, height)[:, None, None]
    x = np.linspace(0, 1, width)[None, :, None]
    start = np.array([18, 34, 64], dtype=float)
    end = np.array([48, 92, 130], dtype=float)
    gradient = start * (1-y) + end * y
    gradient = np.repeat(gradient, width, axis=1)
    glow = (np.sin((x * 2.4 + y * 1.2) * np.pi) + 1) / 2
    gradient[:, :, 1] += glow[:, :, 0] * 12
    arr = np.clip(gradient, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(image, "RGBA")

    # Decorative shapes are visual placeholders, not generated footage.
    draw.ellipse((width-250, -100, width+80, 230), fill=(110, 190, 220, 45))
    draw.ellipse((-130, height-170, 180, height+140), fill=(110, 190, 220, 35))
    draw.rounded_rectangle((55, 55, width-55, height-55), radius=24,
                           outline=(255, 255, 255, 55), width=2)

    title_font = load_font(28)
    body_font = load_font(34)
    small_font = load_font(18)

    draw.text((90, 85), f"SCENE {scene_index+1}  /  {total_scenes}",
              font=small_font, fill=(180, 220, 240, 255))
    title = str(scene.get("title", f"Scene {scene_index+1}"))
    draw.text((90, 135), title[:55], font=title_font, fill=(255, 255, 255, 255))

    caption = str(scene.get("caption", scene.get("visual", "")))
    lines = wrap_text(draw, caption, body_font, width-190)
    y_pos = 220
    for line in lines[:4]:
        draw.text((90, y_pos), line, font=body_font, fill=(245, 248, 252, 255))
        y_pos += 48

    visual = str(scene.get("visual", ""))
    visual_lines = wrap_text(draw, "Visual direction: " + visual, small_font, width-190)
    y_pos = height - 145
    for line in visual_lines[:2]:
        draw.text((90, y_pos), line, font=small_font, fill=(190, 215, 230, 255))
        y_pos += 26

    return np.asarray(image)


def create_video(prompt, output_path="ai_video_output.mp4",
                 api_key=None, seconds_per_scene=2, fps=12):
    """Create an MP4 from a prompt and return the scene plan."""
    if api_key:
        try:
            scenes = ai_scene_plan(prompt, api_key)
            plan_source = "OpenAI API"
        except Exception as exc:
            print(f"AI scene planning was unavailable ({exc}). Using local fallback.")
            scenes = local_scene_plan(prompt)
            plan_source = "local fallback"
    else:
        scenes = local_scene_plan(prompt)
        plan_source = "local fallback (no API key supplied)"

    frames = []
    for index, scene in enumerate(scenes):
        frame = render_scene(scene, index, len(scenes))
        frames.extend([frame] * max(1, int(seconds_per_scene * fps)))

    imageio.mimsave(output_path, frames, fps=fps, codec="libx264")
    print("Project completed successfully.")
    print(f"Scene planner: {plan_source}")
    print(f"Scenes created: {len(scenes)}")
    print(f"Video saved to: {output_path}")
    print("Storyboard:")
    for number, scene in enumerate(scenes, start=1):
        print(f"  {number}. {scene.get('title', 'Scene')}: {scene.get('caption', '')}")
    return scenes


if __name__ == "__main__":
    example_prompt = (
        "A student has an idea for a creative video. First, the idea is "
        "organized into a simple plan. Next, visual scenes explain the main "
        "message. Finally, the scenes are combined into a short video."
    )
    key = os.getenv("OPENAI_API_KEY")
    create_video(example_prompt, output_path="ai_video_output.mp4", api_key=key)
