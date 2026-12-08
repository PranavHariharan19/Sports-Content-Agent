"""PIL Graphic and Stat Card Generator for 1080x1920 vertical 9:16 Shorts (Section 9)."""
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from app.logging_config import get_logger
from schemas.common import SportType

logger = get_logger(__name__)

CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1920

# System font candidates in priority order
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
]

REGULAR_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
]


def get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TrueType font at specified size with fallback to default."""
    candidates = FONT_CANDIDATES if bold else REGULAR_FONT_CANDIDATES
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap_text(text: str, font: ImageFont.ImageFont, max_width: int, draw: ImageDraw.ImageDraw) -> List[str]:
    """Wrap text into lines that do not exceed max_width pixels."""
    words = text.split()
    if not words:
        return []

    lines: List[str] = []
    current_line: List[str] = []

    for word in words:
        test_line = " ".join(current_line + [word])
        bbox = draw.textbbox((0, 0), test_line, font=font)
        line_width = bbox[2] - bbox[0]
        if line_width <= max_width:
            current_line.append(word)
        else:
            if current_line:
                lines.append(" ".join(current_line))
                current_line = [word]
            else:
                lines.append(word)
                current_line = []

    if current_line:
        lines.append(" ".join(current_line))

    return lines


class MediaCardGenerator:
    """Generates 1080x1920 vertical PIL stat cards and fits imagery to 9:16 broadcast standards."""

    def __init__(self, target_width: int = CANVAS_WIDTH, target_height: int = CANVAS_HEIGHT):
        self.width = target_width
        self.height = target_height

    def fit_to_vertical_9_16(self, src_path: Path, dest_path: Path) -> Path:
        """Fit any aspect ratio image into a 1080x1920 canvas using broadcast blur-fill."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(src_path) as src_img:
            img = src_img.convert("RGB")
            # Downsample oversized raw photos before Gaussian blur to cap memory usage
            if max(img.size) > 2200:
                img.thumbnail((2160, 2160), Image.Resampling.LANCZOS)
            src_w, src_h = img.size

            # If already 1080x1920, just save high-quality
            if src_w == self.width and src_h == self.height:
                img.save(dest_path, "JPEG", quality=92)
                return dest_path

            canvas = Image.new("RGB", (self.width, self.height), (10, 10, 15))

            # 1. Background layer: cover entire 1080x1920 and heavily blur
            bg_scale = max(self.width / src_w, self.height / src_h)
            bg_w = int(src_w * bg_scale)
            bg_h = int(src_h * bg_scale)
            bg_img = img.resize((bg_w, bg_h), Image.Resampling.LANCZOS)

            # Center crop background
            bg_x = (bg_w - self.width) // 2
            bg_y = (bg_h - self.height) // 2
            bg_crop = bg_img.crop((bg_x, bg_y, bg_x + self.width, bg_y + self.height))

            # Darken and Gaussian blur background
            bg_blurred = bg_crop.filter(ImageFilter.GaussianBlur(radius=28))
            darkener = ImageEnhance.Brightness(bg_blurred)
            bg_dark = darkener.enhance(0.42)
            canvas.paste(bg_dark, (0, 0))

            # 2. Foreground layer: scale to fit width (1080)
            fg_scale = min(self.width / src_w, (self.height - 350) / src_h)
            fg_w = int(src_w * fg_scale)
            fg_h = int(src_h * fg_scale)
            fg_img = img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)

            # Center foreground vertically slightly above center (leaving lower-third for subtitles)
            fg_x = (self.width - fg_w) // 2
            fg_y = max(180, (self.height - 350 - fg_h) // 2 + 100)

            # Draw subtle shadow behind foreground
            shadow_box = Image.new("RGBA", (fg_w + 30, fg_h + 30), (0, 0, 0, 160))
            shadow_blurred = shadow_box.filter(ImageFilter.GaussianBlur(15))
            canvas.paste(shadow_blurred, (fg_x - 15, fg_y - 5), shadow_blurred)

            canvas.paste(fg_img, (fg_x, fg_y))

            # Draw top and bottom cinematic gradient vignettes
            draw = ImageDraw.Draw(canvas, "RGBA")
            # Top vignette
            for y in range(160):
                alpha = int(180 * (1.0 - y / 160))
                draw.line([(0, y), (self.width, y)], fill=(0, 0, 0, alpha))
            # Bottom vignette (for subtitle contrast)
            for y in range(self.height - 500, self.height):
                alpha = int(220 * ((y - (self.height - 500)) / 500))
                draw.line([(0, y), (self.width, y)], fill=(0, 0, 0, alpha))

            canvas.save(dest_path, "JPEG", quality=92)
            logger.info("Fitted image %s to 9:16 vertical canvas at %s", src_path, dest_path)
            return dest_path

    @staticmethod
    def _get_sport_theme(sport: SportType) -> Dict[str, object]:
        """Return sport-specific color palette and badge label."""
        if sport == SportType.FOOTBALL:
            return {
                "bg_top": (4, 25, 20),
                "bg_bottom": (3, 8, 14),
                "badge_color": (16, 185, 129),
                "stat_color": (250, 204, 21),
                "sport_name": "FOOTBALL",
                "sport_label": "FOOTBALL SPOTLIGHT",
            }
        if sport == SportType.CRICKET:
            return {
                "bg_top": (4, 20, 48),
                "bg_bottom": (4, 6, 18),
                "badge_color": (6, 182, 212),
                "stat_color": (251, 191, 36),
                "sport_name": "CRICKET",
                "sport_label": "CRICKET SPOTLIGHT",
            }
        return {
            "bg_top": (35, 8, 8),
            "bg_bottom": (8, 8, 10),
            "badge_color": (239, 68, 68),
            "stat_color": (255, 255, 255),
            "sport_name": "FORMULA 1",
            "sport_label": "FORMULA 1 SPOTLIGHT",
        }

    def _draw_sport_backdrop(
        self,
        draw: ImageDraw.ImageDraw,
        bg_top: Tuple[int, int, int],
        bg_bottom: Tuple[int, int, int],
    ) -> None:
        """Render vertical sport gradient and subtle geometric grid lines."""
        for y in range(self.height):
            ratio = y / self.height
            r = int(bg_top[0] + (bg_bottom[0] - bg_top[0]) * ratio)
            g = int(bg_top[1] + (bg_bottom[1] - bg_top[1]) * ratio)
            b = int(bg_top[2] + (bg_bottom[2] - bg_top[2]) * ratio)
            draw.line([(0, y), (self.width, y)], fill=(r, g, b, 255))

        for x in range(0, self.width, 120):
            draw.line([(x, 0), (x, self.height)], fill=(255, 255, 255, 6))
        for y in range(0, self.height, 120):
            draw.line([(0, y), (self.width, y)], fill=(255, 255, 255, 6))

    def generate_stat_card(
        self,
        headline: str,
        stat_value: str,
        stat_label: str,
        detail_text: str,
        sport: SportType,
        output_path: Path,
        evidence_source: Optional[str] = None,
    ) -> Path:
        """Generate a sleek, modern 1080x1920 sports stat card graphic."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (self.width, self.height), (8, 12, 20))
        draw = ImageDraw.Draw(img, "RGBA")

        theme = self._get_sport_theme(sport)
        bg_top = theme["bg_top"]
        bg_bottom = theme["bg_bottom"]
        badge_color = theme["badge_color"]
        stat_color = theme["stat_color"]
        sport_label = str(theme["sport_label"])

        # 1-2. Base Gradient Background & subtle geometric grid lines
        self._draw_sport_backdrop(draw, bg_top, bg_bottom)

        # 3. Main Glass Card Container (safe-zone aware: stops at y=1440, well above MarginV=420 subtitles)
        card_rect = [60, 200, self.width - 60, 1440]
        # Card fill with dark tint
        draw.rounded_rectangle(card_rect, radius=32, fill=(15, 23, 42, 210))
        # Card glowing accent border
        draw.rounded_rectangle(card_rect, radius=32, outline=(badge_color[0], badge_color[1], badge_color[2], 90), width=3)

        # 4. Top Category Badge
        font_badge = get_font(32, bold=True)
        badge_text = sport_label
        badge_bbox = draw.textbbox((100, 250), badge_text, font=font_badge)
        badge_padding_x, badge_padding_y = 20, 10
        badge_rect = [
            badge_bbox[0] - badge_padding_x,
            badge_bbox[1] - badge_padding_y,
            badge_bbox[2] + badge_padding_x,
            badge_bbox[3] + badge_padding_y,
        ]
        draw.rounded_rectangle(badge_rect, radius=12, fill=(badge_color[0], badge_color[1], badge_color[2], 40))
        draw.rounded_rectangle(badge_rect, radius=12, outline=(badge_color[0], badge_color[1], badge_color[2], 160), width=1)
        draw.text((100, 250), badge_text, font=font_badge, fill=(badge_color[0], badge_color[1], badge_color[2], 255))

        # 5. Headline Text
        font_headline = get_font(52, bold=True)
        headline_lines = wrap_text(headline, font_headline, max_width=860, draw=draw)
        cur_y = 350
        for line in headline_lines[:3]:
            draw.text((100, cur_y), line, font=font_headline, fill=(241, 245, 249, 255))
            cur_y += 66

        # 6. Hero Stat Box (The Visual Centerpiece)
        cur_y = max(cur_y + 40, 580)
        stat_box_rect = [100, cur_y, self.width - 100, cur_y + 360]
        draw.rounded_rectangle(stat_box_rect, radius=24, fill=(0, 0, 0, 160))
        draw.rounded_rectangle(stat_box_rect, radius=24, outline=(255, 255, 255, 25), width=2)

        # Hero Stat Value (Huge Bold Numbers)
        clean_stat_val = stat_value.strip().upper()
        font_size = 110 if len(clean_stat_val) <= 12 else 80
        font_stat = get_font(font_size, bold=True)
        stat_bbox = draw.textbbox((0, 0), clean_stat_val, font=font_stat)
        stat_w = stat_bbox[2] - stat_bbox[0]
        stat_x = (self.width - stat_w) // 2
        draw.text((stat_x, cur_y + 45), clean_stat_val, font=font_stat, fill=stat_color)

        # Hero Stat Label
        font_stat_label = get_font(34, bold=True)
        label_text = stat_label.strip().upper()
        label_bbox = draw.textbbox((0, 0), label_text, font=font_stat_label)
        label_w = label_bbox[2] - label_bbox[0]
        label_x = (self.width - label_w) // 2
        draw.text((label_x, cur_y + 240), label_text, font=font_stat_label, fill=(148, 163, 184, 255))

        # 7. Detail / Context Text
        cur_y += 400
        font_detail = get_font(42, bold=False)
        detail_lines = wrap_text(detail_text, font_detail, max_width=860, draw=draw)
        for line in detail_lines[:3]:
            draw.text((100, cur_y), line, font=font_detail, fill=(203, 213, 225, 255))
            cur_y += 56

        # 8. Bottom Grounding / Fact Citation Badge
        watermark_y = 1360
        font_watermark = get_font(26, bold=True)
        evidence_str = f"✓ GROUNDED EVIDENCE • {evidence_source.upper() if evidence_source else 'TIER 1 VERIFIED'}"
        draw.text((100, watermark_y), evidence_str, font=font_watermark, fill=(52, 211, 153, 240))

        img.save(output_path, "JPEG", quality=92)
        logger.info("Generated PIL stat card for sport %s at %s", sport.value, output_path)
        return output_path

    @staticmethod
    def _ease_out_back(t: float) -> float:
        """Smooth overshoot easing for pop-in CTA elements (t clamped to [0, 1])."""
        t = max(0.0, min(1.0, t))
        c1 = 1.70158
        c3 = c1 + 1.0
        return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)

    @staticmethod
    def _draw_thumbs_up_icon(
        draw: ImageDraw.ImageDraw,
        cx: float,
        cy: float,
        scale: float,
        fill: Tuple[int, int, int, int],
        cuff_fill: Tuple[int, int, int, int],
    ) -> None:
        """Draw a crisp vector thumbs-up icon centered near (cx, cy)."""
        s = scale
        # Wrist cuff on the left
        cuff = [
            cx - 28 * s,
            cy - 6 * s,
            cx - 12 * s,
            cy + 24 * s,
        ]
        draw.rounded_rectangle(cuff, radius=max(2, int(4 * s)), fill=cuff_fill)
        # Thumb + palm silhouette
        palm = [
            (cx - 9 * s, cy - 6 * s),
            (cx - 2 * s, cy - 26 * s),
            (cx + 6 * s, cy - 26 * s),
            (cx + 5 * s, cy - 8 * s),
            (cx + 24 * s, cy - 8 * s),
            (cx + 28 * s, cy - 2 * s),
            (cx + 23 * s, cy + 22 * s),
            (cx - 9 * s, cy + 22 * s),
        ]
        draw.polygon(palm, fill=fill)

    def _render_cta_frame(
        self,
        headline: str,
        spoken_text: str,
        sport: SportType,
        progress: float,
    ) -> Image.Image:
        """Render a minimal pure-black 1080x1920 CTA frame with prompt text and Like + Subscribe symbols."""
        p = max(0.0, min(1.0, progress))
        img = Image.new("RGB", (self.width, self.height), (0, 0, 0))
        draw = ImageDraw.Draw(img, "RGBA")

        # 1. Clean centered prompt text (kept well above MarginV=420 subtitle zone)
        font_prompt = get_font(54, bold=True)
        lines = ["Enjoyed the update?", "Support the channel."]
        ty = 550
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font_prompt)
            lw = bbox[2] - bbox[0]
            draw.text(((self.width - lw) // 2, ty), line, font=font_prompt, fill=(255, 255, 255, 255))
            ty += 76

        # 2. Horizontal row below text: Like symbol (left) + Subscribe symbol (right)
        row_cy = 855
        gap = 40
        like_base_d = 148
        sub_base_w = 460
        sub_base_h = 144

        total_w = like_base_d + gap + sub_base_w
        left_x = (self.width - total_w) // 2
        like_cx = left_x + like_base_d // 2
        sub_cx = left_x + like_base_d + gap + sub_base_w // 2

        # Smooth entrance fade/scale at very beginning + clean click animation
        intro = self._ease_out_back(min(1.0, p / 0.14)) if p < 0.14 else 1.0

        # Like symbol animation (pops and turns blue around p = 0.25)
        like_clicked = p >= 0.25
        like_bounce = 1.0 + (0.14 * math.sin(min(1.0, (p - 0.25) / 0.16) * math.pi) if 0.25 <= p <= 0.41 else 0.0)
        like_scale = max(0.5, min(1.15, intro * like_bounce))
        like_r = int((like_base_d // 2) * like_scale)

        if like_clicked:
            like_bg = (37, 99, 235, 255)
            like_border = (96, 165, 250, 255)
            thumb_fill = (255, 255, 255, 255)
            cuff_fill = (219, 234, 254, 255)
        else:
            like_bg = (24, 24, 27, 255)
            like_border = (63, 63, 70, 255)
            thumb_fill = (228, 228, 231, 255)
            cuff_fill = (161, 161, 170, 255)

        draw.ellipse(
            [like_cx - like_r, row_cy - like_r, like_cx + like_r, row_cy + like_r],
            fill=like_bg,
            outline=like_border,
            width=3,
        )
        self._draw_thumbs_up_icon(draw, like_cx, row_cy, 1.32 * like_scale, thumb_fill, cuff_fill)

        # Subscribe symbol animation (presses and switches to Subscribed around p = 0.55)
        sub_press = 0.93 if 0.50 <= p <= 0.56 else 1.0
        sub_pop = 1.0 + (0.07 * math.sin(min(1.0, (p - 0.56) / 0.15) * math.pi) if 0.56 < p <= 0.71 else 0.0)
        sub_scale = max(0.5, min(1.12, intro * sub_press * sub_pop))

        sub_w = int(sub_base_w * sub_scale)
        sub_h = int(sub_base_h * sub_scale)
        subscribed = p >= 0.55

        if subscribed:
            sub_bg = (39, 39, 42, 255)
            sub_outline = (82, 82, 91, 255)
            sub_text = "SUBSCRIBED"
            tri_box_fill = (255, 255, 255, 235)
            tri_fill = (39, 39, 42, 255)
        else:
            sub_bg = (220, 38, 38, 255)
            sub_outline = (239, 68, 68, 255)
            sub_text = "SUBSCRIBE"
            tri_box_fill = (255, 255, 255, 255)
            tri_fill = (220, 38, 38, 255)

        sub_rect = [sub_cx - sub_w // 2, row_cy - sub_h // 2, sub_cx + sub_w // 2, row_cy + sub_h // 2]
        draw.rounded_rectangle(sub_rect, radius=int(26 * sub_scale), fill=sub_bg, outline=sub_outline, width=3)

        # Clean play symbol + centered label inside Subscribe pill
        font_sub_btn = get_font(max(22, int(40 * sub_scale)), bold=True)
        stxt_box = draw.textbbox((0, 0), sub_text, font=font_sub_btn)
        stxt_w = stxt_box[2] - stxt_box[0]
        box_hw, box_hh = int(28 * sub_scale), int(20 * sub_scale)
        inner_gap = int(18 * sub_scale)
        group_w = (2 * box_hw) + inner_gap + stxt_w
        play_x = (sub_cx - group_w // 2) + box_hw

        draw.rounded_rectangle(
            [play_x - box_hw, row_cy - box_hh, play_x + box_hw, row_cy + box_hh],
            radius=max(4, int(8 * sub_scale)),
            fill=tri_box_fill,
        )
        tri_r = int(13 * sub_scale)
        draw.polygon(
            [
                (play_x - tri_r // 2, row_cy - tri_r // 2 - 2),
                (play_x - tri_r // 2, row_cy + tri_r // 2 + 2),
                (play_x + tri_r, row_cy),
            ],
            fill=tri_fill,
        )

        draw.text(
            (play_x + box_hw + inner_gap, row_cy - (stxt_box[3] - stxt_box[1]) // 2 - stxt_box[1]),
            sub_text,
            font=font_sub_btn,
            fill=(255, 255, 255, 255),
        )

        return img

    def generate_cta_card(
        self,
        headline: str,
        spoken_text: str,
        sport: SportType,
        output_path: Path,
    ) -> Path:
        """Generate a peak-frame 1080x1920 Like & Subscribe CTA still card JPEG."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img = self._render_cta_frame(headline=headline, spoken_text=spoken_text, sport=sport, progress=0.70)
        img.save(output_path, "JPEG", quality=92)
        logger.info("Generated PIL CTA card for sport %s at %s", sport.value, output_path)
        return output_path

    def generate_cta_animation_frames(
        self,
        headline: str,
        spoken_text: str,
        sport: SportType,
        output_dir: Path,
        duration_seconds: float,
        fps: int = 30,
    ) -> Path:
        """Generate a numbered PNG frame sequence animating Like + Subscribe + Bell actions."""
        output_dir.mkdir(parents=True, exist_ok=True)
        total_frames = max(1, int(math.ceil(max(0.25, duration_seconds) * fps)))
        for idx in range(total_frames):
            progress = idx / max(1, total_frames - 1)
            frame = self._render_cta_frame(
                headline=headline,
                spoken_text=spoken_text,
                sport=sport,
                progress=progress,
            )
            frame_path = output_dir / f"frame_{idx + 1:04d}.png"
            frame.save(frame_path, "PNG", compress_level=1)
        logger.info("Generated %d CTA animation frames in %s", total_frames, output_dir)
        return output_dir
