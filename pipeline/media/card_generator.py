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

    @staticmethod
    def _draw_bell_icon(
        draw: ImageDraw.ImageDraw,
        cx: float,
        cy: float,
        scale: float,
        angle_deg: float,
        fill: Tuple[int, int, int, int],
        ring_alpha: int,
    ) -> None:
        """Draw a rotated vector notification bell with optional ringing sound arcs."""
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        def rot(px: float, py: float) -> Tuple[float, float]:
            return (cx + (px * cos_a - py * sin_a) * scale, cy + (px * sin_a + py * cos_a) * scale)

        # Bell body points relative to pivot near top
        body_pts = [
            rot(0, -24),
            rot(15, -18),
            rot(20, 4),
            rot(27, 15),
            rot(-27, 15),
            rot(-20, 4),
            rot(-15, -18),
        ]
        draw.polygon(body_pts, fill=fill)
        # Top knob and bottom clapper
        knob_c = rot(0, -27)
        r_knob = max(2, 4 * scale)
        draw.ellipse([knob_c[0] - r_knob, knob_c[1] - r_knob, knob_c[0] + r_knob, knob_c[1] + r_knob], fill=fill)
        clap_c = rot(0, 21)
        r_clap = max(3, 6 * scale)
        draw.ellipse([clap_c[0] - r_clap, clap_c[1] - r_clap, clap_c[0] + r_clap, clap_c[1] + r_clap], fill=fill)

        if ring_alpha > 0:
            arc_color = (fill[0], fill[1], fill[2], min(255, ring_alpha))
            r_outer = 38 * scale
            draw.arc([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], start=-35, end=35, fill=arc_color, width=max(2, int(4 * scale)))
            draw.arc([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], start=145, end=215, fill=arc_color, width=max(2, int(4 * scale)))

    def _render_cta_frame(
        self,
        headline: str,
        spoken_text: str,
        sport: SportType,
        progress: float,
    ) -> Image.Image:
        """Render a single 1080x1920 animation frame for the Like & Subscribe CTA beat."""
        p = max(0.0, min(1.0, progress))
        img = Image.new("RGB", (self.width, self.height), (8, 12, 20))
        draw = ImageDraw.Draw(img, "RGBA")

        theme = self._get_sport_theme(sport)
        bg_top = theme["bg_top"]
        bg_bottom = theme["bg_bottom"]
        badge_color = theme["badge_color"]
        stat_color = theme["stat_color"]
        sport_name = str(theme["sport_name"])

        self._draw_sport_backdrop(draw, bg_top, bg_bottom)

        # Ambient radial glow behind the main CTA card (kept clear of bottom subtitle zone y>=1440)
        glow_cx, glow_cy = self.width // 2, 830
        for step in range(5, 0, -1):
            rad = 180 + step * 75
            alpha = int((6 - step) * 8)
            draw.ellipse(
                [glow_cx - rad, glow_cy - rad, glow_cx + rad, glow_cy + rad],
                fill=(badge_color[0], badge_color[1], badge_color[2], alpha),
            )

        # Main CTA Glass Card (stops at y=1410 to preserve clean space for MarginV=420 ASS subtitles)
        card_rect = [70, 210, self.width - 70, 1410]
        draw.rounded_rectangle(card_rect, radius=36, fill=(13, 20, 38, 224))
        draw.rounded_rectangle(
            card_rect,
            radius=36,
            outline=(badge_color[0], badge_color[1], badge_color[2], 125),
            width=3,
        )

        # 1. Top Pill Badge (channel name without @handle)
        font_badge = get_font(30, bold=True)
        badge_text = f"{sport_name}  •  SPORTS CONTENT STUDIO"
        badge_bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        bw = badge_bbox[2] - badge_bbox[0]
        bx = (self.width - bw) // 2
        by = 268
        draw.rounded_rectangle(
            [bx - 28, by - 12, bx + bw + 28, by + (badge_bbox[3] - badge_bbox[1]) + 16],
            radius=16,
            fill=(badge_color[0], badge_color[1], badge_color[2], 42),
            outline=(badge_color[0], badge_color[1], badge_color[2], 180),
            width=2,
        )
        draw.text((bx, by), badge_text, font=font_badge, fill=(badge_color[0], badge_color[1], badge_color[2], 255))

        # 2. Story Context Headline + CTA Heading
        font_title = get_font(44, bold=True)
        ctx_lines = wrap_text(headline or "Thanks for watching!", font_title, max_width=840, draw=draw)[:2]
        ty = 355
        for line in ctx_lines:
            lbox = draw.textbbox((0, 0), line, font=font_title)
            lw = lbox[2] - lbox[0]
            draw.text(((self.width - lw) // 2, ty), line, font=font_title, fill=(226, 232, 240, 245))
            ty += 58

        font_sub = get_font(30, bold=False)
        prompt_line = "ENJOYED THIS BREAKDOWN? SUPPORT THE CHANNEL"
        pbox = draw.textbbox((0, 0), prompt_line, font=font_sub)
        draw.text(
            ((self.width - (pbox[2] - pbox[0])) // 2, 505),
            prompt_line,
            font=font_sub,
            fill=(stat_color[0], stat_color[1], stat_color[2], 235),
        )

        # 3. Animated LIKE Button Pill (active click around p = 0.16..0.38)
        like_intro = self._ease_out_back(min(1.0, p / 0.16)) if p < 0.16 else 1.0
        like_clicked = p >= 0.24
        like_bounce = 1.0 + (0.14 * math.sin(min(1.0, (p - 0.24) / 0.18) * math.pi) if 0.24 <= p <= 0.42 else 0.0)
        like_scale = max(0.35, min(1.16, like_intro * like_bounce))

        like_w = int(680 * like_scale)
        like_h = int(146 * like_scale)
        like_cx, like_cy = self.width // 2, 690
        like_rect = [like_cx - like_w // 2, like_cy - like_h // 2, like_cx + like_w // 2, like_cy + like_h // 2]

        if like_clicked:
            like_bg = (37, 99, 235, 245)
            like_outline = (147, 197, 253, 255)
            like_label = "LIKED!"
            thumb_fill = (255, 255, 255, 255)
            cuff_fill = (191, 219, 254, 255)
        else:
            like_bg = (30, 41, 59, 235)
            like_outline = (100, 116, 139, 190)
            like_label = "HIT LIKE"
            thumb_fill = (203, 213, 225, 240)
            cuff_fill = (148, 163, 184, 240)

        draw.rounded_rectangle(like_rect, radius=30, fill=like_bg, outline=like_outline, width=3)
        self._draw_thumbs_up_icon(draw, like_cx - int(155 * like_scale), like_cy, 1.35 * like_scale, thumb_fill, cuff_fill)

        font_btn = get_font(max(24, int(52 * min(1.12, like_scale))), bold=True)
        ltxt_box = draw.textbbox((0, 0), like_label, font=font_btn)
        draw.text(
            (like_cx - int(75 * like_scale), like_cy - (ltxt_box[3] - ltxt_box[1]) // 2 - 4),
            like_label,
            font=font_btn,
            fill=(255, 255, 255, 255),
        )

        # Particle burst around Like button immediately after click (0.24 <= p <= 0.46)
        if 0.24 <= p <= 0.46:
            burst_t = (p - 0.24) / 0.22
            burst_alpha = int(255 * (1.0 - burst_t))
            for k in range(8):
                ang = (k / 8.0) * 2.0 * math.pi + 0.2
                dist = 65 + burst_t * 110
                px = like_cx - 155 + math.cos(ang) * dist
                py = like_cy + math.sin(ang) * dist * 0.72
                pr = max(3, int(9 * (1.0 - burst_t * 0.6)))
                draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(250, 204, 21, burst_alpha))

        # 4. Animated SUBSCRIBE Button + Ripple Ring (active click around p = 0.50)
        sub_intro = self._ease_out_back(min(1.0, max(0.0, p - 0.12) / 0.18)) if p < 0.30 else 1.0
        sub_press = 0.92 if 0.48 <= p <= 0.55 else 1.0
        sub_pop = 1.0 + (0.09 * math.sin(min(1.0, (p - 0.55) / 0.16) * math.pi) if 0.55 < p <= 0.71 else 0.0)
        sub_scale = max(0.35, min(1.12, sub_intro * sub_press * sub_pop))

        sub_w = int(760 * sub_scale)
        sub_h = int(172 * sub_scale)
        sub_cx, sub_cy = self.width // 2, 925

        # Ripple wave expanding on Subscribe click
        if 0.52 <= p <= 0.85:
            rip_t = (p - 0.52) / 0.33
            rip_pad = int(rip_t * 110)
            rip_alpha = int(220 * (1.0 - rip_t))
            draw.rounded_rectangle(
                [sub_cx - sub_w // 2 - rip_pad, sub_cy - sub_h // 2 - rip_pad // 2,
                 sub_cx + sub_w // 2 + rip_pad, sub_cy + sub_h // 2 + rip_pad // 2],
                radius=38 + rip_pad // 3,
                outline=(badge_color[0], badge_color[1], badge_color[2], rip_alpha),
                width=5,
            )

        subscribed = p >= 0.53
        if subscribed:
            sub_bg = (22, 163, 74, 245) if sport != SportType.F1 else (30, 41, 59, 250)
            sub_outline = (badge_color[0], badge_color[1], badge_color[2], 255)
            sub_text = "SUBSCRIBED"
        else:
            sub_bg = (220, 38, 38, 255)
            sub_outline = (254, 202, 202, 230)
            sub_text = "SUBSCRIBE"

        sub_rect = [sub_cx - sub_w // 2, sub_cy - sub_h // 2, sub_cx + sub_w // 2, sub_cy + sub_h // 2]
        draw.rounded_rectangle(sub_rect, radius=34, fill=sub_bg, outline=sub_outline, width=4)

        # Left white play triangle badge inside Subscribe pill
        play_x = sub_cx - int(225 * sub_scale)
        tri_r = int(22 * sub_scale)
        draw.rounded_rectangle(
            [play_x - int(42 * sub_scale), sub_cy - int(28 * sub_scale),
             play_x + int(42 * sub_scale), sub_cy + int(28 * sub_scale)],
            radius=12,
            fill=(255, 255, 255, 245),
        )
        tri_fill = (22, 163, 74, 255) if (subscribed and sport != SportType.F1) else (220, 38, 38, 255)
        draw.polygon(
            [(play_x - tri_r // 2, sub_cy - tri_r // 2),
             (play_x - tri_r // 2, sub_cy + tri_r // 2),
             (play_x + tri_r, sub_cy)],
            fill=tri_fill,
        )

        font_sub_btn = get_font(max(26, int(58 * min(1.10, sub_scale))), bold=True)
        stxt_box = draw.textbbox((0, 0), sub_text, font=font_sub_btn)
        draw.text(
            (sub_cx - int(125 * sub_scale), sub_cy - (stxt_box[3] - stxt_box[1]) // 2 - 4),
            sub_text,
            font=font_sub_btn,
            fill=(255, 255, 255, 255),
        )

        # Animated Bell badge & ringing wave (p >= 0.56)
        bell_cx, bell_cy = self.width // 2, 1140
        if p >= 0.56:
            bell_t = min(1.0, (p - 0.56) / 0.34)
            swing = 22.0 * math.sin(bell_t * 4.0 * math.pi) * (1.0 - bell_t * 0.7)
            ring_alpha = int(240 * (1.0 - bell_t * 0.5))
            bell_fill = (250, 204, 21, 255)
        else:
            swing = 0.0
            ring_alpha = 0
            bell_fill = (148, 163, 184, 180)
        self._draw_bell_icon(draw, bell_cx, bell_cy, scale=1.55, angle_deg=swing, fill=bell_fill, ring_alpha=ring_alpha)

        # Animated pointer cursor approaching and clicking Subscribe (0.28 <= p <= 0.62)
        if 0.28 <= p <= 0.62:
            cur_t = min(1.0, max(0.0, (p - 0.28) / 0.22))
            cx_pos = int(sub_cx + 280 - 150 * cur_t)
            cy_pos = int(1160 - 185 * cur_t)
            cursor_poly = [
                (cx_pos, cy_pos),
                (cx_pos + 38, cy_pos + 22),
                (cx_pos + 20, cy_pos + 26),
                (cx_pos + 28, cy_pos + 48),
                (cx_pos + 16, cy_pos + 52),
                (cx_pos + 8, cy_pos + 30),
                (cx_pos - 4, cy_pos + 42),
            ]
            draw.polygon(cursor_poly, fill=(255, 255, 255, 245), outline=(15, 23, 42, 255))

        # 5. Footer inside safe zone
        font_footer = get_font(28, bold=True)
        footer_text = "SPORTS CONTENT STUDIO  •  LIKE & SUBSCRIBE FOR MORE"
        fbox = draw.textbbox((0, 0), footer_text, font=font_footer)
        draw.text(
            ((self.width - (fbox[2] - fbox[0])) // 2, 1300),
            footer_text,
            font=font_footer,
            fill=(148, 163, 184, 230),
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
