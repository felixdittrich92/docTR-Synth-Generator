import random

import numpy as np
from PIL import Image

from generator.components import GenerationConfig, TextImageGenerator, TextStyle


def _gen(tiny_font_dir, temp_image_dir, **kw):
    base = dict(
        font_dir=tiny_font_dir,
        bg_image_dir=temp_image_dir,
        output_dir="ds",
        num_images=1,
        auto_download_fonts=False,
        languages=None,
        font_size_range=(12, 14),
        padding=1,
        supersample=2,
        colored_ink_prob=0.0,
        ink_color_jitter=0.0,
        rotation_prob=0.0,
        blur_prob=0.0,
        perspective_prob=0.0,
        pixel_dropout_prob=0.0,
        final_blur_prob=0.0,
        noise_prob=0.0,
        jpeg_prob=0.0,
        brightness_jitter=0.0,
        contrast_jitter=0.0,
    )
    base.update(kw)
    return TextImageGenerator(GenerationConfig.flat(**base))


def test_is_text_visible(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    opaque = Image.new("RGBA", (20, 20), (0, 0, 0, 255))
    transparent = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    assert gen.is_text_visible(opaque) is True
    assert gen.is_text_visible(transparent) is False


def test_decide_style_dark_on_light(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    random.seed(0)
    np.random.seed(0)
    white = Image.new("RGB", (20, 20), (255, 255, 255))
    style = gen._decide_style(white, bold_width=0, outline_width=0)
    lum = 0.299 * style.fill_color[0] + 0.587 * style.fill_color[1] + 0.114 * style.fill_color[2]
    assert lum < 200  # ink is clearly darker than a white background


def test_decide_style_light_on_dark(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    random.seed(0)
    np.random.seed(0)
    black = Image.new("RGB", (20, 20), (0, 0, 0))
    style = gen._decide_style(black, bold_width=0, outline_width=0)
    lum = 0.299 * style.fill_color[0] + 0.587 * style.fill_color[1] + 0.114 * style.fill_color[2]
    assert lum > 50  # ink is clearly lighter than a black background


def test_recolor_applies_fill_and_opacity(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    coverage = Image.new("RGBA", (4, 4), (0, 0, 0, 255))
    style = TextStyle(fill_color=(200, 50, 60), opacity=128)
    out = gen._recolor(coverage, style)
    arr = np.array(out)
    assert tuple(arr[0, 0, :3]) == (200, 50, 60)
    assert arr[0, 0, 3] == 128  # alpha scaled by opacity/255 from 255


def test_generate_image_end_to_end(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    img = gen.generate_image("Test")
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size[0] > 0 and img.size[1] > 0


def test_generate_image_none_without_font(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    # Cyrillic is not covered by the tiny font and auto-download is disabled.
    assert gen.generate_image("Привет") is None


def test_generate_image_outline_path(tiny_font_dir, temp_image_dir):
    # outline_prob=1.0 forces the rarer two-tone re-render branch.
    gen = _gen(tiny_font_dir, temp_image_dir, outline_prob=1.0, outline_width_frac_range=(0.05, 0.05))
    img = gen.generate_image("Test")
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"


def test_generate_image_accepts_a_font_override(tiny_font_dir, temp_image_dir):
    gen = _gen(tiny_font_dir, temp_image_dir)
    font = next(iter(gen.font_selector.font_support_table))
    assert gen.generate_image("abc", font_path=font) is not None


def test_margins_scale_and_cut(tiny_font_dir, temp_image_dir):
    """Per-side margin scale; a cut sits past the padding, into the ink, no deeper than its share of the height."""
    gen = _gen(
        tiny_font_dir,
        temp_image_dir,
        margin_prob=1.0,
        margin_range=(0.2, 0.2),
        margin_scale=(1.0, 1.0, 0.5, 0.0),
        cut_prob=(0.0, 0.0, 0.0, 1.0),
        cut_range=(0.0, 0.0, 0.0, 0.1),
    )
    pad = gen.config.recognition.padding
    random.seed(0)
    for _ in range(50):
        left, top, right, bottom = gen._margins(100)
        assert (left, top, right) == (20, 20, 10)
        assert -(pad + 10) <= bottom <= -pad  # past the padding, up to 10% of the height


def test_loose_margins(tiny_font_dir, temp_image_dir):
    """A loose box draws every side from loose_range on its own, ignoring scale and cuts."""
    gen = _gen(
        tiny_font_dir,
        temp_image_dir,
        margin_prob=1.0,
        margin_scale=(0.0, 0.0, 0.0, 0.0),
        cut_prob=(1.0, 1.0, 1.0, 1.0),
        loose_prob=1.0,
        loose_range=(0.1, 0.5),
    )
    random.seed(0)
    sides = [gen._margins(100) for _ in range(50)]
    assert all(10 <= m <= 50 for box in sides for m in box)
    assert len(set(sides)) > 1 and any(len(set(box)) > 1 for box in sides)  # sides drawn on their own


def test_cut_margins_compose(tiny_font_dir, temp_image_dir):
    """A box cutting into the ink on every side still renders (context, rules and cells clip to the crop)."""
    gen = _gen(
        tiny_font_dir,
        temp_image_dir,
        context_prob=1.0,
        cut_prob=(1.0, 1.0, 1.0, 1.0),
        cut_range=(0.05, 0.05, 0.05, 0.1),
    )
    random.seed(1)
    np.random.seed(1)
    for _ in range(10):
        assert gen.generate_image("Hello") is not None
