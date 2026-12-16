"""The list of every editing tool.

This is the bridge between the engine and the window. Each Tool says which function
to run, which sliders it needs and how to explain it. The window reads this list and
builds its menus and sliders automatically, so adding a tool means adding one entry.
"""
from dataclasses import dataclass, field

import numpy as np

from processing import adjust, analyze, combine, filters, noise, transform


@dataclass
class P:
    """One control. kind: int, float, choice, bool, text, image or images."""
    key: str
    label: str
    kind: str
    default: object = None
    lo: float = 0
    hi: float = 100
    step: float = 1
    options: list = None


@dataclass
class Tool:
    name: str
    category: str
    lab: str
    func: object
    params: list
    formula: str
    explain: str
    kernels: list = field(default_factory=list)    # [(title, array)]

    def run(self, img, values):
        for p in self.params:
            if p.kind in ("image", "images") and values.get(p.key) is None:
                return img                          # still waiting for a second photo
        return self.func(img, **values)


def _k(default=3):
    return P("k", "Window size", "choice", default, options=[3, 5, 7, 9])


def _method(default="Bilinear"):
    return P("method", "Interpolation", "choice", default, options=transform.METHODS)


_other = P("other", "Second image", "image")

TOOLS = [
    # ---------------------------------------------------------------- Transform
    Tool("Crop", "Transform", "Lab 5", transform.crop,
         [P(s.lower(), f"{s} (%)", "int", 0, 0, 90) for s in ("Left", "Top", "Right", "Bottom")],
         "g = f[y0:y1, x0:x1]", "Keeps a rectangle of the pixel matrix and discards the rest."),
    Tool("Resize", "Transform", "Lab 5", transform.resize,
         [P("scale_x", "Width (%)", "int", 100, 5, 300), P("scale_y", "Height (%)", "int", 100, 5, 300),
          _method("Bicubic")],
         "g(x, y) = f(x / sx, y / sy)",
         "The new pixel positions fall between old pixels, so values must be estimated. Nearest neighbour copies "
         "1 pixel (blocky), bilinear averages 4 (smooth), bicubic uses 16 (smooth and sharper)."),
    Tool("Rotate", "Transform", "Lab 5", transform.rotate,
         [P("angle", "Angle (degrees)", "int", 0, -180, 180), _method(),
          P("expand", "Enlarge canvas to fit", "bool", True)],
         "x' = x cos θ - y sin θ\ny' = x sin θ + y cos θ",
         "Uses inverse mapping: every output pixel looks up where it came from, so there are no holes. "
         "Corners are black because they come from outside the original image."),
    Tool("Flip", "Transform", "Lab 5", transform.flip,
         [P("direction", "Direction", "choice", "Horizontal", options=["Horizontal", "Vertical", "Both"])],
         "g(x, y) = f(W - 1 - x, y)", "Reverses the order of the columns, the rows, or both."),
    Tool("Shear", "Transform", "Lab 5", transform.shear,
         [P("shear_x", "Horizontal shear", "float", 0.0, -1, 1, 0.05),
          P("shear_y", "Vertical shear", "float", 0.0, -0.9, 0.9, 0.05), _method()],
         "x' = x + shx · y\ny' = y + shy · x",
         "Slides each row (or column) sideways by an amount that depends on its position."),
    Tool("Move", "Transform", "Lab 5", transform.translate,
         [P("dx", "Right (pixels)", "int", 0, -500, 500), P("dy", "Down (pixels)", "int", 0, -500, 500)],
         "g(x, y) = f(x - tx, y - ty)",
         "Moves every pixel by the same distance. Uncovered pixels become black."),
    # ------------------------------------------------------------------- Adjust
    Tool("Brightness & contrast", "Adjust", "Labs 4, 9", adjust.brightness_contrast,
         [P("brightness", "Brightness", "int", 0, -128, 128), P("contrast", "Contrast", "int", 0, -100, 150)],
         "s = (r - 128)(1 + c/100) + 128 + b",
         "Brightness slides the histogram left or right. Contrast widens or narrows it around the middle gray, 128."),
    Tool("Gamma", "Adjust", "Lab 9", adjust.gamma, [P("g", "Gamma", "float", 1.0, 0.2, 3.0, 0.05)],
         "s = 255 (r / 255)^γ",
         "Gamma below 1 lifts shadows, above 1 deepens them. Black and white stay fixed, and the curve always rises."),
    Tool("Saturation", "Adjust", "Lab 4", adjust.saturation, [P("amount", "Saturation (%)", "int", 100, 0, 250)],
         "g = Y + a (f - Y)", "Moves each colour toward or away from its own gray value Y."),
    Tool("Grayscale", "Adjust", "Lab 4", adjust.grayscale, [], "Y = 0.299 R + 0.587 G + 0.114 B",
         "Green counts most because the eye is most sensitive to it. Different colours can give the same gray."),
    Tool("Negative", "Adjust", "Lab 9", adjust.negative, [], "s = 255 - r", "Swaps dark and light."),
    Tool("Histogram equalization", "Adjust", "Lab 9", adjust.equalize, [],
         "s = 255 · (CDF(r) - CDFmin) / (N - CDFmin)",
         "Uses the cumulative histogram as a brightness curve, so common gray levels are spread apart. The curve "
         "never decreases, so the order of gray levels is kept. Applied to brightness only, to keep colours natural."),
    Tool("Adaptive equalization (CLAHE)", "Adjust", "Lab 9", adjust.clahe,
         [P("clip", "Clip limit", "float", 2.0, 0.5, 8, 0.5), P("tiles", "Tiles per side", "int", 8, 2, 16)],
         "equalize each tile; cap its histogram first",
         "Ordinary equalization uses one curve for the whole image. CLAHE uses one per tile, so local detail "
         "appears. The limit stops noise being amplified."),
    Tool("Contrast stretching", "Adjust", "Lab 9", adjust.stretch,
         [P("low", "Black point (%)", "int", 1, 0, 30), P("high", "White point (%)", "int", 99, 70, 100)],
         "s = 255 (r - r_low) / (r_high - r_low)",
         "Stretches the used range to fill 0-255. Unlike equalization, the mapping is a straight line."),
    Tool("Fix uneven lighting", "Adjust", "Lab 6", adjust.illumination,
         [P("sigma", "Background blur (sigma)", "int", 50, 15, 150)], "g = f / background",
         "Light multiplies a scene, so dividing by an estimate of the light removes it. A very wide blur gives "
         "that estimate."),
    Tool("HDR effect", "Adjust", "Lab 6", adjust.hdr,
         [P("strength", "Strength (%)", "int", 60, 0, 100), P("tone", "Tone mapping", "float", 3.0, 0.5, 10, 0.5)],
         "v = Σ w·E / Σ w\nlog(1 + t·v) / log(1 + t)",
         "Simulates dark, normal and bright exposures. Each pixel takes most from whichever exposes it best, then "
         "the log curve compresses the range."),
    Tool("Shading mask", "Adjust", "Lab 6", adjust.shade,
         [P("pattern", "Pattern", "choice", "Radial (vignette)",
            options=["Radial (vignette)", "Horizontal", "Vertical", "Stripes"]),
          P("strength", "Strength (%)", "int", 70, 0, 100)],
         "g = f × mask", "Multiplies every pixel by a mask between 0 (black) and 1 (unchanged)."),
    Tool("Reduce gray levels", "Adjust", "Lab 4", adjust.quantize, [P("bits", "Bits per channel", "int", 3, 1, 8)],
         "L = 2^k levels",
         "Quantization. With few levels, smooth areas break into visible bands (false contouring)."),
    Tool("Pixelate (sampling)", "Adjust", "Lab 4", adjust.pixelate,
         [P("factor", "Block size (pixels)", "int", 8, 1, 64)], "keep 1 sample per n × n block",
         "Fewer spatial samples means lower spatial resolution."),
    # -------------------------------------------------------------------- Noise
    Tool("Add noise", "Noise", "Lab 11", noise.add_noise,
         [P("kind", "Noise type", "choice", "Gaussian", options=noise.NOISES),
          P("level", "Level (std. dev. or %)", "int", 20, 0, 80), P("seed", "Random seed", "int", 0, 0, 50)],
         "g(x, y) = f(x, y) + n(x, y)",
         "Adds random values from the chosen distribution. Salt & pepper instead replaces pixels with black or white."),
    Tool("Arithmetic mean", "Noise", "Lab 11", noise.arithmetic_mean, [_k()], "g = (1 / mn) Σ f",
         "Plain average. Reduces Gaussian noise but blurs edges.", [("3x3 mean", np.full((3, 3), 1 / 9))]),
    Tool("Geometric mean", "Noise", "Lab 11", noise.geometric_mean, [_k()], "g = (Π f)^(1 / mn)",
         "Keeps a little more detail than the mean. Computed as exp(mean(log f)) to avoid overflow."),
    Tool("Harmonic mean", "Noise", "Lab 11", noise.harmonic_mean, [_k()], "g = mn / Σ (1 / f)",
         "Good for salt noise. Fails for pepper, because 1/0 is huge and dominates the sum."),
    Tool("Contra-harmonic mean", "Noise", "Lab 11", noise.contra_harmonic,
         [_k(), P("q", "Order Q", "float", 1.5, -3, 3, 0.5)], "g = Σ f^(Q+1) / Σ f^Q",
         "Positive Q removes pepper, negative Q removes salt. Q = 0 is the plain mean and Q = -1 the harmonic mean."),
    Tool("Median", "Noise", "Labs 6, 11", noise.median, [_k()], "g = median of the window",
         "Nonlinear. Extreme values end up at the ends of the sorted list and are never chosen, so it is ideal for "
         "salt & pepper."),
    Tool("Alpha-trimmed mean", "Noise", "Lab 11", noise.alpha_trimmed,
         [_k(5), P("percent", "Trim (%)", "int", 40, 0, 90, 10)], "sort, drop the extremes, average the rest",
         "Between a mean (trim 0%) and a median (trim all but the middle). Good for mixed noise."),
    Tool("Adaptive median", "Noise", "Lab 11", noise.adaptive_median,
         [P("max_size", "Largest window", "choice", 7, options=[3, 5, 7, 9])],
         "grow the window until its median is clean",
         "Changes only pixels that look like impulses, so the rest of the image stays untouched."),
    Tool("Adaptive local filter", "Noise", "Lab 11", noise.adaptive_wiener,
         [_k(5), P("sigma", "Noise strength", "int", 20, 1, 80)], "g = f - (σn² / σL²)(f - mL)",
         "In flat areas the local variance equals the noise variance, so it averages. At edges the local variance "
         "is larger, so it leaves them alone."),
    Tool("Gaussian blur", "Noise", "Lab 10", filters.gaussian_blur, [P("sigma", "Sigma", "float", 2.0, 0.5, 15, 0.5)],
         "w = exp(-(x² + y²) / 2σ²)",
         "A weighted average where near pixels count more. Done as a row pass then a column pass, which is much faster."),
    # ---------------------------------------------------------- Sharpen & edges
    Tool("Unsharp masking", "Sharpen & edges", "Lab 10", filters.unsharp,
         [P("sigma", "Blur sigma", "float", 1.5, 0.5, 6, 0.5), P("amount", "Amount k", "float", 1.0, 0, 4, 0.1)],
         "g = f + k (f - blurred)",
         "The difference from the blurred copy is the fine detail. Adding it back makes edges stronger."),
    Tool("High-boost filter", "Sharpen & edges", "Lab 10", filters.high_boost,
         [P("sigma", "Blur sigma", "float", 1.5, 0.5, 6, 0.5), P("boost", "Boost A", "float", 1.7, 1, 5, 0.1)],
         "g = f + A (f - blurred),  A > 1", "Unsharp masking with a factor above 1, for a stronger effect."),
    Tool("Laplacian sharpening", "Sharpen & edges", "Lab 10", filters.laplacian_sharpen,
         [P("strength", "Strength", "float", 1.0, 0, 3, 0.1)], "g = f - k ∇²f",
         "The Laplacian responds to rapid changes. Our mask has a negative centre, so we subtract it.",
         [("Laplacian", filters.LAPLACIAN_4)]),
    Tool("Edge detection", "Sharpen & edges", "Lab 10", filters.gradient_edges,
         [P("operator", "Operator", "choice", "Sobel", options=["Roberts", "Sobel", "Prewitt"]),
          P("threshold", "Threshold (0 = off)", "int", 0, 0, 255)], "|∇f| = √(Gx² + Gy²)",
         "First derivative. Roberts is tiny and noise-sensitive; Prewitt averages three rows; Sobel gives the "
         "middle row double weight.",
         [("Sobel Gx", filters.SOBEL_X), ("Sobel Gy", filters.SOBEL_Y), ("Prewitt Gx", filters.PREWITT_X),
          ("Roberts Gx", filters.ROBERTS_X)]),
    Tool("Laplacian edges", "Sharpen & edges", "Lab 10", filters.laplacian_edges,
         [P("neighbours", "Mask", "choice", "4 neighbours", options=["4 neighbours", "8 neighbours"])],
         "∇²f = ∂²f/∂x² + ∂²f/∂y²", "Second derivative. Gives thin double edges and is very sensitive to noise.",
         [("4 neighbours", filters.LAPLACIAN_4), ("8 neighbours", filters.LAPLACIAN_8)]),
    Tool("Line detection", "Sharpen & edges", "Lab 10", filters.line_detect,
         [P("direction", "Line direction", "choice", "Horizontal", options=list(filters.LINE_MASKS))],
         "R = Σ w·f", "Each mask responds most to thin lines in its own direction.", list(filters.LINE_MASKS.items())),
    Tool("Laplacian of Gaussian", "Sharpen & edges", "Lab 10", filters.log_edges,
         [P("sigma", "Sigma", "float", 1.5, 0.5, 5, 0.5),
          P("output", "Show", "choice", "Response", options=["Response", "Zero crossings"])], "LoG = ∇²(G ∗ f)",
         "Smooths first so the Laplacian does not amplify noise. Edges lie where the result changes sign."),
    # ------------------------------------------------------------------ Combine
    Tool("Blend two images", "Combine", "Lab 6", combine.blend, [_other, P("alpha", "This image (%)", "int", 50)],
         "g = α A + (1 - α) B", "Weighted addition. Moving the slider fades from one image to the other."),
    Tool("Add two images", "Combine", "Lab 7", combine.add,
         [_other, P("mode", "Above 255", "choice", "Clip at 255", options=["Clip at 255", "Rescale to fit"])],
         "S = A + B",
         "Sums can reach 510. Clipping burns out bright areas; rescaling keeps them but darkens the picture."),
    Tool("Subtract", "Combine", "Lab 6", combine.subtract,
         [_other, P("mode", "Order", "choice", "Absolute |A - B|", options=["Absolute |A - B|", "A - B", "B - A"])],
         "D = |A - B|", "Identical pixels become black, so only differences remain."),
    Tool("Detect changes", "Combine", "Lab 6", combine.detect_changes,
         [_other, P("threshold", "Threshold", "int", 30, 1, 200)], "changed where |A - B| > T",
         "Subtract, then threshold. The threshold ignores small differences caused by noise."),
    Tool("Multiply by a mask", "Combine", "Lab 6", combine.multiply_mask, [P("other", "Mask image", "image")],
         "g = A × (mask / 255)", "White mask areas keep the image and black areas hide it."),
    Tool("Average a burst of photos", "Combine", "Lab 7", combine.average,
         [P("others", "Other shots", "images"), P("align", "Align first (registration)", "bool", True)],
         "ḡ = (1 / K) Σ gᵢ,   noise ÷ √K",
         "Random noise differs in every shot and cancels out; the scene does not. Shots are lined up first with "
         "phase correlation, or the result would be ghosted."),
    Tool("Add text watermark", "Combine", "Lab 6", combine.watermark,
         [P("text", "Text", "text", "PixelMedic"), P("alpha", "Strength", "int", 30, 1, 120)],
         "W = host + α · watermark",
         "Adds faint text. Higher strength survives more editing but is easier to see."),
    Tool("Extract watermark", "Combine", "Lab 6", combine.extract_watermark,
         [P("other", "Original image", "image"), P("threshold", "Threshold", "int", 5, 1, 100)],
         "watermark = watermarked - host", "Subtracts the original, so only the watermark is left."),
    # ------------------------------------------------------------------ Analyze
    Tool("View one bit plane", "Analyze", "Lab 8", analyze.bit_plane, [P("bit", "Bit plane", "int", 7, 0, 7)],
         "b = (f >> n) & 1",
         "Plane 7 carries most of the picture. Planes 0 and 1 look like random noise, which is why Protect & Heal "
         "can hide data there."),
    Tool("View all bit planes", "Analyze", "Lab 8", analyze.bit_plane_sheet, [], "f = Σ bₙ · 2ⁿ",
         "Top row: planes 7, 6, 5, 4. Bottom row: 3, 2, 1, 0."),
    Tool("Keep top bit planes", "Analyze", "Lab 8", analyze.keep_top_planes,
         [P("planes", "Planes kept", "int", 3, 1, 8)], "g = f AND mask",
         "Storing 3 of 8 planes is a compression ratio of 8/3 = 2.67."),
    Tool("Pixel path (p to q)", "Analyze", "Lab 3", analyze.pixel_path,
         [P("x1", "p across (%)", "int", 10), P("y1", "p down (%)", "int", 10),
          P("x2", "q across (%)", "int", 90), P("y2", "q down (%)", "int", 90),
          P("tolerance", "Gray tolerance", "int", 60, 0, 255),
          P("adjacency", "Adjacency", "choice", "8", options=["4", "8", "m"])],
         "breadth-first search through set V",
         "V is every gray level close to pixel p. Breadth-first search finds the shortest path. m-adjacency allows "
         "a diagonal only when both shared neighbours are outside V."),
]

CATEGORIES = list(dict.fromkeys(t.category for t in TOOLS))
