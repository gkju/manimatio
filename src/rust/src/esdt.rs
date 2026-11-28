//! Extended signed distance transform of raster coverage.
//! Distances are in pixels, negative inside and positive outside.
//! Coverage stays floating-point; colors never cross this interface.

// Subpixel offsets from each pixel toward the nearest point of the shape; zero where coverage
// is full. color_sources follows them from transparent pixels back to the outline.
pub struct OuterOffsets {
    pub xo: Vec<f32>,
    pub yo: Vec<f32>,
}

pub fn signed_distances(width: usize, height: usize, data: &[f32], sdf: &mut [f32]) -> OuterOffsets {
    let np = width * height;
    let mut xo = vec![0.0; np];
    let mut yo = vec![0.0; np];
    let mut xi = vec![0.0; np];
    let mut yi = vec![0.0; np];

    let mut outer: Vec<bool> = data.iter().map(|&a| a == 0.0).collect();
    let mut inner: Vec<bool> = data.iter().map(|&a| a >= 1.0).collect();

    let get_data = |x: isize, y: isize| -> f32 {
        if x >= 0 && (x as usize) < width && y >= 0 && (y as usize) < height {
            data[y as usize * width + x as usize]
        } else {
            0.0
        }
    };

    let is_solid = |v: f32| v <= 0.0 || v >= 1.0;
    let is_black = |v: f32| v <= 0.0;
    let is_white = |v: f32| v >= 1.0;

    for y in 0..(height as isize) {
        for x in 0..(width as isize) {
            let c = get_data(x, y);
            let j = (y as usize) * width + (x as usize);

            if !is_solid(c) {
                let dc = c - 0.5;
                let l = get_data(x - 1, y); let r = get_data(x + 1, y);
                let t = get_data(x, y - 1); let b = get_data(x, y + 1);
                let tl = get_data(x - 1, y - 1); let tr = get_data(x + 1, y - 1);
                let bl = get_data(x - 1, y + 1); let br = get_data(x + 1, y + 1);

                let ll = (tl + l * 2.0 + bl) / 4.0;
                let rr = (tr + r * 2.0 + br) / 4.0;
                let tt = (tl + t * 2.0 + tr) / 4.0;
                let bb = (bl + b * 2.0 + br) / 4.0;

                let min = [l, r, t, b, tl, tr, bl, br].into_iter().fold(f32::INFINITY, |a, b| a.min(b));
                let max = [l, r, t, b, tl, tr, bl, br].into_iter().fold(f32::NEG_INFINITY, |a, b| a.max(b));

                if min > 0.0 {
                    inner[j] = true;
                    continue;
                }
                if max < 1.0 {
                    outer[j] = true;
                    continue;
                }

                let mut dx = rr - ll;
                let mut dy = bb - tt;
                let dist_sq = dx * dx + dy * dy;
                
                if dist_sq > 0.0 {
                    let dl = 1.0 / dist_sq.sqrt();
                    dx *= dl; dy *= dl;
                } else {
                    dx = 0.0; dy = 0.0;
                }

                xo[j] = -dc * dx;
                yo[j] = -dc * dy;
            } else if is_white(c) {
                let l = get_data(x - 1, y); let r = get_data(x + 1, y);
                let t = get_data(x, y - 1); let b = get_data(x, y + 1);

                if is_black(l) && x > 0 {
                    xo[j - 1] = 0.4999;
                    outer[j - 1] = false; inner[j - 1] = false;
                }
                if is_black(r) && (x as usize) + 1 < width {
                    xo[j + 1] = -0.4999;
                    outer[j + 1] = false; inner[j + 1] = false;
                }
                if is_black(t) && y > 0 {
                    yo[j - width] = 0.4999;
                    outer[j - width] = false; inner[j - width] = false;
                }
                if is_black(b) && (y as usize) + 1 < height {
                    yo[j + width] = -0.4999;
                    outer[j + width] = false; inner[j + width] = false;
                }
            }
        }
    }

    for y in 0..(height as isize) {
        for x in 0..(width as isize) {
            let j = (y as usize) * width + (x as usize);
            let nx = xo[j]; let ny = yo[j];
            if nx == 0.0 && ny == 0.0 { continue; }

            let nn = (nx * nx + ny * ny).sqrt();
            let sx = if (nx / nn).abs() - 0.5 > 0.0 { if nx > 0.0 { 1 } else { -1 } } else { 0 };
            let sy = if (ny / nn).abs() - 0.5 > 0.0 { if ny > 0.0 { 1 } else { -1 } } else { 0 };

            let c = get_data(x, y);
            let d = get_data(x + sx, y + sy);
            let s = if d > c { 1.0 } else if d < c { -1.0 } else { 0.0 };

            let dlo = (nn + 0.4999 * s) / nn;
            let dli = (nn - 0.4999 * s) / nn;

            xo[j] = nx * dlo; yo[j] = ny * dlo;
            xi[j] = nx * dli; yi[j] = ny * dli;
        }
    }

    let mut scratch = Esdt1dScratch::new(width.max(height));
    esdt(&mut outer, &mut xo, &mut yo, width, height, &mut scratch);
    esdt(&mut inner, &mut xi, &mut yi, width, height, &mut scratch);

    for i in 0..np {
        let outer_d = ((xo[i] * xo[i] + yo[i] * yo[i]).sqrt() - 0.5).max(0.0);
        let inner_d = ((xi[i] * xi[i] + yi[i] * yi[i]).sqrt() - 0.5).max(0.0);
        sdf[i] = if outer_d >= inner_d { outer_d } else { -inner_d };
    }

    OuterOffsets { xo, yo }
}

// Each line writes every entry before reading it, so one scratch serves all lines of both passes.
struct Esdt1dScratch {
    f: Vec<f32>,
    z: Vec<f32>,     // length + 1
    b: Vec<f32>,
    t: Vec<f32>,
    v: Vec<usize>,
}

impl Esdt1dScratch {
    fn new(max_len: usize) -> Self {
        Self {
            f: vec![0.0; max_len],
            z: vec![0.0; max_len + 1],
            b: vec![0.0; max_len],
            t: vec![0.0; max_len],
            v: vec![0; max_len],
        }
    }
}

fn esdt(
    mask: &mut [bool],
    xs: &mut [f32],
    ys: &mut [f32],
    w: usize,
    h: usize,
    scratch: &mut Esdt1dScratch,
) {
    for x in 0..w {
        esdt1d(mask, ys, xs, x, w, h, scratch);
    }
    for y in 0..h {
        esdt1d(mask, xs, ys, y * w, 1, w, scratch);
    }
}

fn esdt1d(
    mask: &mut [bool],
    xs: &mut [f32],
    ys: &mut [f32],
    offset: usize,
    stride: usize,
    length: usize,
    scratch: &mut Esdt1dScratch,
) {
    let inf = 1e10_f32;

    // Reuse only the prefix we need for this line
    let (f, z, b, t, v) = (
        &mut scratch.f[..length],
        &mut scratch.z[..(length + 1)],
        &mut scratch.b[..length],
        &mut scratch.t[..length],
        &mut scratch.v[..length],
    );

    v[0] = 0;
    b[0] = xs[offset];
    t[0] = ys[offset];
    z[0] = -inf;
    z[1] = inf;
    f[0] = if mask[offset] { inf } else { ys[offset] * ys[offset] };

    let mut k = 0usize;
    for q in 1..length {
        let o = offset + q * stride;
        let dx = xs[o];
        let dy = ys[o];
        let fq = if mask[o] { inf } else { dy * dy };

        f[q] = fq;
        t[q] = dy;

        let qs = (q as f32) + dx;
        let q2 = qs * qs;
        b[q] = qs;

        let mut s;
        loop {
            let r = v[k];
            let rs = b[r];
            let r2 = rs * rs;
            s = (fq - f[r] + q2 - r2) / (qs - rs) / 2.0;
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break;
            }
        }

        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = inf;
    }

    k = 0;
    for q in 0..length {
        while z[k + 1] < (q as f32) {
            k += 1;
        }

        let r = v[k];
        let rs = b[r];
        let dy = t[r];
        let rq = rs - (q as f32);

        let o = offset + q * stride;
        xs[o] = rq;
        ys[o] = dy;

        if r != q {
            mask[o] = false;
        }
    }
}

// Partly transparent pixels keep their own color. Fully transparent pixels
// take their color from a pixel near the outline.
pub fn color_sources(
    width: usize,
    height: usize,
    alpha: &[f32],
    offsets: &OuterOffsets,
    sources: &mut [usize],
) {
    let mut seeds: Vec<usize> = alpha
        .iter()
        .enumerate()
        .map(|(i, &coverage)| if coverage > 0.0 { i } else { usize::MAX })
        .collect();
    // A rounded outline coordinate can land on a transparent pixel. Give it a
    // covered neighbor to sample when the image has any color.
    for row in 0..height {
        fill_seed_line(&mut seeds, row * width, 1, width);
    }
    for column in 0..width {
        fill_seed_line(&mut seeds, column, width, height);
    }
    for row in 0..height {
        for column in 0..width {
            let i = row * width + column;
            sources[i] = if alpha[i] > 0.0 {
                i
            } else {
                let x = (column as f32 + offsets.xo[i])
                    .round()
                    .clamp(0.0, (width - 1) as f32) as usize;
                let y = (row as f32 + offsets.yo[i])
                    .round()
                    .clamp(0.0, (height - 1) as f32) as usize;
                seeds[y * width + x]
            };
        }
    }
}

fn fill_seed_line(seeds: &mut [usize], offset: usize, stride: usize, length: usize) {
    let mut previous = None;
    for position in 0..length {
        let source = seeds[offset + position * stride];
        if source == usize::MAX {
            continue;
        }
        if let Some(left) = previous {
            let left_source = seeds[offset + left * stride];
            for gap in left + 1..position {
                seeds[offset + gap * stride] = if gap - left <= position - gap {
                    left_source
                } else {
                    source
                };
            }
        } else {
            for gap in 0..position {
                seeds[offset + gap * stride] = source;
            }
        }
        previous = Some(position);
    }
    if let Some(last) = previous {
        let source = seeds[offset + last * stride];
        for gap in last + 1..length {
            seeds[offset + gap * stride] = source;
        }
    }
}
