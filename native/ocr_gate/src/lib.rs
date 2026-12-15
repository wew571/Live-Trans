//! OCR kernels. All buffers are contiguous, borrowed for one call.
use std::slice;

#[unsafe(no_mangle)]
extern "C" fn ocr_gate_abi() -> u32 {
    1
}

// SAFETY contract for the Python wrapper: dimensions must describe the live
// arrays exactly. Output buffers must be writable and disjoint from inputs.
#[unsafe(no_mangle)]
unsafe extern "C" fn edge_mask(
    bgr: *const u8, output: *mut u8, width: usize, height: usize, threshold: u8,
) {
    // The wrapper handles images smaller than 2x2.
    let pixels = unsafe { slice::from_raw_parts(bgr, width * height * 3) };
    let mask = unsafe { slice::from_raw_parts_mut(output, (width - 1) * (height - 1)) };
    // Keep only two luma rows in cache. Use the same truncation as NumPy.
    let mut previous = vec![0u8; width];
    let mut current = vec![0u8; width];
    for (row, source) in pixels.chunks_exact(width * 3).enumerate() {
        for (gray, pixel) in current.iter_mut().zip(source.chunks_exact(3)) {
            let sum = pixel[0] as u16 + 2 * pixel[1] as u16 + pixel[2] as u16;
            *gray = (sum >> 2) as u8;
        }
        if row > 0 {
            let target = &mut mask[(row - 1) * (width - 1)..row * (width - 1)];
            for x in 0..width - 1 {
                let dx = previous[x].abs_diff(previous[x + 1]);
                let dy = previous[x].abs_diff(current[x]);
                target[x] = (dx.max(dy) >= threshold) as u8;
            }
        }
        std::mem::swap(&mut current, &mut previous);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn different(a: *const u8, b: *const u8, pixels: usize, threshold: u8) -> bool {
    let first = unsafe { slice::from_raw_parts(a, pixels * 3) };
    let second = unsafe { slice::from_raw_parts(b, pixels * 3) };
    let mut total = 0u64;
    for (left, right) in first.chunks(1024).zip(second.chunks(1024)) {
        if left == right {
            continue;
        }
        let mut peak = 0u8;
        let mut sum = 0u32;
        for (&x, &y) in left.iter().zip(right) {
            let delta = x.abs_diff(y);
            peak = peak.max(delta);
            sum += delta as u32;
        }
        if peak > threshold {
            return true;
        }
        total += sum as u64;
    }
    pixels >= 4 && total >= first.len() as u64
}

// Cross-shaped dilation matches _dilate1, including its clipping at borders.
fn matches(source: &[u8], reference: &[u8], width: usize, columns: &mut [u8]) -> (usize, usize) {
    let mut count = 0;
    let mut matched = 0;
    let mut expanded = vec![0; width];
    for (row, line) in source.chunks_exact(width).enumerate() {
        let start = row * width;
        let center = &reference[start..start + width];
        let above = &reference[start.saturating_sub(width)..][..width];
        let below_start = (start + width).min(reference.len() - width);
        let below = &reference[below_start..below_start + width];
        for x in 0..width {
            expanded[x] = ((above[x] | center[x] | below[x]) != 0) as u8;
        }
        for x in 1..width.saturating_sub(1) {
            expanded[x] |= ((center[x - 1] | center[x + 1]) != 0) as u8;
        }
        if width > 1 {
            expanded[0] |= (center[1] != 0) as u8;
            expanded[width - 1] |= (center[width - 2] != 0) as u8;
        }
        let mut row_count = 0u32;
        let mut row_hits = 0u32;
        for x in 0..width {
            let occupied = (line[x] != 0) as u8;
            columns[x] |= occupied;
            row_count += occupied as u32;
            row_hits += (occupied & expanded[x]) as u32;
        }
        count += row_count as usize;
        matched += row_hits as usize;
    }
    (matched, count)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn similarity(
    a: *const u8, b: *const u8, width: usize, height: usize, scores: *mut f64,
) {
    let first = unsafe { slice::from_raw_parts(a, width * height) };
    let second = unsafe { slice::from_raw_parts(b, width * height) };
    let scores = unsafe { slice::from_raw_parts_mut(scores, 2) };
    let mut left = vec![0; width];
    let mut right = vec![0; width];
    let (hits_a, n_a) = matches(first, second, width, &mut left);
    let (hits_b, n_b) = matches(second, first, width, &mut right);
    if n_a == 0 || n_b == 0 {
        scores.fill(0.0);
        return;
    }
    let mut intersection = 0;
    let mut union = 0;
    for (&x, &y) in left.iter().zip(&right) {
        intersection += (x & y) as usize;
        union += (x | y) as usize;
    }
    scores[0] = (hits_a as f64 / n_a as f64).min(hits_b as f64 / n_b as f64);
    scores[1] = intersection as f64 / union as f64;
}
