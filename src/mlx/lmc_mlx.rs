//! MLX side of the landmark distance-correlation term, see
//! [`crate::utils::lmc`]. Same stages as `training::lmc_gpu`:
//!
//! 1. when the landmarks change, rank the data distance of every point to them
//! 2. RMS radius and correlation statistics over the sampled rows
//! 3. one displacement per point, added to the positions after the update
//!
//! The statistics are summed as offsets from fixed centres on a map scaled to
//! unit radius, as there is no `f64` on the device. Data and targets are
//! stored in tiles of one threadgroup, contiguous over the threads.

use crate::errors::ManifoldsError;
use crate::mlx::ffi::*;
use crate::mlx::tsne_optimiser_mlx::{
    launch_groups, n_groups, spec, REDUCE_HEADER, TSNE_MLX_THREADGROUP,
};
use crate::utils::lmc::{DeviceLabels, LmcState, LMC_SOFTENING, LMC_STEP_CAP};
use crate::utils::traits::*;

////////////////////
// Kernel sources //
////////////////////

/// Rank the data distance of every row to every landmark.
///
/// Euclidean distances are summed from coordinate differences, so nothing
/// cancels between near duplicates. Eight landmarks at a time, so a row's data
/// is read an eighth as often.
///
/// Template int: `COSINE` (0 or 1). `ru = [rows, l, d, n_bins]`, `rf = [lo,
/// inv_width]`.
const RANK_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint l = ru[1];
    uint d = ru[2];
    uint n_bins = ru[3];
    if (i >= ru[0]) return;
    uint data0 = (i - t) * d + t;
    uint target0 = (i - t) * l + t;
    for (uint j0 = 0; j0 < l; j0 += 8) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = 0; k < d; k++) {
            float a = data[data0 + k * tpg];
            for (uint c = 0; c < 8; c++) {
                float b = lm_data[min(j0 + c, l - 1) * d + k];
                acc[c] += COSINE ? a * b : (a - b) * (a - b);
            }
        }
        for (uint c = 0; c < min(8u, l - j0); c++) {
            float dist = COSINE ? max(1.0f - acc[c], 0.0f) : sqrt(acc[c]);
            float u = clamp((dist - rf[0]) * rf[1], 0.0f, (float)n_bins);
            uint bin = min((uint)u, n_bins - 1);
            float r0 = ranks[bin];
            target[target0 + (j0 + c) * tpg] = r0 + (u - (float)bin) * (ranks[bin + 1] - r0);
        }
    }
"#;

/// Copy the ranks of the sampled rows into tiles of their own, so the
/// statistics read them contiguously.
///
/// `lu = [n, l, n_stat, n_parts]`.
const SAMPLE_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    if (i >= lu[2]) return;
    uint l = lu[1];
    uint row = stat_rows[i];
    uint from = row / tpg * tpg * l + row % tpg;
    uint to = (i - t) * l + t;
    for (uint j = 0; j < l; j++) stat_target[to + j * tpg] = target[from + j * tpg];
"#;

/// Positions of every thread and helpers all reducing kernels share.
const THREAD_SOURCE: &str = r#"
    uint i = thread_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint tpg = threads_per_threadgroup.x;
    uint grp = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint nsg = simdgroups_per_threadgroup;
    threadgroup float sh[32];
"#;

/// Collect the landmark positions, and sum `x`, `y` and `x^2 + y^2` over the
/// sampled rows into one partial per threadgroup.
///
/// `lu = [n, l, n_stat, n_parts]`.
const MOMENTS_SOURCE: &str = r#"
    if (i < lu[1]) {
        uint row = lm_rows[i];
        lm_pos[2 * i] = pos[2 * row];
        lm_pos[2 * i + 1] = pos[2 * row + 1];
    }
    float x = 0.0f;
    float y = 0.0f;
    if (i < lu[2]) {
        uint row = stat_rows[i];
        x = pos[2 * row];
        y = pos[2 * row + 1];
    }
    float sx = tg_sum(x, sh, sg, lane, nsg);
    float sy = tg_sum(y, sh, sg, lane, nsg);
    float sq = tg_sum(x * x + y * y, sh, sg, lane, nsg);
    if (t == 0) {
        moments[3 * grp] = sx;
        moments[3 * grp + 1] = sy;
        moments[3 * grp + 2] = sq;
    }
"#;

/// Squared RMS radius `r_sq` from the partials of [`MOMENTS_SOURCE`].
///
/// `lu = [n, l, n_stat, n_parts]`.
const RADIUS_SOURCE: &str = r#"
    float n_stat = (float)lu[2];
    float ax = 0.0f;
    float ay = 0.0f;
    float aq = 0.0f;
    for (uint p = t; p < lu[3]; p += tpg) {
        ax += moments[3 * p];
        ay += moments[3 * p + 1];
        aq += moments[3 * p + 2];
    }
    float mx = tg_sum(ax, sh, sg, lane, nsg) / n_stat;
    float my = tg_sum(ay, sh, sg, lane, nsg) / n_stat;
    float r_sq = tg_sum(aq, sh, sg, lane, nsg) / n_stat - mx * mx - my * my;
"#;

/// Sum `a`, `b`, `a^2`, `b^2` and `ab` over the sampled rows and all landmarks
/// into one partial per threadgroup, with `a = A / sqrt(radius) - 1` and
/// `b = B - 0.5` in place of `A` and `B`. Follows [`RADIUS_SOURCE`].
///
/// `lu = [n, l, n_stat, n_parts]`, `lf = [soft, cap]`.
const SUMS_SOURCE: &str = r#"
    float s[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (i < lu[2] && r_sq > 0.0f) {
        uint l = lu[1];
        uint row = stat_rows[i];
        float x = pos[2 * row];
        float y = pos[2 * row + 1];
        uint target0 = (i - t) * l + t;
        for (uint j = 0; j < l; j++) {
            float dx = x - lm_pos[2 * j];
            float dy = y - lm_pos[2 * j + 1];
            float a = sqrt(sqrt((dx * dx + dy * dy) / r_sq + lf[0])) - 1.0f;
            float b = target[target0 + j * tpg] - 0.5f;
            s[0] += a;
            s[1] += b;
            s[2] += a * a;
            s[3] += b * b;
            s[4] += a * b;
        }
    }
    for (uint c = 0; c < 5; c++) {
        float v = tg_sum(s[c], sh, sg, lane, nsg);
        if (t == 0) sums[5 * grp + c] = v;
    }
"#;

/// Turn the partials into the constants of the epoch, in one threadgroup:
/// `[mean_a, mean_b, 1 / (sd_a sd_b), r / sd_a^2, softening^2, radius^2,
/// longest displacement, r]`. If the correlation is undefined all are zero bar
/// the softening, which gives zero displacements. Follows [`RADIUS_SOURCE`].
///
/// `lu = [n, l, n_stat, n_parts]`, `lf = [soft, cap]`.
const CONSTS_SOURCE: &str = r#"
    float pairs = n_stat * (float)lu[1];
    float m[5];
    for (uint c = 0; c < 5; c++) {
        float acc = 0.0f;
        for (uint p = t; p < lu[3]; p += tpg) acc += sums[5 * p + c];
        m[c] = tg_sum(acc, sh, sg, lane, nsg) / pairs;
    }
    if (t == 0) {
        float var_a = m[2] - m[0] * m[0];
        float var_b = m[3] - m[1] * m[1];
        if (r_sq > 0.0f && var_a > 0.0f && var_b > 0.0f) {
            float radius = sqrt(r_sq);
            // A = scale * (a + 1)
            float scale = sqrt(radius);
            float inv_sd = 1.0f / (sqrt(var_a) * sqrt(var_b));
            float corr = (m[4] - m[0] * m[1]) * inv_sd;
            consts[0] = scale * (m[0] + 1.0f);
            consts[1] = m[1] + 0.5f;
            consts[2] = inv_sd / scale;
            consts[3] = corr / (radius * var_a);
            consts[4] = lf[0] * r_sq;
            consts[5] = r_sq;
            consts[6] = lf[1] * radius;
            consts[7] = corr;
        } else {
            for (uint c = 0; c < 8; c++) consts[c] = c == 4 ? 1.0f : 0.0f;
        }
    }
"#;

/// Move every point along the gradient of the correlation, read at the
/// positions before the optimiser's update and added to the ones after it.
///
/// The optimiser's partials of the new positions are passed on up to date:
/// position sums get what was added, extents are written anew.
///
/// Template int: `EXTENT` (0 or 1), extents rather than sums. `lu = [n, l,
/// n_stat, n_parts]`, `lw = [weight]`.
const DISPLACE_SOURCE: &str = r#"
    float sx = 0.0f;
    float sy = 0.0f;
    float lo = INFINITY;
    float hi = -INFINITY;
    if (i < lu[0]) {
        uint l = lu[1];
        float x = pos[2 * i];
        float y = pos[2 * i + 1];
        float mean_a = consts[0];
        float mean_b = consts[1];
        float inv_ab = consts[2];
        float r_aa = consts[3];
        float soft_sq = consts[4];
        float cap = consts[6];
        uint target0 = (i - t) * l + t;
        float gx = 0.0f;
        float gy = 0.0f;
        for (uint j = 0; j < l; j++) {
            float dx = x - lm_pos[2 * j];
            float dy = y - lm_pos[2 * j + 1];
            float dist = sqrt(dx * dx + dy * dy + soft_sq);
            float a = sqrt(dist);
            float b = target[target0 + j * tpg];
            float coef = ((b - mean_b) * inv_ab - (a - mean_a) * r_aa) / (a * dist);
            gx += coef * dx;
            gy += coef * dy;
        }
        // minus the gradient, whose factor is -1 / (2 l)
        float scale = lw[0] * consts[5] * 0.5f / (float)l;
        sx = scale * gx;
        sy = scale * gy;
        float norm = sqrt(sx * sx + sy * sy);
        if (norm > cap) {
            sx *= cap / norm;
            sy *= cap / norm;
        }
        float nx = pos_new[2 * i] + sx;
        float ny = pos_new[2 * i + 1] + sy;
        pos_out[2 * i] = nx;
        pos_out[2 * i + 1] = ny;
        lo = min(nx, ny);
        hi = max(nx, ny);
    }
    if (EXTENT) {
        float el = -tg_max(-lo, sh, sg, lane, nsg);
        float eh = tg_max(hi, sh, sg, lane, nsg);
        if (t == 0) {
            partial_out[2 * grp] = el;
            partial_out[2 * grp + 1] = eh;
        }
    } else {
        float tx = tg_sum(sx, sh, sg, lane, nsg);
        float ty = tg_sum(sy, sh, sg, lane, nsg);
        if (t == 0) {
            partial_out[2 * grp] = partial[2 * grp] + tx;
            partial_out[2 * grp + 1] = partial[2 * grp + 1] + ty;
        }
    }
"#;

/////////////
// Kernels //
/////////////

/// The compiled kernels.
struct Kernels {
    /// [`RANK_SOURCE`]
    rank: MetalKernel,
    /// [`SAMPLE_SOURCE`]
    sample: MetalKernel,
    /// [`MOMENTS_SOURCE`]
    moments: MetalKernel,
    /// [`SUMS_SOURCE`]
    sums: MetalKernel,
    /// [`CONSTS_SOURCE`]
    consts: MetalKernel,
    /// [`DISPLACE_SOURCE`]
    displace: MetalKernel,
}

impl Kernels {
    /// Register every kernel. MLX compiles each on first use.
    ///
    /// ### Returns
    ///
    /// The kernel set
    fn new() -> Self {
        let reducing = |name: &str, inputs: &[&str], outputs: &[&str], parts: &[&str]| {
            let source = format!("{THREAD_SOURCE}{}", parts.concat());
            MetalKernel::new(name, inputs, outputs, REDUCE_HEADER, &source)
        };
        Self {
            rank: MetalKernel::new(
                "manifolds_lmc_rank",
                &["data", "lm_data", "ranks", "ru", "rf"],
                &["target"],
                "",
                RANK_SOURCE,
            ),
            sample: MetalKernel::new(
                "manifolds_lmc_sample",
                &["target", "stat_rows", "lu"],
                &["stat_target"],
                "",
                SAMPLE_SOURCE,
            ),
            moments: reducing(
                "manifolds_lmc_moments",
                &["pos", "stat_rows", "lm_rows", "lu"],
                &["lm_pos", "moments"],
                &[MOMENTS_SOURCE],
            ),
            sums: reducing(
                "manifolds_lmc_sums",
                &[
                    "pos",
                    "stat_rows",
                    "target",
                    "lm_pos",
                    "moments",
                    "lu",
                    "lf",
                ],
                &["sums"],
                &[RADIUS_SOURCE, SUMS_SOURCE],
            ),
            consts: reducing(
                "manifolds_lmc_consts",
                &["moments", "sums", "lu", "lf"],
                &["consts"],
                &[RADIUS_SOURCE, CONSTS_SOURCE],
            ),
            displace: reducing(
                "manifolds_lmc_displace",
                &[
                    "pos", "pos_new", "target", "lm_pos", "consts", "partial", "lu", "lw",
                ],
                &["pos_out", "partial_out"],
                &[DISPLACE_SOURCE],
            ),
        }
    }
}

///////////
// State //
///////////

/// A draw of landmarks.
struct Drawn {
    /// Device label of each landmark `[l]`
    rows: Array,
    /// Ranks of all points in tiles, `[tile][landmark][thread]`
    target: Array,
    /// Ranks of the sampled rows, in tiles of their own
    stat_target: Array,
}

/// MLX state of the distance-correlation term.
pub(crate) struct LmcMlx {
    /// The kernel set
    k: Kernels,
    /// Data in tiles, `[tile][feature][thread]`
    data: Array,
    /// Landmarks and what depends on them, or `None` before the first draw
    drawn: Option<Drawn>,
    /// Device label of each sampled row `[n_stat]`
    stat_rows: Array,
    /// Rank at the bin edges
    ranks: Array,
    /// Constants of the last epoch, see [`CONSTS_SOURCE`]
    consts: Option<Array>,
    /// `[n, l, n_stat, n_parts]`
    lu: Array,
    /// `[soft, cap]`, relative to the squared radius and to the radius
    lf: Array,
    /// Labels of the points on the device
    labels: DeviceLabels,
    /// Number of points
    n: usize,
    /// Number of sampled rows
    n_stat: usize,
    /// Number of landmarks
    l: usize,
}

impl LmcMlx {
    /// Copy the data and register the kernels.
    ///
    /// ### Params
    ///
    /// * `state` - Host state of the term
    /// * `order` - Permutation `order[device] = input` of the points on the
    ///   device, or `None` if they are in input order
    ///
    /// ### Returns
    ///
    /// The device state. Call [`LmcMlx::refresh`] before the first epoch.
    pub(crate) fn new<T: ManifoldsFloat>(state: &LmcState<T>, order: Option<&[usize]>) -> Self {
        let (n, d, l) = (state.data.nrows(), state.data.ncols(), state.n_landmarks());
        let row = |i: usize| order.map_or(i, |o| o[i]);
        let tiles = state.tiles::<f32>(n, row, TSNE_MLX_THREADGROUP);
        let n_stat = state.stat_rows.len();
        let labels = DeviceLabels::new(order);
        let n_parts = n_groups(n_stat.max(l));
        Self {
            k: Kernels::new(),
            data: Array::from_f32(&tiles, &[(tiles.len() / d) as i32, d as i32]),
            drawn: None,
            stat_rows: Array::from_u32(&labels.of(&state.stat_rows), &[n_stat as i32]),
            ranks: Array::from_f32(&state.table.ranks, &[state.table.ranks.len() as i32]),
            consts: None,
            lu: Array::from_u32(&[n as u32, l as u32, n_stat as u32, n_parts as u32], &[4]),
            lf: Array::from_f32(
                &[(LMC_SOFTENING * LMC_SOFTENING) as f32, LMC_STEP_CAP as f32],
                &[2],
            ),
            labels,
            n,
            n_stat,
            l,
        }
    }

    /// Rank the data distance of every point to the host's current landmarks.
    ///
    /// Does nothing before the first draw.
    ///
    /// ### Params
    ///
    /// * `state` - Host state of the term
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// `Ok(())` once queued, or `MlxError`.
    pub(crate) fn refresh<T: ManifoldsFloat>(
        &mut self,
        state: &LmcState<T>,
        s: &Stream,
    ) -> Result<(), ManifoldsError> {
        if state.landmarks.is_empty() {
            return Ok(());
        }
        let (n, l, d) = (self.n, self.l, state.data.ncols());
        let lm_data = Array::from_f32(&state.landmark_data::<f32>(), &[l as i32, d as i32]);
        let n_bins = state.table.ranks.len() - 1;
        let ru = Array::from_u32(&[n as u32, l as u32, d as u32, n_bins as u32], &[4]);
        let rf = Array::from_f32(&[state.table.lo, state.table.inv_width], &[2]);
        let (g, tg) = launch_groups(n);
        let target = self
            .k
            .rank
            .apply(
                &[&self.data, &lm_data, &self.ranks, &ru, &rf],
                &[spec(&[g[0], l as i32], MLX_FLOAT32)],
                g,
                tg,
                &[("COSINE", state.cosine as i32)],
                s,
            )?
            .pop()
            .expect("rank has one output");
        let (g, tg) = launch_groups(self.n_stat);
        let stat_target = self
            .k
            .sample
            .apply(
                &[&target, &self.stat_rows, &self.lu],
                &[spec(&[g[0], l as i32], MLX_FLOAT32)],
                g,
                tg,
                &[],
                s,
            )?
            .pop()
            .expect("sample has one output");
        self.drawn = Some(Drawn {
            rows: Array::from_u32(&self.labels.of(&state.landmarks), &[l as i32]),
            target,
            stat_target,
        });
        Ok(())
    }

    /// Queue the statistics and the displacement of one epoch.
    ///
    /// ### Params
    ///
    /// * `pos` - Positions before the optimiser's update `[n, 2]`
    /// * `pos_new` - Positions after it `[n, 2]`
    /// * `partial` - Partials of `pos_new` per threadgroup `[2 * n_groups]`
    /// * `extent` - `partial` holds extents rather than sums, see
    ///   [`DISPLACE_SOURCE`]
    /// * `weight` - Weight of the term this epoch
    /// * `s` - Stream to run on
    ///
    /// ### Returns
    ///
    /// The (lazy) moved positions and their partials.
    pub(crate) fn step(
        &mut self,
        pos: &Array,
        pos_new: &Array,
        partial: &Array,
        extent: bool,
        weight: f64,
        s: &Stream,
    ) -> Result<(Array, Array), ManifoldsError> {
        let (n, l, n_stat) = (self.n, self.l, self.n_stat);
        let n_parts = n_groups(n_stat.max(l)) as i32;
        let (g, tg) = launch_groups(n_stat.max(l));
        let drawn = self
            .drawn
            .as_ref()
            .expect("the first active epoch draws landmarks");
        let mut out = self
            .k
            .moments
            .apply(
                &[pos, &self.stat_rows, &drawn.rows, &self.lu],
                &[
                    spec(&[l as i32, 2], MLX_FLOAT32),
                    spec(&[3 * n_parts], MLX_FLOAT32),
                ],
                g,
                tg,
                &[],
                s,
            )?
            .into_iter();
        let lm_pos = out.next().expect("moments has two outputs");
        let moments = out.next().expect("moments has two outputs");
        let sums = self
            .k
            .sums
            .apply(
                &[
                    pos,
                    &self.stat_rows,
                    &drawn.stat_target,
                    &lm_pos,
                    &moments,
                    &self.lu,
                    &self.lf,
                ],
                &[spec(&[5 * n_parts], MLX_FLOAT32)],
                g,
                tg,
                &[],
                s,
            )?
            .pop()
            .expect("sums has one output");
        let (g1, tg1) = launch_groups(1);
        let consts = self
            .k
            .consts
            .apply(
                &[&moments, &sums, &self.lu, &self.lf],
                &[spec(&[8], MLX_FLOAT32)],
                g1,
                tg1,
                &[],
                s,
            )?
            .pop()
            .expect("consts has one output");

        let (g, tg) = launch_groups(n);
        let mut out = self
            .k
            .displace
            .apply(
                &[
                    pos,
                    pos_new,
                    &drawn.target,
                    &lm_pos,
                    &consts,
                    partial,
                    &self.lu,
                    &Array::from_f32(&[weight as f32], &[1]),
                ],
                &[
                    spec(&[n as i32, 2], MLX_FLOAT32),
                    spec(&[2 * n_groups(n) as i32], MLX_FLOAT32),
                ],
                g,
                tg,
                &[("EXTENT", extent as i32)],
                s,
            )?
            .into_iter();
        self.consts = Some(consts);
        let moved = out.next().expect("displace has two outputs");
        let partial = out.next().expect("displace has two outputs");
        Ok((moved, partial))
    }

    /// Read the correlation and the RMS radius of the last epoch back.
    ///
    /// ### Returns
    ///
    /// `(correlation, radius)`, zeros before the first epoch.
    pub(crate) fn read_stats(&self) -> Result<(f64, f64), ManifoldsError> {
        let Some(consts) = &self.consts else {
            return Ok((0.0, 0.0));
        };
        eval_all(&[consts], false)?;
        let v = consts.as_f32()?;
        Ok((v[7] as f64, (v[5] as f64).sqrt()))
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::lmc::LmcParams;
    use faer::Mat;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    /// Target, constants and displacements against the CPU term.
    fn check_against_cpu(metric: &str, moved: bool) {
        let what = format!("{metric}, moved {moved}");
        let (n, d) = (3_000, 7);
        let mut rng = StdRng::seed_from_u64(5);
        let mut data = Mat::<f32>::from_fn(n, d, |_, k| {
            3.0 + rng.random_range(-1.0f32..1.0) / (k + 1) as f32
        });
        // an exact duplicate and a zero row
        for k in 0..d {
            data[(1, k)] = data[(0, k)];
            data[(2, k)] = 0.0;
        }
        let pos: Vec<[f64; 2]> = (0..n)
            .map(|_| [rng.random_range(-40.0..40.0), rng.random_range(-20.0..20.0)])
            .map(|p: [f64; 2]| p.map(|v| v as f32 as f64))
            .collect();
        let params = LmcParams::new(0.5f32, 1.0, 0.2, None, None);
        let new_state = || LmcState::new(params, data.as_ref(), metric, 3).unwrap();
        let mut cpu = new_state();
        let ep = cpu.begin_epoch(|i| pos[i], 0, 100, 1.0).unwrap();

        // 7 is coprime to n
        let order: Vec<usize> = (0..n).map(|i| if moved { i * 7 % n } else { i }).collect();
        let s = Stream::default_gpu();
        let mut state = new_state();
        let (weight, _) = state.next_epoch(0, 100, 1.0).unwrap();
        let mut dev = LmcMlx::new(&state, moved.then_some(order.as_slice()));
        dev.refresh(&state, &s).unwrap();
        let flat: Vec<f32> = order
            .iter()
            .flat_map(|&old| pos[old].map(|v| v as f32))
            .collect();
        let pos_in = Array::from_f32(&flat, &[n as i32, 2]);
        let zeros = Array::from_f32(&vec![0.0; 2 * n], &[n as i32, 2]);
        let groups = n_groups(n);
        // the extents start out stale
        let partial = Array::from_f32(&vec![1.0; 2 * groups], &[2 * groups as i32]);
        let (out, sums) = dev
            .step(&pos_in, &zeros, &partial, false, weight, &s)
            .unwrap();
        let (out_ext, ext) = dev
            .step(&pos_in, &zeros, &partial, true, weight, &s)
            .unwrap();
        let consts = dev.consts.as_ref().unwrap();
        eval_all(&[&out, &sums, &out_ext, &ext, consts], false).unwrap();

        let (l, w) = (dev.l, TSNE_MLX_THREADGROUP);
        let target = dev.drawn.as_ref().unwrap().target.as_f32().unwrap();
        for (i, &old) in order.iter().enumerate() {
            for j in 0..l {
                let a = target[i / w * w * l + j * w + i % w];
                let b = cpu.target[old * l + j];
                assert!((a - b).abs() < 1e-3, "{what}: rank {a} vs {b}");
            }
        }

        let want = [
            ep.mean_a,
            ep.mean_b,
            ep.inv_ab,
            ep.r_aa,
            ep.soft_sq,
            ep.radius * ep.radius,
            LMC_STEP_CAP * ep.radius,
            ep.corr,
        ];
        for (k, (&got, want)) in consts.as_f32().unwrap().iter().zip(want).enumerate() {
            // the correlation is near zero, and r / sd_a^2 with it
            let tol = if k == 3 || k == 7 {
                1e-5
            } else {
                1e-4 * want.abs()
            };
            assert!(
                (got as f64 - want).abs() < tol,
                "{what}: {k}: {got} vs {want}"
            );
        }

        let out = out.as_f32().unwrap();
        let (mut largest, mut total) = (0.0f64, [0.0f64; 2]);
        for (i, &old) in order.iter().enumerate() {
            let want = cpu.step(old, pos[old], &ep);
            for k in 0..2 {
                let got = out[2 * i + k] as f64;
                largest = largest.max(want[k].abs());
                total[k] += got;
                assert!(
                    (got - want[k]).abs() < 1e-4 * ep.radius,
                    "{what}: {got} vs {}",
                    want[k]
                );
            }
        }
        assert!(
            largest > 0.01 * ep.radius,
            "{what}: steps too small to test"
        );

        let sums = sums.as_f32().unwrap();
        for k in 0..2 {
            let got: f64 = (0..groups).map(|c| sums[2 * c + k] as f64 - 1.0).sum();
            assert!(
                (got - total[k]).abs() < 1e-2,
                "{what}: {got} vs {}",
                total[k]
            );
        }
        assert_eq!(out_ext.as_f32().unwrap(), out, "{what}");
        let ext = ext.as_f32().unwrap();
        for (c, part) in out.chunks(2 * w).enumerate() {
            let lo = part.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = part.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!([ext[2 * c], ext[2 * c + 1]], [lo, hi], "{what}: group {c}");
        }
    }

    #[test]
    fn test_lmc_mlx_matches_cpu() {
        for metric in ["euclidean", "cosine"] {
            for moved in [false, true] {
                check_against_cpu(metric, moved);
            }
        }
    }
}
