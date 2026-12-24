//! Morton (Z-order) linear quad-tree Barnes-Hut implementation for tSNE and
//! ForceAtlas2 fitting.
//!
//! The build quantises the embedding into per-axis 32-bit integer buckets,
//! interleaves them into 64-bit Morton codes, sorts a `(code, index)`
//! permutation, and emits the nodes depth-first, each with the index of the
//! first node after its subtree. A traversal is then one forward loop: step to
//! the next node to open a cell, jump to `next` to skip it. Nodes store only
//! what the traversal reads; raw coordinates are never stored. Points carry
//! unit mass (tSNE) or caller-supplied masses (FA2).

use num_traits::{Float, FromPrimitive};
use rayon::prelude::*;

/////////////
// Helpers //
/////////////

/// Node index that no tree reaches; passed as `skip` to skip nothing.
const SKIP_NONE: usize = usize::MAX;

/// Bits per axis in the Morton code. 32 bits is lossless for `f32` coords; for
/// `f64` quantisation only decides tree topology, never force arithmetic
/// (centres of mass are computed from actual coordinates).
const BITS: u32 = 32;

/// Minimum rayon chunk length, so small inputs stay on one thread.
const PAR_MIN_LEN: usize = 1024;

/// Squared distance at or below which a leaf counts as the query point itself
/// (or a point coincident with it) and contributes no force.
const MIN_DIST_SQ: f64 = 1e-12;

/// Squared factor from cell width to the FA2 opening size. Gephi opens a
/// region when `theta * d <= size`, with `size` twice the largest member
/// distance from the centre of mass; that is at most twice the cell diagonal,
/// `2 * sqrt(2) * width`. Using the bound means a cell holding the query point
/// can only be summarised for `theta > 2`, as in Gephi.
const FA2_SIZE_FACTOR_SQ: f64 = 8.0;

/// Points sharing one traversal in the all-points repulsion pass. Wider packets
/// amortise the node loads over more points but open more cells than each point
/// alone would need.
const PACKET_LANES: usize = 8;

/// Subtrees the build aims to hand out as parallel tasks. Fixed rather than
/// taken from the thread count, with enough of them to balance uneven sizes.
const BUILD_TASKS: usize = 128;

/// Largest window worth scanning linearly for the end of a quadrant; above it
/// a binary search touches fewer codes.
const LINEAR_SPLIT_LEN: usize = 32;

/// Spread the low 32 bits of `x` into the even bit positions (one zero gap
/// between each), the 2D Morton building block.
///
/// ### Params
///
/// * `x` - Value whose low 32 bits are spread; higher bits are ignored
///
/// ### Returns
///
/// `x` with its low 32 bits placed at even bit positions 0, 2, 4, ...
#[inline]
const fn part_1by1(mut x: u64) -> u64 {
    x &= 0x0000_0000_ffff_ffff;
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;

    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// Interleave two 32-bit axis buckets into a 64-bit Morton code, x varying
/// fastest (canonical Z-order).
///
/// ### Params
///
/// * `x` - Quantised X-axis bucket
/// * `y` - Quantised Y-axis bucket
///
/// ### Returns
///
/// 64-bit Morton (Z-order) code interleaving `x` and `y`
#[inline]
const fn encode(x: u32, y: u32) -> u64 {
    part_1by1(x as u64) | (part_1by1(y as u64) << 1)
}

/// Quantise one coordinate into its axis bucket.
///
/// A degenerate zero-width axis has `inv_scale == 0` and collapses every
/// point to bucket zero.
///
/// ### Params
///
/// * `v` - Coordinate to quantise
/// * `min` - Minimum coordinate value along this axis
/// * `inv_scale` - Reciprocal of the per-bucket width along this axis
///
/// ### Returns
///
/// Axis bucket index in `[0, u32::MAX]`
#[inline]
fn quantise<T: Float>(v: T, min: T, inv_scale: T) -> u32 {
    let bucket = ((v - min) * inv_scale).to_u64().unwrap_or(0);
    bucket.min(u32::MAX as u64) as u32
}

//////////
// Node //
//////////

/// A node in the flat quad-tree arena.
///
/// Nodes are stored in depth-first order, so the first child of an internal
/// node directly follows it and the next sibling sits at the child's `next`.
/// Only non-empty quadrants are emitted.
#[derive(Debug, Clone)]
pub struct Node<T> {
    /// Centre of mass (X)
    pub com_x: T,
    /// Centre of mass (Y)
    pub com_y: T,
    /// Total mass of the subtree; the point count under unit masses
    pub mass: T,
    /// Squared full cell width for the theta test; zero for leaves
    pub width_sq: T,
    /// Arena index of the first node after this node's subtree
    pub next: u32,
}

impl<T> Node<T> {
    /// Whether the node at arena index `i` is a leaf.
    ///
    /// ### Params
    ///
    /// * `i` - This node's own arena index
    ///
    /// ### Returns
    ///
    /// `true` if the subtree is the node alone
    #[inline(always)]
    pub fn is_leaf(&self, i: usize) -> bool {
        self.next as usize == i + 1
    }
}

/// What the emission reads; shared by all build tasks.
struct BuildInput<'a, T> {
    /// `(Morton code, point index)` in ascending order
    sorted: &'a [(u64, u32)],
    /// Interleaved point coordinates
    pos: &'a [T],
    /// Per-point masses, `None` for unit masses
    masses: Option<&'a [T]>,
    /// Deepest level that may split
    max_depth: u32,
    /// Squared cell width per level
    level_width_sq: [T; BITS as usize],
}

/// Nodes over one window, built by one task.
struct Subtree<T> {
    /// Nodes in depth-first order; `next` counts from the subtree's root
    nodes: Vec<Node<T>>,
    /// End of each leaf's window in `sorted`, in node order. Leaves cover the
    /// window without gaps, so each starts where the last one ended.
    leaf_ends: Vec<u32>,
}

/// One entry of the depth-first order above the parallel subtrees.
enum TopItem<T> {
    /// A split node
    Split {
        /// Squared cell width
        width_sq: T,
        /// Index of the first item after this node's subtree
        next: usize,
    },
    /// The subtree a task builds over this window
    Subtree(usize, usize),
}

impl<T: Float> BuildInput<'_, T> {
    /// Level at which a window splits into quadrants.
    ///
    /// ### Params
    ///
    /// * `start` - Window start in `sorted`
    /// * `end` - Window end, past `start`
    ///
    /// ### Returns
    ///
    /// The level, or `None` if the window is a leaf.
    #[inline]
    fn split_level(&self, start: usize, end: usize) -> Option<u32> {
        let xor = self.sorted[start].0 ^ self.sorted[end - 1].0;
        if xor == 0 {
            return None;
        }
        let level = (BITS - 1) - (63 - xor.leading_zeros()) / 2;
        (level < self.max_depth).then_some(level)
    }

    /// End of the quadrant that begins at `start`.
    ///
    /// ### Params
    ///
    /// * `start` - First slot of the quadrant
    /// * `end` - End of the window being split
    /// * `level` - Level of the split
    ///
    /// ### Returns
    ///
    /// The first slot past `start` in another quadrant, or `end`.
    #[inline]
    fn quadrant_end(&self, start: usize, end: usize, level: u32) -> usize {
        let shift = 2 * (BITS - 1 - level);
        let group = self.sorted[start].0 >> shift;
        let rest = &self.sorted[start..end];
        start
            + if rest.len() > LINEAR_SPLIT_LEN {
                rest.partition_point(|v| v.0 >> shift == group)
            } else {
                rest.iter()
                    .position(|v| v.0 >> shift != group)
                    .unwrap_or(rest.len())
            }
    }

    /// Mass and centre of mass of a leaf.
    ///
    /// ### Params
    ///
    /// * `start` - Window start in `sorted`
    /// * `end` - Window end, past `start`
    ///
    /// ### Returns
    ///
    /// `(mass, com_x, com_y)`
    #[inline]
    fn leaf_moments(&self, start: usize, end: usize) -> (T, T, T) {
        // offsets from the first point keep the centre of mass exact for
        // single-point and coincident leaves; `m x / m` does not round back to
        // `x`, and the self-exclusion test needs it to
        let anchor = self.sorted[start].1 as usize;
        let (ax, ay) = (self.pos[2 * anchor], self.pos[2 * anchor + 1]);
        let mut sum_m = T::zero();
        let mut sum_x = T::zero();
        let mut sum_y = T::zero();
        for &(_, i) in &self.sorted[start..end] {
            let i = i as usize;
            let m = self.masses.map_or(T::one(), |w| w[i]);
            sum_m = sum_m + m;
            sum_x = sum_x + m * (self.pos[2 * i] - ax);
            sum_y = sum_y + m * (self.pos[2 * i + 1] - ay);
        }
        let inv = sum_m.recip();
        (sum_m, ax + sum_x * inv, ay + sum_y * inv)
    }

    /// Emit the node over one window, then its subtree.
    ///
    /// Recursion depth is bounded by `BITS`, as every split consumes a level.
    ///
    /// ### Params
    ///
    /// * `start` - Window start in `sorted`
    /// * `end` - Window end, past `start`
    /// * `out` - Subtree, appended to
    ///
    /// ### Returns
    ///
    /// `(mass, com_x, com_y)` of the node
    fn emit(&self, start: usize, end: usize, out: &mut Subtree<T>) -> (T, T, T) {
        let at = out.nodes.len();
        let level = self.split_level(start, end);
        out.nodes.push(Node {
            com_x: T::zero(),
            com_y: T::zero(),
            mass: T::zero(),
            width_sq: level.map_or(T::zero(), |l| self.level_width_sq[l as usize]),
            next: 0,
        });

        let (mass, com_x, com_y) = if let Some(level) = level {
            let mut moments = Moments::zero();
            let mut child = start;
            while child < end {
                let child_end = self.quadrant_end(child, end, level);
                moments.add(self.emit(child, child_end, out));
                child = child_end;
            }
            moments.centre()
        } else {
            out.leaf_ends.push(end as u32);
            self.leaf_moments(start, end)
        };

        let next = out.nodes.len() as u32;
        let node = &mut out.nodes[at];
        node.next = next;
        (node.mass, node.com_x, node.com_y) = (mass, com_x, com_y);
        (mass, com_x, com_y)
    }

    /// Split the top of the tree until windows are small enough for one task.
    ///
    /// ### Params
    ///
    /// * `start` - Window start in `sorted`
    /// * `end` - Window end, past `start`
    /// * `grain` - Largest window left to a task
    /// * `items` - Depth-first order of the top, appended to
    fn plan_top(&self, start: usize, end: usize, grain: usize, items: &mut Vec<TopItem<T>>) {
        let level = match self.split_level(start, end) {
            Some(level) if end - start > grain => level,
            _ => {
                items.push(TopItem::Subtree(start, end));
                return;
            }
        };
        let at = items.len();
        items.push(TopItem::Split {
            width_sq: self.level_width_sq[level as usize],
            next: 0,
        });
        let mut child = start;
        while child < end {
            let child_end = self.quadrant_end(child, end, level);
            self.plan_top(child, child_end, grain, items);
            child = child_end;
        }
        let after = items.len();
        if let TopItem::Split { next, .. } = &mut items[at] {
            *next = after;
        }
    }
}

/// Running mass and first moments of a node's children.
struct Moments<T> {
    /// Sum of masses
    mass: T,
    /// Sum of mass times x
    x: T,
    /// Sum of mass times y
    y: T,
}

impl<T: Float> Moments<T> {
    /// The empty sum.
    fn zero() -> Self {
        Self {
            mass: T::zero(),
            x: T::zero(),
            y: T::zero(),
        }
    }

    /// Add one child.
    ///
    /// ### Params
    ///
    /// * `child` - `(mass, com_x, com_y)`
    #[inline]
    fn add(&mut self, (mass, com_x, com_y): (T, T, T)) {
        self.mass = self.mass + mass;
        self.x = self.x + com_x * mass;
        self.y = self.y + com_y * mass;
    }

    /// Mass and centre of mass of the children together.
    ///
    /// ### Returns
    ///
    /// `(mass, com_x, com_y)`
    #[inline]
    fn centre(&self) -> (T, T, T) {
        let inv = self.mass.recip();
        (self.mass, self.x * inv, self.y * inv)
    }
}

///////////////////
// BarnesHutTree //
///////////////////

/// Morton linear Barnes-Hut quad-tree for 2D repulsive force approximation.
///
/// Holds its build buffers across epochs: the epoch loop keeps one tree and
/// calls [`BarnesHutTree::rebuild`] each epoch, reusing allocations instead
/// of reallocating.
pub struct BarnesHutTree<T> {
    /// Flat arena of nodes in depth-first order
    pub nodes: Vec<Node<T>>,
    /// Build scratch: the subtrees built in parallel, before stitching
    subtrees: Vec<Subtree<T>>,
    /// The `(Morton code, point index)` permutation
    sorted: Vec<(u64, u32)>,
    /// Deepest level that may split; cells at this depth stay leaves even
    /// when they hold distinct points. `None` means uncapped.
    max_depth: Option<u32>,
    /// Point index to its leaf node. Only filled for capped trees, where a
    /// leaf can hold several distinct points.
    leaf_of: Vec<u32>,
    /// Scratch of the all-points pass: forces in Morton order
    packed: Vec<(T, T, T)>,
}

impl<T> BarnesHutTree<T>
where
    T: Float + FromPrimitive + Send + Sync,
{
    /// Create an empty tree. The epoch loop holds one of these and rebuilds
    /// it each epoch so the buffers persist.
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            subtrees: Vec::new(),
            sorted: Vec::new(),
            max_depth: None,
            leaf_of: Vec::new(),
            packed: Vec::new(),
        }
    }

    /// Create an empty tree whose depth is capped at `max_depth`, the
    /// qdtsne approximation: every point is snapped to its cell on a
    /// `2^max_depth` grid per axis for the purpose of the tree. Use the leaf
    /// approximation ([`BarnesHutTree::compute_leaf_forces`] and
    /// [`BarnesHutTree::point_force_from_leaf`]) for the forces; the plain
    /// traversal does not exclude the query point from a shared leaf.
    ///
    /// ### Params
    ///
    /// * `max_depth` - Maximum tree depth, clamped to `[1, 32]`
    ///
    /// ### Returns
    ///
    /// An empty depth-capped tree; call [`BarnesHutTree::rebuild`] to fill it.
    pub fn with_max_depth(max_depth: usize) -> Self {
        Self {
            max_depth: Some(max_depth.clamp(1, BITS as usize) as u32),
            ..Self::empty()
        }
    }

    /// Build a fresh unit-mass tree over `pos`. Convenience for one-shot
    /// callers; the epoch loop should hold one tree and call
    /// [`BarnesHutTree::rebuild`].
    ///
    /// ### Params
    ///
    /// * `pos` - Interleaved point coordinates `[x0, y0, x1, y1, ...]`
    ///
    /// ### Returns
    ///
    /// The built tree
    pub fn new(pos: &[T]) -> Self {
        let mut tree = Self::empty();
        tree.rebuild(pos, None);
        tree
    }

    /// Rebuild the tree over `pos` in place, reusing the retained buffers.
    ///
    /// ### Params
    ///
    /// * `pos` - Interleaved point coordinates `[x0, y0, x1, y1, ...]`
    /// * `masses` - Per-point positive masses, length `n`. `None` gives every
    ///   point unit mass, so node masses are point counts.
    ///
    /// ### Panics
    ///
    /// If `masses` does not have one entry per point.
    pub fn rebuild(&mut self, pos: &[T], masses: Option<&[T]>) {
        let n = pos.len() / 2;
        if let Some(w) = masses {
            assert_eq!(w.len(), n, "masses must have one entry per point");
        }

        self.sorted.clear();
        self.leaf_of.clear();

        if n == 0 {
            self.nodes.clear();
            return;
        }

        let (min_x, max_x, min_y, max_y) = pos
            .par_chunks_exact(2)
            .with_min_len(PAR_MIN_LEN)
            .fold(
                || {
                    (
                        T::infinity(),
                        T::neg_infinity(),
                        T::infinity(),
                        T::neg_infinity(),
                    )
                },
                |(min_x, max_x, min_y, max_y), p| {
                    (
                        min_x.min(p[0]),
                        max_x.max(p[0]),
                        min_y.min(p[1]),
                        max_y.max(p[1]),
                    )
                },
            )
            .reduce(
                || {
                    (
                        T::infinity(),
                        T::neg_infinity(),
                        T::infinity(),
                        T::neg_infinity(),
                    )
                },
                |a, b| (a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3)),
            );

        let extent_x = max_x - min_x;
        let extent_y = max_y - min_y;
        let scale = T::from_u64(1u64 << BITS).unwrap();
        let inv_scale_x = if extent_x > T::zero() {
            scale / extent_x
        } else {
            T::zero()
        };
        let inv_scale_y = if extent_y > T::zero() {
            scale / extent_y
        } else {
            T::zero()
        };

        let max_extent = extent_x.max(extent_y);
        let level_width_sq: [T; BITS as usize] = std::array::from_fn(|level| {
            let width = max_extent / T::from_u64(1u64 << level).unwrap();
            width * width
        });

        self.sorted.par_extend(
            pos.par_chunks_exact(2)
                .with_min_len(PAR_MIN_LEN)
                .enumerate()
                .map(|(i, p)| {
                    let code = encode(
                        quantise(p[0], min_x, inv_scale_x),
                        quantise(p[1], min_y, inv_scale_y),
                    );
                    (code, i as u32)
                }),
        );
        // the index breaks ties, so the order never depends on the thread count
        self.sorted.par_sort_unstable();

        let input = BuildInput {
            sorted: &self.sorted,
            pos,
            masses,
            max_depth: self.max_depth.unwrap_or(BITS),
            level_width_sq,
        };
        let mut items = Vec::new();
        input.plan_top(0, n, (n / BUILD_TASKS).max(PAR_MIN_LEN), &mut items);

        let windows: Vec<(usize, usize)> = items
            .iter()
            .filter_map(|item| match *item {
                TopItem::Subtree(start, end) => Some((start, end)),
                TopItem::Split { .. } => None,
            })
            .collect();
        self.subtrees.resize_with(windows.len(), || Subtree {
            nodes: Vec::new(),
            leaf_ends: Vec::new(),
        });
        self.subtrees
            .par_iter_mut()
            .zip(&windows)
            .with_max_len(1)
            .for_each(|(subtree, &(start, end))| {
                subtree.nodes.clear();
                subtree.leaf_ends.clear();
                input.emit(start, end, subtree);
            });

        // arena index of every item, and one past the last
        let mut first = Vec::with_capacity(items.len() + 1);
        let mut subtrees = self.subtrees.iter();
        let mut total = 0;
        for item in &items {
            first.push(total);
            total += match item {
                TopItem::Split { .. } => 1,
                TopItem::Subtree(..) => subtrees.next().expect("one per window").nodes.len(),
            };
        }
        first.push(total);

        // not cleared first: every entry is overwritten below
        self.nodes.resize(
            total,
            Node {
                com_x: T::zero(),
                com_y: T::zero(),
                mass: T::zero(),
                width_sq: T::zero(),
                next: 0,
            },
        );
        let mut rest = self.nodes.as_mut_slice();
        let mut targets = Vec::with_capacity(windows.len());
        for (item, bounds) in items.iter().zip(first.windows(2)) {
            let (slots, tail) = rest.split_at_mut(bounds[1] - bounds[0]);
            rest = tail;
            if let TopItem::Subtree(..) = item {
                targets.push((bounds[0] as u32, slots));
            }
        }
        targets
            .into_par_iter()
            .zip(&self.subtrees)
            .for_each(|((offset, slots), subtree)| {
                for (slot, node) in slots.iter_mut().zip(&subtree.nodes) {
                    *slot = node.clone();
                    slot.next += offset;
                }
            });

        // children come after their parent, so backwards is bottom-up
        for (item, &at) in items.iter().zip(&first).rev() {
            if let TopItem::Split { width_sq, next } = *item {
                let end = first[next];
                let mut moments = Moments::zero();
                let mut c = at + 1;
                while c < end {
                    let child = &self.nodes[c];
                    moments.add((child.mass, child.com_x, child.com_y));
                    c = child.next as usize;
                }
                let (mass, com_x, com_y) = moments.centre();
                self.nodes[at] = Node {
                    com_x,
                    com_y,
                    mass,
                    width_sq,
                    next: end as u32,
                };
            }
        }

        // sequential on purpose: scattered writes keyed by point index, O(n)
        // against the O(n log n) force pass
        if self.max_depth.is_some() {
            self.leaf_of.resize(n, 0);
            let leaf_ends = self.subtrees.iter().flat_map(|s| &s.leaf_ends);
            let leaves = (0..total).filter(|&i| self.nodes[i].is_leaf(i));
            let mut start = 0;
            for (leaf, &end) in leaves.zip(leaf_ends) {
                for &(_, i) in &self.sorted[start..end as usize] {
                    self.leaf_of[i as usize] = leaf as u32;
                }
                start = end as usize;
            }
        }
    }

    /// Compute repulsive forces on a point using Barnes-Hut approximation.
    ///
    /// A node is summarised by its centre of mass when it is a leaf or passes
    /// the theta opening criterion; otherwise its children are visited. For
    /// every point of the tree at once, use
    /// [`BarnesHutTree::compute_all_repulsive_forces`].
    ///
    /// ### Params
    ///
    /// * `p_x` - X coordinate of the query point
    /// * `p_y` - Y coordinate of the query point
    /// * `theta` - Barnes-Hut opening parameter (typically 0.5)
    ///
    /// ### Returns
    ///
    /// Tuple `(force_x, force_y, sum_q)` where `sum_q` is the sum of
    /// unnormalised Student-t affinities (for computing Z)
    pub fn compute_repulsive_force(&self, p_x: T, p_y: T, theta: T) -> (T, T, T) {
        let (fx, fy, z) = self.traverse_repulsive(&[p_x], &[p_y], theta * theta, SKIP_NONE);
        (fx[0], fy[0], z[0])
    }

    /// Repulsive forces on every point the tree was built from.
    ///
    /// Points are visited along the tree's Morton curve, so consecutive
    /// traversals touch nearly the same nodes, and in packets of
    /// `PACKET_LANES` that share one traversal. A cell is opened if any point
    /// of the packet needs it open, so forces are at least as finely resolved
    /// as from [`BarnesHutTree::compute_repulsive_force`]. The result does not
    /// depend on the number of threads.
    ///
    /// ### Params
    ///
    /// * `pos` - The coordinates the tree was built from
    /// * `theta` - Barnes-Hut opening parameter (typically 0.5)
    /// * `out` - Output, `(force_x, force_y, sum_q)` per point
    ///
    /// ### Panics
    ///
    /// If `pos` or `out` does not match the number of points in the tree.
    pub fn compute_all_repulsive_forces(&mut self, pos: &[T], theta: T, out: &mut [(T, T, T)]) {
        let n = self.sorted.len();
        assert_eq!(pos.len(), 2 * n, "pos must be what the tree was built from");
        assert_eq!(out.len(), n, "out must have one entry per point");

        let theta_sq = theta * theta;
        let mut packed = std::mem::take(&mut self.packed);
        packed.resize(n, (T::zero(), T::zero(), T::zero()));

        packed
            .par_chunks_mut(PACKET_LANES)
            .zip(self.sorted.par_chunks(PACKET_LANES))
            .for_each(|(forces, points)| {
                // a short last packet repeats its final point
                let lane = |l: usize| points[l.min(points.len() - 1)].1 as usize;
                let p_x: [T; PACKET_LANES] = std::array::from_fn(|l| pos[2 * lane(l)]);
                let p_y: [T; PACKET_LANES] = std::array::from_fn(|l| pos[2 * lane(l) + 1]);
                let (fx, fy, z) = self.traverse_repulsive(&p_x, &p_y, theta_sq, SKIP_NONE);
                for (l, f) in forces.iter_mut().enumerate() {
                    *f = (fx[l], fy[l], z[l]);
                }
            });

        // sequential on purpose: scattered writes keyed by point index, O(n)
        // against the O(n log n) force pass
        for (&f, &(_, i)) in packed.iter().zip(&self.sorted) {
            out[i as usize] = f;
        }
        self.packed = packed;
    }

    /// Shared tSNE repulsion traversal for a packet of `L` points.
    ///
    /// A node is summarised by its centre of mass when it is a leaf or passes
    /// the theta opening criterion for every point; otherwise its children are
    /// visited. Leaves at or within `MIN_DIST_SQ` of a point (self, coincident
    /// points) add nothing to that point.
    ///
    /// ### Params
    ///
    /// * `p_x` - X coordinates of the query points
    /// * `p_y` - Y coordinates of the query points
    /// * `theta_sq` - Squared Barnes-Hut opening parameter
    /// * `skip` - Leaf index to leave out entirely (the query's own leaf in
    ///   the leaf approximation); `SKIP_NONE` skips nothing
    ///
    /// ### Returns
    ///
    /// Tuple `(force_x, force_y, sum_q)` per point
    // Out of line on purpose: inlined into the rayon closure, LLVM no longer
    // vectorises the lane loops.
    #[inline(never)]
    fn traverse_repulsive<const L: usize>(
        &self,
        p_x: &[T; L],
        p_y: &[T; L],
        theta_sq: T,
        skip: usize,
    ) -> ([T; L], [T; L], [T; L]) {
        let mut force_x = [T::zero(); L];
        let mut force_y = [T::zero(); L];
        let mut sum_q = [T::zero(); L];

        let min_dist_sq = T::from_f64(MIN_DIST_SQ).unwrap();

        let mut i = 0;
        while i < self.nodes.len() {
            let node = &self.nodes[i];

            let mut dx = [T::zero(); L];
            let mut dy = [T::zero(); L];
            let mut dist_sq = [T::zero(); L];
            for l in 0..L {
                dx[l] = p_x[l] - node.com_x;
                dy[l] = p_y[l] - node.com_y;
                dist_sq[l] = dx[l] * dx[l] + dy[l] * dy[l];
            }

            let mut mass = [node.mass; L];
            if node.is_leaf(i) {
                if i == skip {
                    i += 1;
                    continue;
                }
                for l in 0..L {
                    if dist_sq[l] <= min_dist_sq {
                        mass[l] = T::zero();
                    }
                }
            } else {
                let mut nearest = T::infinity();
                for &d in &dist_sq {
                    nearest = if d < nearest { d } else { nearest };
                }
                if node.width_sq >= theta_sq * nearest {
                    i += 1;
                    continue;
                }
            }

            for l in 0..L {
                let q = T::one() / (T::one() + dist_sq[l]);
                let mass_q = mass[l] * q;
                sum_q[l] = sum_q[l] + mass_q;
                force_x[l] = force_x[l] + mass_q * q * dx[l];
                force_y[l] = force_y[l] + mass_q * q * dy[l];
            }
            i = node.next as usize;
        }

        (force_x, force_y, sum_q)
    }

    ////////////////////////
    // Leaf approximation //
    ////////////////////////

    /// Repulsive forces on every leaf's centre of mass (qdtsne leaf
    /// approximation).
    ///
    /// One traversal per leaf instead of per point; the leaf itself is
    /// skipped and added back per point in
    /// [`BarnesHutTree::point_force_from_leaf`].
    ///
    /// ### Params
    ///
    /// * `theta` - Barnes-Hut opening parameter
    /// * `out` - Output, `(force_x, force_y, sum_q)` per node; only leaf
    ///   entries are written. Resized to the node count.
    pub fn compute_leaf_forces(&self, theta: T, out: &mut Vec<(T, T, T)>) {
        out.resize(self.nodes.len(), (T::zero(), T::zero(), T::zero()));
        let theta_sq = theta * theta;

        out.par_iter_mut()
            .enumerate()
            .filter(|(li, _)| self.nodes[*li].is_leaf(*li))
            .for_each(|(li, slot)| {
                let leaf = &self.nodes[li];
                let (fx, fy, z) =
                    self.traverse_repulsive(&[leaf.com_x], &[leaf.com_y], theta_sq, li);
                *slot = (fx[0], fy[0], z[0]);
            });
    }

    /// Repulsive force on point `i` from its leaf's precomputed force plus
    /// the other points in its own leaf (the leaf's centre of mass with `i`
    /// removed). Only valid on a tree built via
    /// [`BarnesHutTree::with_max_depth`].
    ///
    /// ### Params
    ///
    /// * `i` - Point index
    /// * `p_x` - X coordinate of point `i`
    /// * `p_y` - Y coordinate of point `i`
    /// * `leaf_forces` - Output of [`BarnesHutTree::compute_leaf_forces`]
    ///
    /// ### Returns
    ///
    /// Tuple `(force_x, force_y, sum_q)`, as from
    /// [`BarnesHutTree::compute_repulsive_force`]
    #[inline]
    pub fn point_force_from_leaf(
        &self,
        i: usize,
        p_x: T,
        p_y: T,
        leaf_forces: &[(T, T, T)],
    ) -> (T, T, T) {
        let li = self.leaf_of[i] as usize;
        let (mut force_x, mut force_y, mut sum_q) = leaf_forces[li];

        let node = &self.nodes[li];
        if node.mass > T::one() {
            let rest = node.mass - T::one();
            // p - (m com - p) / (m - 1) rewritten as (p - com) m / (m - 1):
            // no `m com - p` cancellation in f32 for heavy leaves
            let scale = node.mass / rest;
            let dx = (p_x - node.com_x) * scale;
            let dy = (p_y - node.com_y) * scale;
            let q = (T::one() + dx * dx + dy * dy).recip();
            let mass_q = rest * q;
            sum_q = sum_q + mass_q;
            force_x = force_x + mass_q * q * dx;
            force_y = force_y + mass_q * q * dy;
        }

        (force_x, force_y, sum_q)
    }

    /// Compute the ForceAtlas2 repulsion sum on a point using Barnes-Hut.
    ///
    /// Same traversal as [`BarnesHutTree::compute_repulsive_force`], with the
    /// FA2 kernel: each summarised cell contributes
    /// `mass * (p - com) / |p - com|^2`. The caller multiplies by
    /// `scaling_ratio * mass_i`. The opening test uses twice the cell diagonal
    /// (see `FA2_SIZE_FACTOR_SQ`), so `theta` matches Gephi's scale and a point
    /// never repels its own cell for `theta <= 2`.
    ///
    /// ### Params
    ///
    /// * `p_x` - X coordinate of the query point
    /// * `p_y` - Y coordinate of the query point
    /// * `theta` - Barnes-Hut opening parameter
    ///
    /// ### Returns
    ///
    /// Tuple `(sum_x, sum_y)` of the mass-weighted inverse-distance sum
    ///
    /// ### References
    ///
    /// Jacomy et al., PLoS ONE, 2014 (ForceAtlas2)
    pub fn compute_fa2_repulsion(&self, p_x: T, p_y: T, theta: T) -> (T, T) {
        let mut force_x = T::zero();
        let mut force_y = T::zero();

        let theta_sq = theta * theta / T::from_f64(FA2_SIZE_FACTOR_SQ).unwrap();
        let min_dist_sq = T::from_f64(MIN_DIST_SQ).unwrap();

        let mut i = 0;
        while i < self.nodes.len() {
            let node = &self.nodes[i];

            let dx = p_x - node.com_x;
            let dy = p_y - node.com_y;
            let dist_sq = dx * dx + dy * dy;

            if node.is_leaf(i) {
                if dist_sq <= min_dist_sq {
                    i += 1;
                    continue;
                }
            } else if node.width_sq >= theta_sq * dist_sq {
                i += 1;
                continue;
            }

            let factor = node.mass / dist_sq;
            force_x = force_x + factor * dx;
            force_y = force_y + factor * dy;
            i = node.next as usize;
        }

        (force_x, force_y)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Helper: flat interleaved embedding from a slice of tuples.
    fn pos_from_tuples(pts: &[(f64, f64)]) -> Vec<f64> {
        pts.iter().flat_map(|&(x, y)| [x, y]).collect()
    }

    /// Brute-force reference with the same coincident-point exclusion
    /// (`dist_sq <= 1e-12` contributes nothing) as the tree.
    fn brute_force(pos: &[f64], i: usize) -> (f64, f64, f64) {
        let n = pos.len() / 2;
        let (mut fx, mut fy, mut sq) = (0.0, 0.0, 0.0);
        for j in 0..n {
            let dx = pos[2 * i] - pos[2 * j];
            let dy = pos[2 * i + 1] - pos[2 * j + 1];
            let d = dx * dx + dy * dy;
            if d <= 1e-12 {
                continue;
            }
            let q = 1.0 / (1.0 + d);
            sq += q;
            fx += q * q * dx;
            fy += q * q * dy;
        }
        (fx, fy, sq)
    }

    /// Deterministic LCG cloud, no RNG dependency.
    fn lcg_cloud(n: usize, mut state: u64) -> Vec<f64> {
        (0..2 * n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f64 / (1u64 << 24) as f64
            })
            .collect()
    }

    #[test]
    fn test_single_point_tree() {
        let tree = BarnesHutTree::new(&[1.0f64, 2.0]);
        assert_eq!(tree.nodes.len(), 1);
        let root = &tree.nodes[0];
        assert_relative_eq!(root.com_x, 1.0);
        assert_relative_eq!(root.com_y, 2.0);
        assert_relative_eq!(root.mass, 1.0);
        assert!(root.is_leaf(0));
    }

    #[test]
    fn test_two_points_different_quadrants() {
        let tree = BarnesHutTree::new(&pos_from_tuples(&[(0.0, 0.0), (10.0, 10.0)]));
        let root = &tree.nodes[0];
        assert_relative_eq!(root.mass, 2.0);
        assert_relative_eq!(root.com_x, 5.0);
        assert_relative_eq!(root.com_y, 5.0);
        assert_eq!(root.next, 3);
        assert!(tree.nodes[1].is_leaf(1) && tree.nodes[2].is_leaf(2));
    }

    #[test]
    fn test_coincident_points_collapse_to_one_leaf() {
        let pos = vec![5.0f64; 1000];
        let tree = BarnesHutTree::new(&pos);
        assert_eq!(tree.nodes.len(), 1);
        assert_relative_eq!(tree.nodes[0].mass, 500.0);
        assert!(tree.nodes[0].is_leaf(0));
    }

    #[test]
    fn test_mass_conservation() {
        let pos = lcg_cloud(2_000, 17);
        let tree = BarnesHutTree::new(&pos);
        assert_relative_eq!(tree.nodes[0].mass, 2_000.0);
        let leaf_sum: f64 = tree
            .nodes
            .iter()
            .enumerate()
            .filter(|(i, n)| n.is_leaf(*i))
            .map(|(_, n)| n.mass)
            .sum();
        assert_relative_eq!(leaf_sum, 2_000.0);
    }

    #[test]
    fn test_root_centre_of_mass_is_the_mean() {
        let pos = lcg_cloud(1_000, 5);
        let tree = BarnesHutTree::new(&pos);
        let (mut mx, mut my) = (0.0, 0.0);
        for p in pos.as_chunks::<2>().0.iter() {
            mx += p[0];
            my += p[1];
        }
        assert_relative_eq!(tree.nodes[0].com_x, mx / 1_000.0, epsilon = 1e-9);
        assert_relative_eq!(tree.nodes[0].com_y, my / 1_000.0, epsilon = 1e-9);
    }

    #[test]
    fn test_no_self_interaction() {
        // A single point and a coincident cluster both yield zero force and
        // zero sum_q for a query at their position.
        for pos in [vec![0.0f64, 0.0], vec![5.0f64; 8]] {
            let tree = BarnesHutTree::new(&pos);
            let (fx, fy, sq) = tree.compute_repulsive_force(pos[0], pos[1], 0.5);
            assert_relative_eq!(fx, 0.0);
            assert_relative_eq!(fy, 0.0);
            assert_relative_eq!(sq, 0.0);
        }
    }

    #[test]
    fn test_force_symmetry_two_points() {
        let tree = BarnesHutTree::new(&pos_from_tuples(&[(0.0, 0.0), (2.0, 0.0)]));
        let (fx0, fy0, _) = tree.compute_repulsive_force(0.0, 0.0, 0.5);
        let (fx1, fy1, _) = tree.compute_repulsive_force(2.0, 0.0, 0.5);
        assert_relative_eq!(fx0, -fx1, epsilon = 1e-10);
        assert_relative_eq!(fy0, -fy1, epsilon = 1e-10);
        assert!(fx0 < 0.0, "Point 0 should be pushed left");
        assert!(fx1 > 0.0, "Point 1 should be pushed right");
    }

    #[test]
    fn test_force_magnitude_decreases_with_distance() {
        let close = BarnesHutTree::new(&pos_from_tuples(&[(0.0, 0.0), (1.0, 0.0)]));
        let far = BarnesHutTree::new(&pos_from_tuples(&[(0.0, 0.0), (10.0, 0.0)]));
        let (fx_close, _, _) = close.compute_repulsive_force(0.0, 0.0, 0.5);
        let (fx_far, _, _) = far.compute_repulsive_force(0.0, 0.0, 0.5);
        assert!(fx_close.abs() > fx_far.abs());
    }

    #[test]
    fn test_theta_zero_matches_brute_force() {
        let pos = lcg_cloud(400, 23);
        let tree = BarnesHutTree::new(&pos);
        for i in 0..400 {
            let (fx, fy, sq) = tree.compute_repulsive_force(pos[2 * i], pos[2 * i + 1], 0.0);
            let (bx, by, bq) = brute_force(&pos, i);
            assert_relative_eq!(fx, bx, epsilon = 1e-9);
            assert_relative_eq!(fy, by, epsilon = 1e-9);
            assert_relative_eq!(sq, bq, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_all_forces_theta_zero_matches_brute_force() {
        // 403 leaves a short last packet
        let pos = lcg_cloud(403, 23);
        let mut tree = BarnesHutTree::new(&pos);
        let mut out = vec![(0.0, 0.0, 0.0); 403];
        tree.compute_all_repulsive_forces(&pos, 0.0, &mut out);
        for (i, &(fx, fy, sq)) in out.iter().enumerate() {
            let (bx, by, bq) = brute_force(&pos, i);
            assert_relative_eq!(fx, bx, epsilon = 1e-9);
            assert_relative_eq!(fy, by, epsilon = 1e-9);
            assert_relative_eq!(sq, bq, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_all_forces_no_worse_than_single() {
        let n = 2_000;
        let pos: Vec<f64> = lcg_cloud(n, 11).iter().map(|v| v * 50.0).collect();
        let mut tree = BarnesHutTree::new(&pos);
        let mut out = vec![(0.0, 0.0, 0.0); n];
        tree.compute_all_repulsive_forces(&pos, 0.5, &mut out);
        let (mut err_all, mut err_one) = (0.0, 0.0);
        for (i, all) in out.iter().enumerate() {
            let one = tree.compute_repulsive_force(pos[2 * i], pos[2 * i + 1], 0.5);
            let (bx, by, _) = brute_force(&pos, i);
            err_all += (all.0 - bx).powi(2) + (all.1 - by).powi(2);
            err_one += (one.0 - bx).powi(2) + (one.1 - by).powi(2);
        }
        assert!(
            err_all <= err_one,
            "packets {err_all:.3e}, single {err_one:.3e}"
        );
    }

    #[test]
    fn test_all_forces_coincident_points() {
        let pos = vec![5.0f64; 20];
        let mut tree = BarnesHutTree::new(&pos);
        let mut out = vec![(1.0, 1.0, 1.0); 10];
        tree.compute_all_repulsive_forces(&pos, 0.5, &mut out);
        assert!(out.iter().all(|&f| f == (0.0, 0.0, 0.0)));
    }

    #[test]
    fn test_barnes_hut_approximation_reasonable() {
        let pos = lcg_cloud(1_000, 42);
        let tree = BarnesHutTree::new(&pos);
        for i in (0..1_000).step_by(97) {
            let (_, _, sq_exact) = tree.compute_repulsive_force(pos[2 * i], pos[2 * i + 1], 0.0);
            let (_, _, sq_approx) = tree.compute_repulsive_force(pos[2 * i], pos[2 * i + 1], 0.5);
            assert!((sq_approx / sq_exact - 1.0).abs() < 0.05);
        }
    }

    #[test]
    fn test_no_nan_or_inf_forces() {
        let configs: Vec<Vec<(f64, f64)>> = vec![
            vec![(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
            vec![(0.0, 0.0), (1e-10, 0.0)],
            vec![(0.0, 0.0), (1e-8, 1e-8), (100.0, 100.0)],
            vec![(1e6, 1e6), (1e6 + 1.0, 1e6)],
        ];
        for pts in &configs {
            let pos = pos_from_tuples(pts);
            let tree = BarnesHutTree::new(&pos);
            for i in 0..pts.len() {
                let (fx, fy, sq) = tree.compute_repulsive_force(pos[2 * i], pos[2 * i + 1], 0.5);
                assert!(fx.is_finite() && fy.is_finite() && sq.is_finite());
                assert!(sq >= 0.0);
            }
        }
    }

    #[test]
    fn test_empty_input() {
        let tree = BarnesHutTree::<f64>::new(&[]);
        let (fx, fy, sq) = tree.compute_repulsive_force(0.0, 0.0, 0.5);
        assert_eq!((fx, fy, sq), (0.0, 0.0, 0.0));
    }

    #[test]
    fn test_rebuild_matches_fresh_tree() {
        let a = lcg_cloud(500, 1);
        let b = lcg_cloud(800, 2);
        let mut reused = BarnesHutTree::new(&a);
        reused.rebuild(&b, None);
        let fresh = BarnesHutTree::new(&b);
        for i in (0..800).step_by(53) {
            let r = reused.compute_repulsive_force(b[2 * i], b[2 * i + 1], 0.5);
            let f = fresh.compute_repulsive_force(b[2 * i], b[2 * i + 1], 0.5);
            assert_eq!(r, f);
        }
    }

    #[test]
    fn test_fa2_theta_zero_matches_brute_force() {
        let pos = lcg_cloud(400, 31);
        let masses: Vec<f64> = (0..400).map(|i| 1.0 + (i % 7) as f64).collect();
        let mut tree = BarnesHutTree::empty();
        tree.rebuild(&pos, Some(&masses));
        for i in 0..400 {
            let (fx, fy) = tree.compute_fa2_repulsion(pos[2 * i], pos[2 * i + 1], 0.0);
            let (mut bx, mut by) = (0.0, 0.0);
            for j in 0..400 {
                let dx = pos[2 * i] - pos[2 * j];
                let dy = pos[2 * i + 1] - pos[2 * j + 1];
                let d = dx * dx + dy * dy;
                if d <= 1e-12 {
                    continue;
                }
                bx += masses[j] * dx / d;
                by += masses[j] * dy / d;
            }
            assert_relative_eq!(fx, bx, max_relative = 1e-9);
            assert_relative_eq!(fy, by, max_relative = 1e-9);
        }
    }

    #[test]
    fn test_weighted_root_is_mass_weighted_mean() {
        let pos = pos_from_tuples(&[(0.0, 0.0), (4.0, 0.0)]);
        let mut tree = BarnesHutTree::empty();
        tree.rebuild(&pos, Some(&[3.0, 1.0]));
        assert_relative_eq!(tree.nodes[0].mass, 4.0);
        assert_relative_eq!(tree.nodes[0].com_x, 1.0);
        assert_relative_eq!(tree.nodes[0].com_y, 0.0);
    }

    #[test]
    fn test_fa2_default_theta_close_to_exact() {
        let n = 2_000;
        let pos = lcg_cloud(n, 13);
        let masses: Vec<f64> = (0..n).map(|i| 1.0 + (i % 11) as f64).collect();
        let mut tree = BarnesHutTree::empty();
        tree.rebuild(&pos, Some(&masses));
        let (mut num, mut den) = (0.0, 0.0);
        for i in 0..n {
            let (ex, ey) = tree.compute_fa2_repulsion(pos[2 * i], pos[2 * i + 1], 0.0);
            let (ax, ay) = tree.compute_fa2_repulsion(pos[2 * i], pos[2 * i + 1], 1.2);
            num += (ax - ex).powi(2) + (ay - ey).powi(2);
            den += ex * ex + ey * ey;
        }
        // 1.5e-3 with the diagonal-size test; the bare cell-width test, which
        // lets a point repel its own cell, gives 1.9e-2 on this cloud
        let rel_l2 = (num / den).sqrt();
        assert!(rel_l2 < 5e-3, "relative L2 error {rel_l2:.3e}");
    }

    /// Helper: per-point forces via the leaf approximation.
    fn qd_forces(pos: &[f64], max_depth: usize, theta: f64) -> Vec<(f64, f64, f64)> {
        let mut tree = BarnesHutTree::with_max_depth(max_depth);
        tree.rebuild(pos, None);
        let mut leaf_forces = Vec::new();
        tree.compute_leaf_forces(theta, &mut leaf_forces);
        (0..pos.len() / 2)
            .map(|i| tree.point_force_from_leaf(i, pos[2 * i], pos[2 * i + 1], &leaf_forces))
            .collect()
    }

    #[test]
    fn test_qd_uncapped_theta_zero_matches_brute_force() {
        let pos = lcg_cloud(400, 29);
        let qd = qd_forces(&pos, 32, 0.0);
        for (i, &(fx, fy, sq)) in qd.iter().enumerate() {
            let (bx, by, bq) = brute_force(&pos, i);
            assert_relative_eq!(fx, bx, epsilon = 1e-9);
            assert_relative_eq!(fy, by, epsilon = 1e-9);
            assert_relative_eq!(sq, bq, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_qd_shared_leaves_self_exclusion() {
        let n = 500;
        let pos = lcg_cloud(n, 37);
        let mut tree = BarnesHutTree::with_max_depth(2);
        tree.rebuild(&pos, None);
        let mut leaf_forces = Vec::new();
        tree.compute_leaf_forces(0.0, &mut leaf_forces);

        let leaves: Vec<usize> = (0..tree.nodes.len())
            .filter(|&li| tree.nodes[li].is_leaf(li))
            .collect();
        assert!(leaves.iter().all(|&li| tree.nodes[li].mass > 1.0));

        for i in 0..n {
            let (px, py) = (pos[2 * i], pos[2 * i + 1]);
            let got = tree.point_force_from_leaf(i, px, py, &leaf_forces);

            // other leaves as point masses seen from the own leaf's centre
            let own = &tree.nodes[tree.leaf_of[i] as usize];
            let (mut fx, mut fy, mut sq) = (0.0, 0.0, 0.0);
            for &li in &leaves {
                if li == tree.leaf_of[i] as usize {
                    continue;
                }
                let other = &tree.nodes[li];
                let dx = own.com_x - other.com_x;
                let dy = own.com_y - other.com_y;
                let q = 1.0 / (1.0 + dx * dx + dy * dy);
                sq += other.mass * q;
                fx += other.mass * q * q * dx;
                fy += other.mass * q * q * dy;
            }
            // rest of the own leaf, self removed, seen from the point
            let rest = own.mass - 1.0;
            let dx = px - (own.com_x * own.mass - px) / rest;
            let dy = py - (own.com_y * own.mass - py) / rest;
            let q = 1.0 / (1.0 + dx * dx + dy * dy);
            sq += rest * q;
            fx += rest * q * q * dx;
            fy += rest * q * q * dy;

            assert!(got.0.is_finite() && got.1.is_finite() && got.2.is_finite());
            assert_relative_eq!(got.0, fx, epsilon = 1e-9);
            assert_relative_eq!(got.1, fy, epsilon = 1e-9);
            assert_relative_eq!(got.2, sq, epsilon = 1e-9);
        }
    }

    #[test]
    fn test_qd_single_point_leaves() {
        let pos = pos_from_tuples(&[(0.0, 0.0), (10.0, 0.0)]);
        let qd = qd_forces(&pos, 1, 0.5);
        let (fx0, fy0, sq0) = qd[0];
        let (fx1, fy1, sq1) = qd[1];
        assert!(fx0 < 0.0 && fx1 > 0.0);
        assert_relative_eq!(fx0, -fx1, epsilon = 1e-12);
        assert_relative_eq!(fy0, 0.0);
        assert_relative_eq!(fy1, 0.0);
        assert_relative_eq!(sq0, 1.0 / 101.0, epsilon = 1e-12);
        assert_relative_eq!(sq1, sq0, epsilon = 1e-12);
    }

    #[test]
    #[should_panic(expected = "masses must have one entry per point")]
    fn test_rebuild_rejects_short_masses() {
        let mut tree = BarnesHutTree::empty();
        tree.rebuild(&[0.0f64, 0.0, 1.0, 1.0], Some(&[1.0]));
    }
}
